"""
score_integration.py — LADP
===========================
Glue between the LLaVA runner and the ScoreEngine, nothing more::

    image, question ──► runner.prepare ─► runner.extract_features ─► E, T, X   (one vision pass)
                                                                       │
    question ──────────────────────────────────────────────────────────┤
                                                                       ▼
                                                    ScoreEngine.score(E, T, X, question)
                                                                       │
                                                                       ▼
                                                  L, R, L̄, R̄, S  for every patch (576)

* The runner is any object with ``prepare(image, question)`` and
  ``extract_features(prepared)`` returning something with ``E``, ``T``, ``X`` (and optionally ``H``,
  the tower's pre-last-block tokens with CLS, which the dense ClearCLIP / MaskCLIP relevance reads)
  (``LlavaRunner`` from ``src/llava_runner.py``); this module does not import it.
  The runner keeps the prepared prompt, so ``runner.generate_from_tokens(T')`` can
  follow a ``score`` call on the same query.
* The only g_phi used is the existing 10k ``mlp3_paper`` run
  (``configs/paper_10k_mlp3_paper.yaml`` → ``checkpoints/recon_paper_10k_mlp3_paper/``,
  ``best.pt`` + its matching ``norm_stats.pt``, whose weights fingerprint is required).
  Nothing is trained and nothing is written.
* Devices: the runner's features are CPU tensors; g_phi runs on ``device`` (GPU if
  available, it is 27M parameters); the CLIP scorer runs on ``clip_device`` — CPU by
  default, because LLaVA fp16 already takes ~13.6 GiB of the 16 GiB card.  The scores are
  float32 CPU tensors.

Token selection (HT / SR / HRR) and generation are *not* part of this module.
"""

from __future__ import annotations

import logging
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import yaml
from torch import Tensor

from .score_engine import PatchScores, ScoreEngine

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "paper_10k_mlp3_paper.yaml"
DEFAULT_RUN_NAME = "recon_paper_10k_mlp3_paper"
DEFAULT_RECONSTRUCTOR = "mlp3_paper"


@dataclass
class ScoredImage:
    """Features and per-patch scores of one image–question pair (all on the CPU)."""
    E: Tensor            # (N, dv)  projector input
    T: Tensor            # (N, dt)  projector output (the LLM's visual tokens)
    X: Tensor            # (N, dv)  vision tower final layer (relevance input)
    scores: PatchScores  # L, R, L_bar, R_bar, S — each (N,) float32
    # Weak reference to the runner's prepared prompt (image + question) these scores belong to.  It is
    # weak so that keeping many ScoredImage results does not keep the prompt's (GPU) tensors alive; a
    # dead reference means that prompt was released and can no longer be the runner's current one.
    prepared_ref: Optional[Callable[[], Any]] = field(default=None, repr=False, compare=False)

    @property
    def prepared(self) -> Any:
        """The prepared prompt these scores belong to, or ``None`` if there is none / it was released."""
        return self.prepared_ref() if self.prepared_ref is not None else None


def _state_ref(prepared) -> Optional[Callable[[], Any]]:
    """Weak reference to ``prepared`` (``None`` if there is nothing to refer to).

    An object that cannot be weakly referenced is kept strongly instead of being dropped, so the
    identity safeguard never silently disappears.
    """
    if prepared is None:
        return None
    try:
        return weakref.ref(prepared)
    except TypeError:
        return lambda: prepared


class RunnerScorer:
    """Score the patches of an image for a question: runner features -> ScoreEngine.

    Parameters
    ----------
    runner : object with ``prepare(image, question)`` and ``extract_features(prepared)``
        (a ``LlavaRunner``).  Its optional ``image_seq_length`` is the expected patch count.
    engine : ScoreEngine
    """

    def __init__(self, runner, engine: ScoreEngine) -> None:
        for name in ("prepare", "extract_features"):
            if not callable(getattr(runner, name, None)):
                raise TypeError(f"runner must provide {name}(); got {type(runner).__name__}")
        if not isinstance(engine, ScoreEngine):
            raise TypeError(f"engine must be a ScoreEngine; got {type(engine).__name__}")
        self.runner = runner
        self.engine = engine
        if engine.needs_pre_last_block:                       # ClearCLIP / MaskCLIP relevance: LLaVA's own last vision block
            if getattr(runner, "model", None) is None:
                raise TypeError("a dense relevance variant needs the runner's LLaVA model (runner.model) to read its last vision block")
            engine.bind_vision_tower(runner)

    # ------------------------------------------------------------------
    @classmethod
    def from_default_config(cls, runner, config_path: Optional[str] = None,
                            device: Optional[str] = None, clip_device: str = "cpu",
                            relevance_scorer=None) -> "RunnerScorer":
        """Build the engine from the 10k ``mlp3_paper`` config and wrap ``runner``.

        The config must name the 10k run (``training.run_name`` and
        ``loss.reconstructor``); its checkpoint and NormStats are then resolved by
        ``ScoreEngine.from_config`` (``checkpoints/<run_name>/best.pt`` and
        ``norm_stats.pt``) and must carry a matching weights fingerprint.

        ``device`` is g_phi's device (default: the config's ``model.device``, falling back to
        the CPU without CUDA); ``clip_device`` is the CLIP scorer's (default CPU).
        ``relevance_scorer`` may be passed to reuse an existing scorer.
        """
        path = Path(config_path) if config_path is not None else DEFAULT_CONFIG
        with open(path, "r", encoding="utf8") as fh:
            cfg = yaml.safe_load(fh)
        run = (cfg.get("training") or {}).get("run_name")
        recon = (cfg.get("loss") or {}).get("reconstructor")
        if run != DEFAULT_RUN_NAME or recon != DEFAULT_RECONSTRUCTOR:
            raise ValueError(
                f"{path} is not the 10k mlp3_paper config: training.run_name={run!r} "
                f"(expected {DEFAULT_RUN_NAME!r}), loss.reconstructor={recon!r} "
                f"(expected {DEFAULT_RECONSTRUCTOR!r}). Only that checkpoint is used.")
        engine = ScoreEngine.from_config(
            cfg, str(path), device=device, clip_device=clip_device,
            require_fingerprint=True, relevance_scorer=relevance_scorer)
        return cls(runner, engine)

    # ------------------------------------------------------------------
    def score(self, image, question: str) -> ScoredImage:
        """Prepare (image, question), extract E, T, X in one vision pass and score all patches."""
        if not isinstance(question, str):
            raise TypeError(f"question must be a str; got {type(question).__name__}")
        prepared = self.runner.prepare(image, question)
        return self.score_prepared(prepared, question)

    def score_prepared(self, prepared, question: str) -> ScoredImage:
        """Same as :meth:`score` for a prompt that has already been prepared."""
        if not isinstance(question, str):
            raise TypeError(f"question must be a str; got {type(question).__name__}")
        feats = self.runner.extract_features(prepared)
        E, T, X = feats.E, feats.T, feats.X
        expected = getattr(self.runner, "image_seq_length", None)
        if expected and not (E.shape[0] == T.shape[0] == X.shape[0] == expected):
            raise ValueError(f"expected {expected} patches from the runner; got E {tuple(E.shape)}, "
                             f"T {tuple(T.shape)}, X {tuple(X.shape)}")
        H = getattr(feats, "H", None)                         # hidden_states[-2] with CLS; only the dense relevance variants read it
        scores = self.engine.score(E, T, X, question) if H is None else self.engine.score(E, T, X, question, H=H)
        return ScoredImage(E=E, T=T, X=X, scores=scores, prepared_ref=_state_ref(prepared))
