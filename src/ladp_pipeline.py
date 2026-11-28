"""
ladp_pipeline.py — LADP
=======================
The pipeline core: ONE strategy per run, dispatched to the already merged modules, with a common result.

    image, question ──► RunnerScorer.score ─► ScoredImage (E, T, X, L, R, S, and the prompt it belongs to)
                                                    │
        exactly one strategy ───────────────────────┤
          baseline   runner.generate_baseline()                         (no scoring at all)
          identity   runner.generate_from_tokens(T)                     (all 576 tokens, the control; == baseline)
          ht         top-k tokens by S, ORIGINAL positions              ─► positioned_generation.generate_with_positions
          sr         SoftReweighter.apply(runner, scored)               (existing path, all 576 tokens re-weighted)
          hrr        HighResReencoder.apply(runner, scored, image)      (existing path, original + crop tokens)
                                                    │
                                                    ▼
                                            PipelineResult

* HT, SR and HRR are separate alternatives and are never combined: a pipeline holds one ``Strategy``, a configuration
  naming (or carrying the sections of) a second one is refused, and no code path here chains two of them.
* No selection or scoring mathematics lives here.  HT's ranking is ``HardTokenSelector.select``, SR's weights are
  ``SoftReweighter``, HRR's windows / crops are ``HighResReencoder``.  Nothing in a merged module is changed.
* HT uses ``position_mode="original"`` by default (report §5.3.4.1: the kept tokens keep their original position
  indices, the text after the image keeps its positions too).  ``"compact"`` (renumbered, what
  ``generate_from_tokens`` does) exists only as an explicit ablation: ``HTStrategy(position_mode="compact")`` or
  ``strategy.position_mode: compact``.
* SR and HRR follow their existing generation path (``generate_from_tokens``): SR keeps every token in its slot, so its
  positions are the baseline's; HRR appends the crop tokens after the original ones.  Positioned generation is NOT
  forced on them.

Safeguard for positioned generation (mandatory), in two layers.
(1) CENTRAL: ``LadpPipeline.run_scored`` -- which ``run`` also goes through -- runs
``ht_selection.check_prompt_state(runner, scored)`` before it dispatches to ANY strategy, custom ``Strategy`` subclasses
included.  A stale or foreign scored result is refused before a strategy's ``run`` is even called.
(2) LOCAL: the ONE place that calls ``generate_with_positions`` is ``_generate_ht``.  For every call it again runs
``check_prompt_state(runner, scored)``, then derives the kept indices from ``scored.scores`` and the kept tokens from
``scored.T`` -- the same ``scored`` object, in the same function, with nothing in between that could swap it -- and
generates with ``runner.current_prompt``, the prompt that check has just proven to be the scored one.  SR and HRR keep
the check inside their own ``apply``; baseline and identity check here as well.

Out of scope here (later stages): the evaluation loop and CLI, dataset handling, tuning, the random-k control
(``RandomSelect``: it does not exist yet and must use the same original-position rule as HT), profiling.
"""

from __future__ import annotations

import numbers
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Optional

from torch import Tensor

from .hrr_reencoding import HighResReencoder
from .ht_selection import HardTokenSelector, check_prompt_state
from .positioned_generation import POSITION_MODES, generate_with_positions
from .sr_reweighting import SoftReweighter

DEFAULT_POSITION_MODE = "original"          # HT keeps the original positions; "compact" is an explicit ablation

BASELINE, IDENTITY, HT, SR, HRR = "baseline", "identity", "ht", "sr", "hrr"
STRATEGIES = (BASELINE, IDENTITY, HT, SR, HRR)

# strategy.name spellings -> strategy.  The HT / SR / HRR spellings are the ones the merged modules' own ``from_config``
# accept (a test pins this, so the two lists cannot drift apart).
_NAMES = {
    BASELINE: ("baseline",),
    IDENTITY: ("identity",),
    HT: ("hard_threshold", "hard_token_selection", "ht"),
    SR: ("soft_reweight", "soft_reweighting", "soft_re_weighting", "sr"),
    HRR: ("highres_reencode", "high_res_reencode", "hrr"),
}
_NAME_TO_STRATEGY = {n: s for s, names in _NAMES.items() for n in names}
# the keys each strategy's ``strategy`` section may contain; anything else (e.g. the section of ANOTHER strategy) is refused
_ALLOWED_KEYS = {
    BASELINE: {"name"}, IDENTITY: {"name"},
    HT: {"name", "top_k", "position_mode"},
    SR: {"name", "sr"},
    HRR: {"name", "hrr"},
}
_STRATEGY_SECTIONS = ("sr", "hrr")          # legacy top-level sections some ``from_config`` methods also read
# top-level keys that NO merged ``from_config`` reads (they belong inside ``strategy``) and that would otherwise be ignored
# without a word: the HT budget, the position mode, and any strategy name used as a section
_IGNORED_TOP_LEVEL = frozenset({"position_mode", "top_k"} | (set(_NAME_TO_STRATEGY) - set(_STRATEGY_SECTIONS)))


@dataclass
class PipelineResult:
    """Outcome of one pipeline run (common to every strategy)."""
    strategy: str                       # "baseline" | "identity" | "ht" | "sr" | "hrr"
    params: dict                        # the strategy's configuration (``Strategy.describe()``)
    answer: Optional[str]               # decoded answer (None if the runner has no processor)
    token_ids: Tensor                   # (n_new,) generated ids, prompt excluded
    n_visual_tokens: int                # visual tokens the language model saw (576 baseline / identity / SR, k for HT, 576 + crops for HRR)
    position_mode: Optional[str]        # HT: "original" | "compact"; the others use the runner's own flow (None)
    kept: Optional[Tensor]              # HT: the kept patch indices, ascending (original spatial order); else None
    detail: Any                         # the strategy's own result: PositionedResult / SRResult / HRRResult / GenerationResult


# ---------------------------------------------------------------------------- strategies
class Strategy:
    """One way of answering from a scored image.  Subclasses wrap exactly one merged module."""

    name: str = ""
    needs_scores: bool = True

    def describe(self) -> dict:
        return {}

    def run(self, runner, scored, image=None) -> PipelineResult:                       # pragma: no cover - interface
        raise NotImplementedError


class BaselineStrategy(Strategy):
    """The original LLaVA path: ``runner.generate_baseline()``.  Nothing is scored or selected."""

    name = BASELINE
    needs_scores = False

    def run_prepared(self, runner, prepared=None) -> PipelineResult:
        gen = runner.generate_baseline(prepared)
        n = int((prepared if prepared is not None else runner.current_prompt).n_image_tokens)
        return PipelineResult(BASELINE, self.describe(), gen.text, gen.token_ids, n, None, None, gen)

    def run(self, runner, scored, image=None) -> PipelineResult:
        check_prompt_state(runner, scored)                   # a scored result of another query must not be answered as this one
        return self.run_prepared(runner, runner.current_prompt)      # the prompt that check has just proven to be the scored one


class IdentityStrategy(Strategy):
    """All 576 tokens through ``generate_from_tokens``: the control that must equal the baseline."""

    name = IDENTITY

    def run(self, runner, scored, image=None) -> PipelineResult:
        check_prompt_state(runner, scored)
        gen = runner.generate_from_tokens(scored.T)
        return PipelineResult(IDENTITY, self.describe(), gen.text, gen.token_ids, int(scored.T.shape[0]), None, None, gen)


def _check_position_mode(mode) -> str:
    if not isinstance(mode, str) or mode not in POSITION_MODES:
        raise ValueError(f"position_mode must be one of {POSITION_MODES}; got {mode!r}")
    return mode


def _generate_ht(runner, scored, selector: HardTokenSelector, position_mode: str):
    """THE positioned-generation call of the pipeline: prompt-state check, then indices and tokens of the SAME ``scored``."""
    check_prompt_state(runner, scored)                                       # 1. stale / foreign result -> RuntimeError, nothing selected or generated
    T, scores = scored.T, scored.scores
    if T.dim() != 2:
        raise ValueError(f"T must be 2-D (N, d); got shape {tuple(T.shape)}")
    if T.shape[0] != scores.S.shape[0] or T.shape[0] != scores.L.shape[0]:
        raise ValueError(f"T has {T.shape[0]} patches but S/L have {scores.S.shape[0]}/{scores.L.shape[0]}")
    kept = selector.select(scores)                                           # 2. indices from scored.scores (ascending)
    tokens = T[kept]                                                         # 3. tokens from scored.T, rows in the order of ``kept``
    res = generate_with_positions(runner, tokens, kept, position_mode, prepared=runner.current_prompt)   # 4. the prompt check_prompt_state just verified
    return kept, res


class HTStrategy(Strategy):
    """HT with positioned generation: the top-k tokens by S keep their ORIGINAL positions (default) or are renumbered (ablation)."""

    name = HT

    def __init__(self, selector: Optional[HardTokenSelector] = None, position_mode: str = DEFAULT_POSITION_MODE) -> None:
        selector = HardTokenSelector() if selector is None else selector
        if not isinstance(selector, HardTokenSelector):
            raise TypeError(f"selector must be a HardTokenSelector; got {type(selector).__name__}")
        self.selector = selector
        self.position_mode = _check_position_mode(position_mode)

    def describe(self) -> dict:
        return {"k": self.selector.k, "position_mode": self.position_mode}

    def run(self, runner, scored, image=None) -> PipelineResult:
        kept, res = _generate_ht(runner, scored, self.selector, self.position_mode)
        return PipelineResult(HT, self.describe(), res.text, res.token_ids, int(kept.numel()), self.position_mode, kept, res)


class SRStrategy(Strategy):
    """SR through ``SoftReweighter.apply`` (all tokens, re-weighted, the existing ``generate_from_tokens`` path)."""

    name = SR

    def __init__(self, reweighter: SoftReweighter) -> None:
        if not isinstance(reweighter, SoftReweighter):
            raise TypeError(f"reweighter must be a SoftReweighter; got {type(reweighter).__name__}")
        self.reweighter = reweighter

    def describe(self) -> dict:
        return self.reweighter.describe()

    def run(self, runner, scored, image=None) -> PipelineResult:
        res = self.reweighter.apply(runner, scored)
        return PipelineResult(SR, self.describe(), res.answer, res.token_ids, int(res.n_tokens), None, None, res)


class HRRStrategy(Strategy):
    """HRR through ``HighResReencoder.apply`` (original tokens first, crop tokens appended, existing generation path)."""

    name = HRR

    def __init__(self, reencoder: HighResReencoder) -> None:
        if not isinstance(reencoder, HighResReencoder):
            raise TypeError(f"reencoder must be a HighResReencoder; got {type(reencoder).__name__}")
        self.reencoder = reencoder

    def describe(self) -> dict:
        return self.reencoder.describe()

    def run(self, runner, scored, image=None) -> PipelineResult:
        res = self.reencoder.apply(runner, scored, image)
        return PipelineResult(HRR, self.describe(), res.answer, res.token_ids, int(res.n_tokens), None, None, res)


def as_strategy(strategy) -> Strategy:
    """``strategy`` as a ``Strategy``.  A bare ``HardTokenSelector`` / ``SoftReweighter`` / ``HighResReencoder`` is wrapped
    (HT with the default original positions).  A collection of strategies is refused: one strategy per run."""
    if isinstance(strategy, Strategy):
        return strategy
    if isinstance(strategy, (list, tuple, set, frozenset, dict)):
        raise TypeError("a pipeline runs exactly ONE strategy; HT, SR and HRR are alternatives and are never combined "
                        f"(got a {type(strategy).__name__})")
    if isinstance(strategy, HardTokenSelector):
        return HTStrategy(strategy)
    if isinstance(strategy, SoftReweighter):
        return SRStrategy(strategy)
    if isinstance(strategy, HighResReencoder):
        return HRRStrategy(strategy)
    raise TypeError(f"not a strategy: {type(strategy).__name__}; use one of {STRATEGIES}")


def _vision_geometry(runner):
    """``(grid, patch)`` of the runner's vision tower (patches per side, patch size in pixels)."""
    vc = runner.model.config.vision_config
    size, patch = int(vc.image_size), int(vc.patch_size)
    if patch < 1 or size % patch:
        raise ValueError(f"vision image_size {size} is not a multiple of patch_size {patch}")
    return size // patch, patch


def strategy_from_config(runner, cfg: dict) -> Strategy:
    """The single strategy named by ``cfg["strategy"]["name"]``.

    HT / SR / HRR are built by the merged modules' own ``from_config`` (HRR with the runner's grid and patch size).  Refused:
    a missing or non-mapping ``strategy`` section, an unknown name, a key that does not belong to the named strategy (for
    example an ``sr`` or ``hrr`` section next to ``name: hard_threshold``), and a top-level ``sr`` / ``hrr`` section of
    another strategy -- a configuration must not carry two strategies, not even an inactive one."""
    if not isinstance(cfg, Mapping):
        raise TypeError(f"the configuration must be a mapping; got {type(cfg).__name__}")
    st = cfg.get("strategy")
    if not isinstance(st, Mapping):
        raise ValueError("the configuration needs a 'strategy' section (a mapping with at least 'name')")
    name = st.get("name")
    if not isinstance(name, str):
        raise ValueError(f"strategy.name must be a string naming ONE strategy; got {name!r}")
    kind = _NAME_TO_STRATEGY.get(name.lower())
    if kind is None:
        raise ValueError(f"unknown strategy {name!r}; expected one of {sorted(_NAME_TO_STRATEGY)}")
    extra = sorted((k for k in st if k not in _ALLOWED_KEYS[kind]), key=str)
    if extra:
        raise ValueError(f"strategy {name!r} does not take the key(s) {extra} (allowed: {sorted(_ALLOWED_KEYS[kind])}); "
                         "HT, SR and HRR are separate alternatives and a configuration must not carry two of them")
    stray = sorted((k for k in cfg if k in _IGNORED_TOP_LEVEL), key=str)
    if stray:
        raise ValueError(f"the configuration has top-level key(s) {stray} that no strategy reads (they belong inside 'strategy'); "
                         "remove them: they would be ignored silently (one strategy per run)")
    for section in _STRATEGY_SECTIONS:
        outer = cfg.get(section)
        if section != kind:
            if outer is not None:
                raise ValueError(f"the configuration has a top-level {section!r} section but the strategy is {name!r}; "
                                 "remove it (one strategy per run)")
            continue
        for where, value in ((f"strategy.{section}", st.get(section)), (f"top-level {section}", outer)):
            if value is not None and not isinstance(value, Mapping):
                raise TypeError(f"{where} must be a mapping; got {type(value).__name__}")
        if section in st and outer is not None:
            raise ValueError(f"the {section!r} section is given twice (strategy.{section} and a top-level {section}); keep one "
                             "-- the merged module would silently prefer one of them (one strategy per run)")
    if kind == BASELINE:
        return BaselineStrategy()
    if kind == IDENTITY:
        return IdentityStrategy()
    if kind == HT:
        if "top_k" in st:                                    # the merged HT ``from_config`` would int() it: 144.9, "144", True -> accepted
            k = st["top_k"]
            if isinstance(k, bool) or not isinstance(k, numbers.Integral):
                raise TypeError(f"strategy.top_k must be an integer budget; got {type(k).__name__} {k!r} (no implicit conversion)")
        mode = st.get("position_mode")
        return HTStrategy(HardTokenSelector.from_config(cfg), DEFAULT_POSITION_MODE if mode is None else mode)
    if kind == SR:
        return SRStrategy(SoftReweighter.from_config(cfg))
    grid, patch = _vision_geometry(runner)
    return HRRStrategy(HighResReencoder.from_config(cfg, grid=grid, patch=patch))


# ---------------------------------------------------------------------------- the pipeline
class LadpPipeline:
    """Score (if the strategy needs it) and answer with exactly one strategy.

    Parameters
    ----------
    runner : ``LlavaRunner``.
    scorer : ``RunnerScorer`` over the SAME runner (``None`` is allowed only for the baseline, which scores nothing).
    strategy : a ``Strategy`` (or a bare ``HardTokenSelector`` / ``SoftReweighter`` / ``HighResReencoder``).
    """

    def __init__(self, runner, scorer, strategy) -> None:
        self.strategy = as_strategy(strategy)
        if scorer is None:
            if self.strategy.needs_scores:
                raise ValueError(f"strategy {self.strategy.name!r} needs a RunnerScorer; only the baseline runs without one")
        else:
            if not callable(getattr(scorer, "score", None)):
                raise TypeError(f"scorer must provide score(image, question); got {type(scorer).__name__}")
            if getattr(scorer, "runner", None) is not runner:
                raise ValueError("the scorer was built for a different runner; scores and prompt state must come from the same runner")
        self.runner, self.scorer = runner, scorer

    @classmethod
    def from_config(cls, runner, scorer, cfg: dict) -> "LadpPipeline":
        return cls(runner, scorer, strategy_from_config(runner, cfg))

    def describe(self) -> dict:
        return {"strategy": self.strategy.name, **self.strategy.describe()}

    def run(self, image, question: str) -> PipelineResult:
        """Answer ``question`` about ``image`` with the pipeline's strategy."""
        if not isinstance(question, str):
            raise TypeError(f"question must be a str; got {type(question).__name__}")
        if not self.strategy.needs_scores:                                   # baseline: prepare and generate, nothing else
            prepared = self.runner.prepare(image, question)
            return self.strategy.run_prepared(self.runner, prepared)
        scored = self.scorer.score(image, question)
        return self.run_scored(scored, image)                                # the same central check as every other entry

    def run_scored(self, scored, image=None) -> PipelineResult:
        """Answer from an already scored image (several strategies can reuse one scoring: score once, run each in turn).

        ``scored`` must still be the runner's current prompt: ``check_prompt_state`` runs HERE, before the strategy is
        dispatched (so before any selection or generation, and for a custom ``Strategy`` too); ``image`` is the original
        image, needed only by HRR when it crops."""
        check_prompt_state(self.runner, scored)
        return self.strategy.run(self.runner, scored, image)
