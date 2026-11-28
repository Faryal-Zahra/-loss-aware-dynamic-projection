"""
sr_reweighting.py — LADP
========================
SR (Soft Re-Weighting): keep EVERY visual token and scale each token embedding by a bounded
function of its priority score (report §5.3.4.2, eq. 5.9)::

    T~_i = w(S_i) · T_i

    amplify    w(s) = 1 + gamma · s              gamma in [0, 1]        w in [1, 1 + gamma]
    attenuate  w(s) = w_min + (1 − w_min) · s    w_min in [0.5, 1]      w in [w_min, 1]

* The two forms are mutually exclusive in one experiment; the ranges are those of the report's
  Table 5.3 (candidate ranges, selected on validation data).  They can be widened only by passing
  ``gamma_max`` / ``w_min_lower`` explicitly.
* ``S`` is the normalised priority score in [0, 1] from ``ScoreEngine`` (via ``RunnerScorer``).
  Values outside [0, 1] (beyond float rounding noise) are refused, never clipped.
* All N tokens (576) go to the LLM, in their original order and slots: the sequence is exactly as
  long as the baseline's.  SR changes the emphasis of existing tokens; it adds no information.
* Optional ``renorm_mean_norm``: rescale all weighted tokens by one common factor so their mean L2
  norm equals the unweighted tokens' (report: "optionally renormalises the mean token norm").
* Numerical checks (report Table 6.1): weights and weighted tokens must be finite, also after the cast
  back to the model dtype (fp16 overflow is an error), and the weights, mean norm and largest
  magnitude are reported with every result.
* ``effect_check`` measures directly whether scaled and unscaled tokens produce different LLM
  outputs, as the report requires: Llama's RMSNorm may partly cancel a per-token scale, although the
  residual stream keeps it.

Why embedding scaling and not sigmoid(gamma·S) or attention-logit scaling: the report defines SR as
a bounded weight on the token embeddings, with w = 1 at no emphasis; sigmoid(gamma·S) is never 1 at
gamma = 0 (it halves every token) and attention-logit scaling changes LLM internals; neither appears
in the report.

Relation to HT: HT drops tokens (k < 576), SR keeps all and re-weights; the report evaluates them as
separate strategies.  SR is row-wise (token i is scaled by w(S_i) only), so scaling the rows HT
selected equals selecting the rows of the SR output.  Both use the same scored image, the same
prompt-state safeguard and ``LlavaRunner.generate_from_tokens``.  A joint HT+SR run is not part of
the report's experimental design and is not built here.

No scoring is computed here; HRR and the full pipeline are separate modules.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Optional

import torch
from torch import Tensor

from .ht_selection import check_prompt_state

logger = logging.getLogger(__name__)

FORMS = ("amplify", "attenuate")
GAMMA_MAX = 1.0          # report Table 5.3: gamma in [0, 1]
W_MIN_LOWER = 0.5        # report Table 5.3: w_min in [0.5, 1]
SCORE_TOLERANCE = 1e-5   # float rounding noise allowed around [0, 1] for S (e.g. 0.3 + 0.7 in float32)
_CONFIG_NAMES = ("soft_reweight", "soft_reweighting", "soft_re_weighting", "sr")


@dataclass
class SRResult:
    """Outcome of one SR run."""
    tokens: Tensor               # (N, dt) weighted tokens T~, all N, original order
    weights: Tensor              # (N,) w(S_i) (float32; float64 for float64 scores)
    answer: Optional[str]        # decoded answer (None if the runner has no processor)
    token_ids: Tensor            # (n_new,) generated ids, prompt excluded
    form: str                    # "amplify" | "attenuate"
    gamma: Optional[float]
    w_min: Optional[float]
    renorm_mean_norm: bool
    n_tokens: int                # tokens passed to generation (== n_patches: nothing is dropped)
    n_patches: int               # N, patches scored (576)
    info: dict = field(default_factory=dict)   # weight / norm / magnitude statistics


def _scalar(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number; got {type(value).__name__}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite; got {value}")
    return value


def check_scores(S: Tensor) -> Tensor:
    """Validated float copy of S in [0, 1] (rounding noise within ``SCORE_TOLERANCE`` is clamped)."""
    if not isinstance(S, Tensor) or not S.is_floating_point():
        raise TypeError(f"S must be a floating-point tensor; got {type(S).__name__}")
    if S.dim() != 1:
        raise ValueError(f"S must be 1-D (N,); got shape {tuple(S.shape)}")
    if S.numel() == 0:
        raise ValueError("S holds zero patches")
    S = S.detach().cpu()
    S = S.float() if S.dtype in (torch.float16, torch.bfloat16) else S
    if not bool(torch.isfinite(S).all()):
        raise ValueError("S contains NaN or Inf")
    lo, hi = float(S.min()), float(S.max())
    if lo < -SCORE_TOLERANCE or hi > 1.0 + SCORE_TOLERANCE:
        raise ValueError(f"SR needs normalised priority scores in [0, 1]; got range [{lo:.6g}, {hi:.6g}]")
    return S.clamp(0.0, 1.0)


class SoftReweighter:
    """Soft re-weighting of visual tokens by priority score.

    Parameters
    ----------
    form : ``"amplify"`` (needs ``gamma``) or ``"attenuate"`` (needs ``w_min``); the other form's
        parameter must not be given.
    gamma : amplification strength, ``0 <= gamma <= gamma_max``.
    w_min : lower bound of the weight, ``w_min_lower <= w_min <= 1``.
    renorm_mean_norm : rescale the weighted tokens so their mean L2 norm equals the original's.
    gamma_max, w_min_lower : the allowed ranges (report Table 5.3 by default).
    """

    def __init__(self, form: str = "amplify", gamma: Optional[float] = None, w_min: Optional[float] = None,
                 renorm_mean_norm: bool = False, gamma_max: float = GAMMA_MAX,
                 w_min_lower: float = W_MIN_LOWER) -> None:
        if form not in FORMS:
            raise ValueError(f"SR form must be one of {FORMS}; got {form!r}")
        self.gamma_max = _scalar(gamma_max, "gamma_max")
        self.w_min_lower = _scalar(w_min_lower, "w_min_lower")
        if self.gamma_max < 0.0 or not 0.0 <= self.w_min_lower <= 1.0:
            raise ValueError("need gamma_max >= 0 and 0 <= w_min_lower <= 1")
        if not isinstance(renorm_mean_norm, bool):
            raise TypeError(f"renorm_mean_norm must be a bool (true / false), not {type(renorm_mean_norm).__name__} "
                            f"{renorm_mean_norm!r}; quoted strings such as \"false\" or numbers are not accepted")
        if form == "amplify":
            if w_min is not None:
                raise ValueError("w_min belongs to the 'attenuate' form; the two forms are mutually exclusive")
            if gamma is None:
                raise ValueError("the 'amplify' form needs gamma")
            gamma = _scalar(gamma, "gamma")
            if not 0.0 <= gamma <= self.gamma_max:
                raise ValueError(f"gamma must be in [0, {self.gamma_max}]; got {gamma}")
            self.gamma, self.w_min = gamma, None
        else:
            if gamma is not None:
                raise ValueError("gamma belongs to the 'amplify' form; the two forms are mutually exclusive")
            if w_min is None:
                raise ValueError("the 'attenuate' form needs w_min")
            w_min = _scalar(w_min, "w_min")
            if not self.w_min_lower <= w_min <= 1.0:
                raise ValueError(f"w_min must be in [{self.w_min_lower}, 1]; got {w_min}")
            self.gamma, self.w_min = None, w_min
        self.form = form
        self.renorm_mean_norm = renorm_mean_norm

    @classmethod
    def from_config(cls, cfg: dict) -> "SoftReweighter":
        """From ``cfg["strategy"]["name"]`` (``soft_reweight``) and ``cfg["strategy"]["sr"]``
        (``form``, ``gamma`` | ``w_min``, ``renorm_mean_norm``).

        ``renorm_mean_norm`` must be a real boolean (YAML ``true`` / ``false``); a quoted string such as
        ``"false"`` is refused, not converted.  An absent key or ``null`` means the default ``False``."""
        st = (cfg or {}).get("strategy") or {}
        name = str(st.get("name", "")).lower()
        if name not in _CONFIG_NAMES:
            raise ValueError(f"strategy.name={st.get('name')!r} is not SR; expected one of {_CONFIG_NAMES}")
        sr = st.get("sr") or (cfg or {}).get("sr") or {}
        renorm = sr.get("renorm_mean_norm")
        renorm = False if renorm is None else renorm                  # absent / null -> default; anything else is validated
        return cls(form=str(sr.get("form", "amplify")), gamma=sr.get("gamma"), w_min=sr.get("w_min"),
                   renorm_mean_norm=renorm,
                   gamma_max=sr.get("gamma_max", GAMMA_MAX), w_min_lower=sr.get("w_min_lower", W_MIN_LOWER))

    def describe(self) -> dict:
        return {"form": self.form, "gamma": self.gamma, "w_min": self.w_min,
                "renorm_mean_norm": self.renorm_mean_norm}

    # ------------------------------------------------------------------ the weight function
    def weights(self, S: Tensor) -> Tensor:
        """``w(S_i)`` for every patch, ``(N,)``: float64 for float64 scores, float32 otherwise."""
        S = check_scores(S)
        w = 1.0 + self.gamma * S if self.form == "amplify" else self.w_min + (1.0 - self.w_min) * S
        w = w if w.dtype == torch.float64 else w.float()
        if not bool(torch.isfinite(w).all()):
            raise RuntimeError("computed SR weights are not finite")
        return w

    # ------------------------------------------------------------------ re-weighting
    def reweight(self, T: Tensor, S: Tensor):
        """``(T_tilde, weights, info)``: every row of ``T`` scaled by ``w(S_i)``; same shape and dtype as ``T``."""
        if not isinstance(T, Tensor) or not T.is_floating_point():
            raise TypeError(f"T must be a floating-point tensor; got {type(T).__name__}")
        if T.dim() != 2:
            raise ValueError(f"T must be 2-D (N, d); got shape {tuple(T.shape)}")
        if T.shape[0] == 0:
            raise ValueError("T holds zero patches")
        if not bool(torch.isfinite(T).all()):
            raise ValueError("T contains NaN or Inf")
        w = self.weights(S)
        if w.shape[0] != T.shape[0]:
            raise ValueError(f"T has {T.shape[0]} patches but S has {w.shape[0]}")
        work = torch.float64 if T.dtype == torch.float64 else torch.float32     # float64 tokens keep their precision
        T32 = T.detach().to(work)
        out = T32 * w.to(T32.device, work)[:, None]
        norm_before = float(T32.norm(dim=-1).mean())
        scale = 1.0
        if self.renorm_mean_norm:
            norm_after = float(out.norm(dim=-1).mean())
            if norm_after > 0.0:
                scale = norm_before / norm_after
                out = out * scale
        out = out.to(T.dtype)
        if not bool(torch.isfinite(out).all()):
            raise RuntimeError(f"re-weighted tokens overflow {T.dtype} (largest weight {float(w.max()):.4g}); "
                               "lower gamma or use a wider dtype")
        info = {"weight_min": float(w.min()), "weight_max": float(w.max()), "weight_mean": float(w.mean()),
                "mean_norm_before": norm_before, "mean_norm_after": float(out.float().norm(dim=-1).mean()),
                "renorm_scale": scale, "max_abs_after": float(out.float().abs().max()),
                "changed": bool(not torch.equal(out, T.detach())), **self.describe()}
        return out, w, info

    # ------------------------------------------------------------------ generation
    def apply(self, runner, scored) -> SRResult:
        """Generate from the re-weighted tokens of an already scored image.

        ``scored`` is a ``ScoredImage``; ``runner`` must still hold its prompt (the same strict
        safeguard as HT: otherwise ``RuntimeError`` before anything is generated).  All N tokens are
        passed, in order.
        """
        T, scores = scored.T, scored.scores
        if T.dim() != 2:
            raise ValueError(f"T must be 2-D (N, d); got shape {tuple(T.shape)}")
        if T.shape[0] != scores.S.shape[0]:
            raise ValueError(f"T has {T.shape[0]} patches but S has {scores.S.shape[0]}")
        check_prompt_state(runner, scored)
        tokens, w, info = self.reweight(T, scores.S)
        gen = runner.generate_from_tokens(tokens)
        logger.debug("SR %s: %d tokens, weights in [%.4f, %.4f]", self.form, tokens.shape[0],
                     info["weight_min"], info["weight_max"])
        return SRResult(tokens=tokens, weights=w, answer=gen.text, token_ids=gen.token_ids, form=self.form,
                        gamma=self.gamma, w_min=self.w_min, renorm_mean_norm=self.renorm_mean_norm,
                        n_tokens=int(tokens.shape[0]), n_patches=int(T.shape[0]), info=info)

    def __call__(self, runner_scorer, image, question: str) -> SRResult:
        """Score ``image`` for ``question`` with the ``RunnerScorer`` and answer from the re-weighted tokens."""
        scored = runner_scorer.score(image, question)
        return self.apply(runner_scorer.runner, scored)

    @torch.no_grad()
    def effect_check(self, runner, scored) -> dict:
        """Do scaled and unscaled visual tokens give different LLM outputs?  (report §5.3.4.2 / Table 6.1)

        Compares the embedding sequences and the next-token logits at the last prompt position for
        the unweighted ``T`` and the re-weighted ``T~``.  Nothing is generated and the runner's
        state is not changed.
        """
        check_prompt_state(runner, scored)
        tokens, _, _ = self.reweight(scored.T, scored.scores.S)
        e0, _ = runner.build_inputs_embeds(scored.T)
        e1, mask = runner.build_inputs_embeds(tokens)
        l0 = runner.language_model(inputs_embeds=e0, attention_mask=mask).logits[:, -1].float()
        l1 = runner.language_model(inputs_embeds=e1, attention_mask=mask).logits[:, -1].float()
        d_emb = float((e0.float() - e1.float()).abs().max())
        d_log = float((l0 - l1).abs().max())
        return {"embeds_max_abs_diff": d_emb, "logits_max_abs_diff": d_log,
                "top1_unchanged": bool(l0.argmax(-1).equal(l1.argmax(-1))),
                "scaled_differs": bool(d_emb > 0.0 and d_log > 0.0), **self.describe()}
