"""
ht_selection.py — LADP
======================
HT (Hard Token selection): keep the ``k`` highest-priority visual tokens, drop the rest,
and let LLaVA answer from the kept tokens only.

    RunnerScorer.score(image, question) ─► E, T, X and S, L (per patch, N = 576)
                                              │
        rank patches: S desc, then L desc, then patch index asc      (deterministic)
        keep the first k, then put them back in ORIGINAL spatial order
                                              │
        T[idx]  — (k, 4096) rows; the other 576 − k tokens are REMOVED, not zeroed
                                              │
        LlavaRunner.generate_from_tokens(T[idx])  ─►  answer

* Budgets: the primary budget is 144; 288, 384, 432 and 504 are also supported.  Anything
  else is refused.
* Ties are broken deterministically: highest priority ``S``, then highest raw loss ``L``,
  then lowest patch index.  (``PriorityModule.top_k_indices`` uses ``torch.topk``, whose
  tie order is unspecified, so it is not used here.)
* No scoring is computed here: ``S`` and ``L`` come from ``ScoreEngine`` via ``RunnerScorer``.
  This module only ranks, slices ``T`` and calls the runner.
* The baseline path of the runner is not touched.

SR and HRR are separate strategies and are not implemented here.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Sequence

import torch
from torch import Tensor

from .score_engine import PatchScores

logger = logging.getLogger(__name__)


def check_prompt_state(runner, scored) -> None:
    """Raise ``RuntimeError`` unless ``runner`` still holds the prompt ``scored`` was scored from.

    ``generate_from_tokens`` answers for whatever prompt the runner currently holds; if another
    image or question was prepared after ``scored`` was produced, the answer would be for the
    wrong query.  Nothing is generated in that case.

    The state identity is the runner's ``PreparedInput`` object itself (``runner.current_prompt``):
    every ``prepare`` / ``prepare_tensors`` call creates a new one, so even the same image and
    question prepared a second time is a different state, and a result scored from the first is
    stale.  ``scored`` refers to its object weakly; once that object has been released it can no
    longer be the runner's current prompt (the runner holds its current one strongly), so a dead
    reference is stale too, and a live one cannot be confused with another object.
    Using a result repeatedly while the runner still holds its state is allowed and gives the
    same answer each time.
    """
    ref = getattr(scored, "prepared_ref", None)
    if ref is None:
        raise RuntimeError("This scored result carries no prepared prompt, so it cannot be tied to the "
                           "runner's current prompt. Produce it with RunnerScorer.score() / score_prepared().")
    expected = ref()
    current = getattr(runner, "current_prompt", None)
    if current is None:
        raise RuntimeError("The runner holds no prepared prompt (or does not expose `current_prompt`), so the "
                           "prompt of this scored result cannot be verified; refusing to generate.")
    if expected is None or current is not expected:
        raise RuntimeError(
            "Stale scored result: the runner has prepared a different image/question since this result "
            "was scored (even preparing the same image and question again creates a new state), "
            "so generating now could answer the wrong query. Score again with RunnerScorer.score "
            "and use the new result.")


PRIMARY_BUDGET = 144
SUPPORTED_BUDGETS = (144, 288, 384, 432, 504)
_CONFIG_NAMES = ("hard_threshold", "hard_token_selection", "ht")


@dataclass
class HTResult:
    """Outcome of one HT run."""
    indices: Tensor              # (k,) long, ascending (original spatial order)
    tokens: Tensor               # (k, dt) the selected rows of T, in that order
    answer: Optional[str]        # decoded answer (None if the runner has no processor)
    token_ids: Tensor            # (n_new,) generated ids, prompt excluded
    budget: int                  # requested k
    n_selected: int              # tokens actually passed to generation (== budget)
    n_patches: int               # N, patches scored (576)


def _sortable(t: Tensor) -> Tensor:
    """CPU copy for sorting.  float32 and float64 are used as they are (no precision is dropped, so
    distinct float64 scores are never merged into ties); half / bfloat16 are widened to float32,
    which is exact."""
    t = t.detach().cpu()
    return t.float() if t.dtype in (torch.float16, torch.bfloat16) else t


def rank_patches(S: Tensor, L: Tensor) -> Tensor:
    """All patch indices, best first: ``S`` descending, ties by ``L`` descending, then index ascending."""
    for name, t in (("S", S), ("L", L)):
        if not isinstance(t, Tensor) or not t.is_floating_point():
            raise TypeError(f"{name} must be a floating-point tensor; got {type(t).__name__}")
        if t.dim() != 1:
            raise ValueError(f"{name} must be 1-D (N,); got shape {tuple(t.shape)}")
        if not bool(torch.isfinite(t).all()):
            raise ValueError(f"{name} contains NaN or Inf")
    if S.shape != L.shape:
        raise ValueError(f"S and L must have the same shape; got {tuple(S.shape)} and {tuple(L.shape)}")
    if S.numel() == 0:
        raise ValueError("S and L hold zero patches")
    S, L = _sortable(S), _sortable(L)                                    # float32 / float64 keep their precision
    order = torch.arange(S.numel())                                     # index ascending
    order = order[torch.sort(L[order], descending=True, stable=True).indices]   # then L descending
    order = order[torch.sort(S[order], descending=True, stable=True).indices]   # then S descending
    return order


class HardTokenSelector:
    """Select the top-``k`` patches by priority and generate from them.

    Parameters
    ----------
    k : token budget; must be one of ``budgets`` (default 144, 288, 384, 432, 504).
    budgets : the budgets this selector accepts.  Only the tests (tiny models with 16
        patches) change it.
    """

    def __init__(self, k: int = PRIMARY_BUDGET, budgets: Sequence[int] = SUPPORTED_BUDGETS) -> None:
        self.budgets = tuple(int(b) for b in budgets)
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError(f"k must be an int; got {type(k).__name__}")
        if k not in self.budgets:
            raise ValueError(f"k={k} is not a supported budget; use one of {self.budgets}")
        self.k = k

    @classmethod
    def from_config(cls, cfg: dict) -> "HardTokenSelector":
        """From ``cfg["strategy"]`` (``name: hard_threshold``, ``top_k: 144``)."""
        st = (cfg or {}).get("strategy") or {}
        name = str(st.get("name", "")).lower()
        if name not in _CONFIG_NAMES:
            raise ValueError(f"strategy.name={st.get('name')!r} is not HT; expected one of {_CONFIG_NAMES}")
        return cls(int(st.get("top_k", PRIMARY_BUDGET)))

    # ------------------------------------------------------------------ selection
    def select(self, scores: PatchScores) -> Tensor:
        """Indices of the ``k`` best patches, ascending (original spatial order)."""
        return self.select_from(scores.S, scores.L)

    def select_from(self, S: Tensor, L: Tensor) -> Tensor:
        order = rank_patches(S, L)
        n = order.numel()
        if self.k > n:
            raise ValueError(f"budget k={self.k} exceeds the number of patches N={n}")
        return torch.sort(order[: self.k]).values                        # restore spatial order

    # ------------------------------------------------------------------ generation
    def apply(self, runner, scored) -> HTResult:
        """Generate from the selected tokens of an already scored image.

        ``scored`` is a ``ScoredImage`` (``T``, ``scores`` and the prompt it was scored from).
        ``runner`` must still hold that prompt (``RunnerScorer.score`` leaves it prepared there);
        otherwise ``RuntimeError`` is raised before anything is generated.
        """
        T, scores = scored.T, scored.scores
        if T.dim() != 2:
            raise ValueError(f"T must be 2-D (N, d); got shape {tuple(T.shape)}")
        if T.shape[0] != scores.S.shape[0] or T.shape[0] != scores.L.shape[0]:
            raise ValueError(f"T has {T.shape[0]} patches but S/L have {scores.S.shape[0]}/{scores.L.shape[0]}")
        check_prompt_state(runner, scored)                               # same image + question, or refuse
        idx = self.select(scores)
        tokens = T[idx]                                                  # rows removed, none zeroed
        gen = runner.generate_from_tokens(tokens)
        logger.debug("HT: kept %d / %d tokens", tokens.shape[0], T.shape[0])
        return HTResult(indices=idx, tokens=tokens, answer=gen.text, token_ids=gen.token_ids,
                        budget=self.k, n_selected=int(tokens.shape[0]), n_patches=int(T.shape[0]))

    def __call__(self, runner_scorer, image, question: str) -> HTResult:
        """Score ``image`` for ``question`` with the ``RunnerScorer`` and answer from the kept tokens."""
        scored = runner_scorer.score(image, question)
        return self.apply(runner_scorer.runner, scored)
