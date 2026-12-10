"""Run the EXISTING SR and HRR strategies on another score map (post-hoc VQAv2 evaluation).

``SoftReweighter`` and ``HighResReencoder`` read ``scored.scores.S`` and nothing else.  Here they are handed a copy of the scored image whose ``S``
is another map of the same pass (``scores.extra['S_clearclip']``, built by the same ``priority.forward`` from the same normalised L and the
ClearCLIP relevance), so no line of ``src/`` changes.  The wrapped strategy keeps its name, parameters and generation path; only the ranking
input differs.  ``describe()`` adds ``score_map`` so the choice is part of the run fingerprint.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Dict

from src import ladp_pipeline as lp
from src.ht_variants import valid_map_name

SWAPPABLE = (lp.SR, lp.HRR)


def swap_scores(scored: Any, map_name: str) -> Any:
    """A copy of ``scored`` whose ``scores.S`` is ``scores.extra[map_name]``.  The prepared-prompt reference is kept (so the stale-state check holds)."""
    extra = getattr(scored.scores, "extra", None) or {}
    if map_name not in extra:
        raise KeyError(f"the scores have no {map_name!r}; available: {sorted(extra)}. Configure relevance.extra in the base config.")
    S = extra[map_name]
    if S.shape != scored.scores.S.shape:
        raise ValueError(f"{map_name!r} has {tuple(S.shape)} values but there are {tuple(scored.scores.S.shape)} patches")
    return dataclasses.replace(scored, scores=dataclasses.replace(scored.scores, S=S))


class ScoreMapStrategy(lp.Strategy):
    """``inner`` (an SR or HRR strategy) driven by the score map ``map_name`` instead of the default ``S``."""

    def __init__(self, inner: lp.Strategy, map_name: str) -> None:
        if inner.name not in SWAPPABLE:
            raise ValueError(f"only {SWAPPABLE} can be driven by another score map; got {inner.name!r}")
        name = valid_map_name(map_name)
        if not name.startswith("S_"):
            raise ValueError(f"score_map must be a priority-score variant such as S_clearclip; got {map_name!r}")
        self.inner, self.map = inner, name
        self.name = inner.name
        self.needs_scores = True

    def describe(self) -> Dict[str, Any]:
        return {**self.inner.describe(), "score_map": self.map}

    def run(self, runner, scored, image=None):
        return self.inner.run(runner, swap_scores(scored, self.map), image)


def apply_score_map(slots, map_name: str):
    """Wrap every SR / HRR slot in place; the other slots are untouched.  Refuses a config in which nothing would change."""
    n = 0
    for s in slots:
        if s.kind in SWAPPABLE:
            s.strategy = ScoreMapStrategy(s.strategy, map_name)
            s.spec = s.strategy.describe()
            n += 1
    if not n:
        raise ValueError("score_map is set but the configuration has no SR or HRR strategy")
    return slots
