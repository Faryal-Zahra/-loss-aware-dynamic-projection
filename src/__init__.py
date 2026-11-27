"""
ladp/src — Loss-Aware Dynamic Projection (LADP)
================================================
Public API for the LADP pipeline.

Names are imported lazily (PEP 562), so ``import src.<module>`` does not pull in
every heavy dependency (``transformers`` for ``LlavaAdapter``, ``open_clip`` for the
relevance scorer) — only the module that is actually used.

Typical usage
-------------
::

    from ladp.src import (
        LlavaAdapter,
        LossEstimator, ReconstructionNet, ReconstructionTrainer, NormStats,
        CLIPRelevanceScorer, LLMEmbeddingRelevanceScorer,
        Normaliser,
        PriorityModule,
        ScoreEngine, PatchScores,
    )
"""

import importlib

_LAZY = {
    "LlavaAdapter": ".connector_adapter",
    "ReconstructionNet": ".loss_estimator",
    "LossEstimator": ".loss_estimator",
    "ReconstructionTrainer": ".loss_estimator",
    "NormStats": ".loss_estimator",
    "CLIPRelevanceScorer": ".relevance_scorer",
    "LLMEmbeddingRelevanceScorer": ".relevance_scorer",
    "Normaliser": ".normaliser",
    "PriorityModule": ".priority_module",
    "ScoreEngine": ".score_engine",
    "PatchScores": ".score_engine",
}

__all__ = sorted(_LAZY)


def __getattr__(name):
    if name in _LAZY:
        value = getattr(importlib.import_module(_LAZY[name], __name__), name)
        globals()[name] = value          # cache, so __getattr__ runs once per name
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals()) + __all__)
