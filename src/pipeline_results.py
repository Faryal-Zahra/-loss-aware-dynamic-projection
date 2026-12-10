"""
pipeline_results.py — LADP
==========================
Memory management and serialisation for ``PipelineResult`` (Stage 2A).

A ``PipelineResult.detail`` is the merged module's own result object.  For SR and HRR it holds a FULL copy of the visual tokens
(``tokens``: 576 x 4096 fp16 = 4.5 MiB for SR, 9 MiB for HRR with one crop, 13.5 MiB with two); an evaluation loop that keeps every
result in a list would hold about 17 / 33 / 50 GiB for the 3,800-sample tuning split.  Nothing in ``LadpPipeline`` keeps a hidden
reference (a result's tokens are freed as soon as the caller drops it), so the fix belongs to the caller: slim each result right
after it is produced and keep only the slim one.

    slim_result(result)      a NEW ``PipelineResult`` whose ``detail`` is a small ``DetailSummary``: the big ``tokens`` (SR / HRR),
                             and any ``features`` / ``logits``, are dropped and their names listed in ``DetailSummary.dropped``;
                             everything an evaluation or a debugging session needs is kept (see below).  Every tensor it keeps is a
                             CPU copy with a storage of its own (so it never pins a larger buffer, e.g. a view of the whole prompt).
                             The input is not touched; slimming a slim result gives an equal copy.
    result_to_record(r)      a JSON-safe ``dict`` (ints, floats, strings, lists); the same for a full and for its slim result.
                             Non-finite floats (HRR's ``mass`` can be +-inf) become the strings ``"inf"`` / ``"-inf"`` / ``"nan"``,
                             so ``json.dumps(record, allow_nan=False)`` always works.
    retained_bytes(obj)      the bytes of tensor storage reachable from ``obj`` (each storage once, views counted by their storage).

Kept per detail type (the generated ids, the answer, ``kept``, ``params`` and the counts live on the ``PipelineResult`` itself):
    GenerationResult   nothing more (``features``, when present, is dropped)
    PositionedResult   first_new_position, position_mode, n_prompt_tokens, n_kept, stop_reason, positions (int32); ``logits`` dropped
    SRResult           form, gamma, w_min, renorm_mean_norm, n_tokens, n_patches, info, weights; ``tokens`` dropped
    HRRResult          n_base, n_extra, n_crops, region, info, every crop's window / box / zoom / source_gain; ``tokens`` dropped
    None               allowed (nothing to keep)

A detail of any other type is NOT guessed at and NOT passed through: ``slim_detail`` raises ``TypeError`` naming the type, because
an unknown object may hold large tensors that this module cannot account for.  Likewise a tensor or an arbitrary object inside a
kept ``info`` / ``params`` dict is refused.  Nothing here changes ``LadpPipeline`` or any merged module.
"""

from __future__ import annotations

import dataclasses
import math
import numbers
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import torch
from torch import Tensor

from .hrr_reencoding import HRRResult
from .ladp_pipeline import PipelineResult
from .llava_runner import GenerationResult
from .positioned_generation import PositionedResult
from .sr_reweighting import SRResult

SUPPORTED_DETAILS = ("GenerationResult", "PositionedResult", "SRResult", "HRRResult", "DetailSummary", "None")


@dataclass(frozen=True, eq=False)
class DetailSummary:
    """The small, evaluation-relevant remainder of a ``PipelineResult.detail`` (see the module docstring).

    ``==`` compares what the summary RECORDS (kind, dropped names and the field values, tensors by value); it is not hashable."""
    kind: str                                                    # the type name of the detail this was made from ("None" for no detail)
    fields: Dict[str, Any] = field(default_factory=dict)         # python scalars / lists / dicts and small CPU tensors only
    dropped: Tuple[str, ...] = ()                                # names of the large fields that were not kept

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, DetailSummary):
            return NotImplemented
        return (self.kind, tuple(self.dropped), _jsonable(self.fields)) == (other.kind, tuple(other.dropped), _jsonable(other.fields))


# ---------------------------------------------------------------------------- helpers
def _own(t: Tensor, dtype=None) -> Tensor:
    """A CPU copy of ``t`` with a tight storage of its own (never a view of a larger buffer)."""
    t = t.detach().cpu()
    if dtype is not None and t.dtype != dtype:
        t = t.to(dtype)
    return t.clone(memory_format=torch.contiguous_format)


def _plain(value: Any, where: str) -> Any:
    """``value`` as plain python (copied); tensors and arbitrary objects are refused, never silently kept."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        return float(value)
    if isinstance(value, (list, tuple)):
        return [_plain(v, f"{where}[{i}]") for i, v in enumerate(value)]
    if isinstance(value, Mapping):
        bad = [k for k in value if not isinstance(k, str)]
        if bad:
            raise TypeError(f"{where}: dict keys must be strings; got {type(bad[0]).__name__} {bad[0]!r}")
        return {k: _plain(v, f"{where}[{k!r}]") for k, v in value.items()}
    raise TypeError(f"{where}: a value of type {type(value).__module__}.{type(value).__qualname__} cannot be kept in a slim result "
                    "(tensors and arbitrary objects are refused, not silently retained)")


def _type_name(obj: Any) -> str:
    t = type(obj)
    return f"{t.__module__}.{t.__qualname__}"


# ---------------------------------------------------------------------------- slimming
def slim_detail(detail: Any) -> DetailSummary:
    """The ``DetailSummary`` of a ``PipelineResult.detail``; ``TypeError`` for a type this module does not know."""
    if isinstance(detail, DetailSummary):
        return DetailSummary(detail.kind, _copy_fields(detail.fields), tuple(detail.dropped))
    if detail is None:
        return DetailSummary("None")
    if isinstance(detail, SRResult):
        return DetailSummary("SRResult", {
            "form": detail.form, "gamma": _plain(detail.gamma, "SRResult.gamma"), "w_min": _plain(detail.w_min, "SRResult.w_min"),
            "renorm_mean_norm": bool(detail.renorm_mean_norm), "n_tokens": int(detail.n_tokens), "n_patches": int(detail.n_patches),
            "info": _plain(detail.info, "SRResult.info"), "weights": _own(detail.weights)}, ("tokens",))
    if isinstance(detail, HRRResult):
        crops = [{"window": _plain(dataclasses.asdict(c.window), "HRRResult.crops[].window"),
                  "box": None if c.box is None else [int(v) for v in c.box], "zoom": float(c.zoom), "source_gain": float(c.source_gain)}
                 for c in detail.crops]
        return DetailSummary("HRRResult", {
            "n_base": int(detail.n_base), "n_extra": int(detail.n_extra), "n_crops": int(detail.n_crops), "region": detail.region,
            "info": _plain(detail.info, "HRRResult.info"), "crops": crops}, ("tokens",))
    if isinstance(detail, PositionedResult):
        return DetailSummary("PositionedResult", {
            "first_new_position": int(detail.first_new_position), "position_mode": detail.position_mode,
            "n_prompt_tokens": int(detail.n_prompt_tokens), "n_kept": int(detail.n_kept), "stop_reason": detail.stop_reason,
            "positions": _own(detail.positions, torch.int32)}, ("logits",) if detail.logits is not None else ())
    if isinstance(detail, GenerationResult):
        return DetailSummary("GenerationResult", {}, ("features",) if detail.features is not None else ())
    raise TypeError(f"cannot slim a PipelineResult.detail of type {_type_name(detail)}: it may hold large tensors that this module "
                    f"cannot account for. Supported: {', '.join(SUPPORTED_DETAILS)}. Convert it to one of these (or extend "
                    "slim_detail) instead of passing it through.")


def _copy_fields(fields: Mapping) -> Dict[str, Any]:
    bad = [k for k in fields if not isinstance(k, str)]
    if bad:                                                       # the same rule as ``_plain`` applies to dict keys
        raise TypeError(f"DetailSummary.fields: dict keys must be strings; got {type(bad[0]).__name__} {bad[0]!r}")
    out: Dict[str, Any] = {}
    for k, v in fields.items():
        out[k] = _own(v) if torch.is_tensor(v) else _plain(v, f"DetailSummary.fields[{k!r}]")
    return out


def slim_result(result: PipelineResult) -> PipelineResult:
    """A new ``PipelineResult`` that holds no large tensor (see the module docstring); ``result`` itself is not modified."""
    if not isinstance(result, PipelineResult):
        raise TypeError(f"slim_result needs a PipelineResult; got {_type_name(result)}")
    return PipelineResult(
        strategy=result.strategy, params=_plain(result.params, "PipelineResult.params"), answer=result.answer,
        token_ids=_own(result.token_ids), n_visual_tokens=int(result.n_visual_tokens), position_mode=result.position_mode,
        kept=None if result.kept is None else _own(result.kept), detail=slim_detail(result.detail))


# ---------------------------------------------------------------------------- records
def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, str)):
        return value
    if torch.is_tensor(value):
        return _jsonable(value.detach().cpu().tolist())
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        v = float(value)
        return v if math.isfinite(v) else ("nan" if math.isnan(v) else ("inf" if v > 0 else "-inf"))
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    raise TypeError(f"cannot write a value of type {_type_name(value)} to a record")


def result_to_record(result: PipelineResult) -> Dict[str, Any]:
    """A JSON-safe dict of everything a result keeps; identical for a full result and for ``slim_result`` of it."""
    s = slim_result(result)
    return {"strategy": s.strategy, "params": _jsonable(s.params), "answer": s.answer, "token_ids": _jsonable(s.token_ids),
            "n_visual_tokens": s.n_visual_tokens, "position_mode": s.position_mode,
            "kept": None if s.kept is None else _jsonable(s.kept),
            "detail": {"kind": s.detail.kind, "dropped": list(s.detail.dropped), "fields": _jsonable(s.detail.fields)}}


# ---------------------------------------------------------------------------- accounting
def retained_bytes(obj: Any) -> int:
    """Bytes of tensor storage reachable from ``obj`` through dataclass fields, dicts, lists, tuples and sets.

    Every storage is counted once, however many views / tensors share it, and a view counts its WHOLE storage (what it keeps
    alive).  Other object types are not entered.  Cycles are safe."""
    seen, keep, storages = set(), [], {}

    def walk(o: Any) -> None:
        if id(o) in seen:
            return
        seen.add(id(o))
        keep.append(o)                                            # keeps ids stable while walking
        if torch.is_tensor(o):
            st = o.untyped_storage()
            n = int(st.nbytes())
            if n:
                storages[(str(o.device), int(st.data_ptr()))] = n
        elif dataclasses.is_dataclass(o) and not isinstance(o, type):
            for f in dataclasses.fields(o):
                walk(getattr(o, f.name))
        elif isinstance(o, Mapping):
            for v in o.values():
                walk(v)
        elif isinstance(o, (list, tuple, set, frozenset)):
            for v in o:
                walk(v)

    walk(obj)
    return sum(storages.values())
