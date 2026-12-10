"""
ladp_eval.py — LADP
===================
The evaluation core (Stage 2C): score every selected VizWiz TUNING sample ONCE, then run every configured strategy on that same scored result as a
separate alternative, and store one small row per (sample, strategy).  Inference only; nothing here trains, downloads or writes a checkpoint.

    selected tuning indices (all < 3800, sorted)
      for each sample not yet complete:
          image  ──► scorer.score ──► ScoredImage                    timed once: score_ms, score_peak_alloc_mib
          for each strategy id (fixed order, never combined):
              LadpPipeline(...).run_scored(scored, image)            timed: gen_ms, peak allocated / reserved GPU memory
              slim_result ──► row                                    only the slim result is kept (Stage 2A); the full one is dropped at once
          ResultStore.append_sample(idx, rows)                       ONE write + fsync = the sample is complete

Held-out protection (the boundary is 3800, never configurable upward, no CLI flag)
  * ``select_indices`` refuses any index >= 3800 BEFORE anything is opened;
  * ``load_annotations`` drops the records >= 3800 right after parsing the file (they are never indexed, logged or iterated);
  * the loop asserts ``idx < 3800`` before every image access; ``load_reference_predictions`` stops at the first row of index >= 3800 without parsing it.

Latency / memory definitions (design notes are in the pull request description, not in the repository)
  * ``score_ms``   prepare + vision pass + g_phi + CLIP relevance for the sample (shared by all strategies);
  * ``gen_ms``     ``run_scored`` of ONE strategy, with ``torch.cuda.synchronize()`` before and after.  NOTE: baseline's ``generate`` runs the vision
                   tower itself, the token-based strategies reuse the tokens from scoring, so ``gen_ms`` is not like-for-like across them;
  * ``end_to_end_ms``  ``gen_ms`` plus ``score_ms`` when the strategy needs the scoring (everything except baseline), i.e. the cost of obtaining the answer;
  * ``peak_alloc_mib`` / ``peak_reserved_mib``  CUDA peaks since a ``reset_peak_memory_stats()`` just before the strategy (``peak_reserved`` also shows
    cached blocks of earlier strategies and is informational); ``alloc_before_mib`` is the resident level, so ``peak_alloc - alloc_before`` is the transient.
  * Warm-up samples keep their predictions and accuracy; only the latency statistics leave them out.
"""

from __future__ import annotations

import csv
import gc
import io
import json
import math
import re
import statistics
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import torch

from . import ladp_pipeline as lp
from .eval_store import SCHEMA_VERSION, ResultStore, check_strategy_ids, dumps_json, run_key, sha256_file
from .pipeline_results import result_to_record, slim_result
from .random_select import CONFIG_NAMES as RANDOM_NAMES
from .random_select import random_strategy_from_config
from . import ht_variants
from . import hrr_b2
from .vqa_eval import answer_strings, any_match, norm, vqa_acc

HELDOUT_START = 3800
DETAIL_LEVELS = ("lean", "full")
ON_ERROR = ("stop", "continue")
DEFAULT_WARMUP = 2
MIB = 2 ** 20
_ID = re.compile(r"^[A-Za-z0-9_.\-]+$")
_EVAL_KEYS = frozenset({"name", "base_config", "samples", "strategies", "detail", "warmup", "on_error"})
_ENTRY_KEYS = frozenset({"id", "name", "top_k", "position_mode", "sr", "hrr", "seeds", "map"})
_SAMPLE_MODES = ("first", "indices", "ranges", "random")
# how much a run's numbers may be trusted.  "confirmatory" is deliberately NOT available: it needs a pre-registered hypothesis (a later stage).
MATURITY_LEVELS = ("exploratory", "preliminary")
MATURITY_NOTE = ("Not a confirmatory result: one run, no pre-registered hypothesis, no confidence intervals, strategy parameters untuned. Read the accuracy "
                 "together with the answer-type breakdown, the answerable-only accuracy and the unanswerable-answer rate: on VizWiz a model that answers "
                 "'unanswerable' more often gains accuracy on unanswerable questions without seeing more.")


class EvalConfigError(ValueError):
    """The evaluation configuration is invalid."""


def _int(value, name: str, lo: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise EvalConfigError(f"{name} must be an integer; got {type(value).__name__} {value!r}")
    if lo is not None and value < lo:
        raise EvalConfigError(f"{name} must be >= {lo}; got {value}")
    return value


# ============================================================================ configuration
@dataclass(frozen=True)
class StrategyEntry:
    id: str
    name: str
    params: Dict[str, Any]
    seeds: Optional[Tuple[int, ...]]            # RandomSelect only


@dataclass(frozen=True)
class EvalConfig:
    name: str
    base_config: Optional[str]
    samples: Dict[str, Any]
    entries: Tuple[StrategyEntry, ...]
    detail: str
    warmup: int
    on_error: str

    def as_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "base_config": self.base_config, "samples": self.samples, "detail": self.detail, "warmup": self.warmup,
                "on_error": self.on_error,
                "strategies": [{"id": e.id, "name": e.name, **e.params, **({"seeds": list(e.seeds)} if e.seeds is not None else {})} for e in self.entries]}


def parse_eval_config(cfg: Any) -> EvalConfig:
    """Validate an evaluation config (the parsed YAML).  Strategy parameters are validated later by the strategies' own factories."""
    if not isinstance(cfg, Mapping):
        raise EvalConfigError(f"the evaluation config must be a mapping; got {type(cfg).__name__}")
    extra_top = sorted(k for k in cfg if k != "evaluation")
    if extra_top:
        raise EvalConfigError(f"unknown top-level key(s) {extra_top}: the file holds one 'evaluation' section (there is no held-out switch)")
    ev = cfg.get("evaluation")
    if not isinstance(ev, Mapping):
        raise EvalConfigError("the config needs an 'evaluation' section")
    unknown = sorted((k for k in ev if k not in _EVAL_KEYS), key=str)
    if unknown:
        raise EvalConfigError(f"unknown evaluation key(s) {unknown}; allowed: {sorted(_EVAL_KEYS)}")
    name = ev.get("name")
    if not isinstance(name, str) or not _ID.match(name):
        raise EvalConfigError(f"evaluation.name must be a string of letters, digits, '_', '.', '-'; got {name!r}")
    base = ev.get("base_config")
    if base is not None and (not isinstance(base, str) or not base):
        raise EvalConfigError(f"evaluation.base_config must be a path string; got {base!r}")
    samples = ev.get("samples")
    if not isinstance(samples, Mapping) or len(samples) != 1 or next(iter(samples)) not in _SAMPLE_MODES:
        raise EvalConfigError(f"evaluation.samples must hold exactly one of {_SAMPLE_MODES}; got {samples!r}")
    detail = ev.get("detail", "lean")
    if detail not in DETAIL_LEVELS:
        raise EvalConfigError(f"evaluation.detail must be one of {DETAIL_LEVELS}; got {detail!r}")
    warmup = _int(ev.get("warmup", DEFAULT_WARMUP), "evaluation.warmup", 0)
    on_error = ev.get("on_error", "stop")
    if on_error not in ON_ERROR:
        raise EvalConfigError(f"evaluation.on_error must be one of {ON_ERROR}; got {on_error!r}")
    strategies = ev.get("strategies")
    if not isinstance(strategies, (list, tuple)) or not strategies:
        raise EvalConfigError("evaluation.strategies must be a non-empty list")
    entries: List[StrategyEntry] = []
    for i, s in enumerate(strategies):
        if not isinstance(s, Mapping):
            raise EvalConfigError(f"evaluation.strategies[{i}] must be a mapping")
        bad = sorted((k for k in s if k not in _ENTRY_KEYS), key=str)
        if bad:
            raise EvalConfigError(f"evaluation.strategies[{i}]: unknown key(s) {bad}; allowed: {sorted(_ENTRY_KEYS)} (a seed belongs in 'seeds')")
        sid, sname = s.get("id"), s.get("name")
        if not isinstance(sid, str) or not _ID.match(sid):
            raise EvalConfigError(f"evaluation.strategies[{i}].id must be a string of letters, digits, '_', '.', '-'; got {sid!r}")
        if not isinstance(sname, str):
            raise EvalConfigError(f"evaluation.strategies[{i}].name must be a string; got {sname!r}")
        is_random = sname.lower() in RANDOM_NAMES
        seeds = s.get("seeds")
        if is_random:
            if not isinstance(seeds, (list, tuple)) or not seeds:
                raise EvalConfigError(f"strategy {sid!r} (RandomSelect) needs 'seeds': a non-empty list of integers (the seed is always explicit)")
            seeds = tuple(_int(x, f"strategy {sid!r} seed", 0) for x in seeds)
            if len(set(seeds)) != len(seeds):
                raise EvalConfigError(f"strategy {sid!r}: duplicate seeds {list(seeds)}")
        elif seeds is not None:
            raise EvalConfigError(f"strategy {sid!r}: 'seeds' belongs to RandomSelect only")
        params = {k: v for k, v in s.items() if k not in ("id", "name", "seeds")}
        entries.append(StrategyEntry(sid, sname, params, seeds))
    return EvalConfig(name, base, dict(samples), tuple(entries), detail, warmup, on_error)


@dataclass
class Slot:
    """One concrete strategy to run: a strategy id (RandomSelect is expanded to one slot per seed) and its ``Strategy`` object."""
    strategy_id: str
    entry_id: str
    kind: str                                   # strategy.name: baseline | identity | ht | sr | hrr | random
    seed: Optional[int]
    strategy: lp.Strategy
    spec: Dict[str, Any]                        # resolved parameters (strategy.describe())


def build_slots(entries: Sequence[StrategyEntry], runner: Any) -> List[Slot]:
    """Build every strategy with the pipeline's / RandomSelect's own validating factories (so their strictness rules apply unchanged)."""
    slots: List[Slot] = []
    for e in entries:
        if e.seeds is not None:
            for seed in e.seeds:
                st = random_strategy_from_config({"strategy": {"name": e.name, "seed": seed, **e.params}})
                slots.append(Slot(f"{e.id}_s{seed}", e.id, st.name, seed, st, st.describe()))
        elif e.name.lower() in ht_variants.NAMES:                 # HT driven by a named score map (S, S_clearclip, L, centre, contrast, ...)
            st = ht_variants.strategy_from_config({"strategy": {"name": e.name, **e.params}})
            slots.append(Slot(e.id, e.id, st.name, None, st, st.describe()))
        elif e.name.lower() in hrr_b2.NAMES:                      # reduced-B2 HRR factorial (content x placement, fixed centre window)
            st = hrr_b2.strategy_from_config({"strategy": {"name": e.name, **e.params}})
            slots.append(Slot(e.id, e.id, st.name, None, st, st.describe()))
        else:
            st = lp.strategy_from_config(runner, {"strategy": {"name": e.name, **e.params}})
            slots.append(Slot(e.id, e.id, st.name, None, st, st.describe()))
    check_strategy_ids([s.strategy_id for s in slots])
    return slots


# ============================================================================ samples (the held-out boundary)
def _tuning_limit(n_records: int, heldout_start: int) -> int:
    return min(int(n_records), int(heldout_start))


def _check_index(i: Any, limit: int, heldout_start: int, where: str) -> int:
    if isinstance(i, bool) or not isinstance(i, int):
        raise EvalConfigError(f"{where}: sample indices must be integers; got {type(i).__name__} {i!r}")
    if i < 0:
        raise EvalConfigError(f"{where}: negative sample index {i}")
    if i >= heldout_start:
        raise EvalConfigError(f"{where}: sample index {i} is at or beyond the held-out boundary ({heldout_start}); held-out samples are never evaluated")
    if i >= limit:
        raise EvalConfigError(f"{where}: sample index {i} does not exist (the annotation file has {limit} tuning records)")
    return i


def select_indices(spec: Mapping[str, Any], n_records: int, heldout_start: int = HELDOUT_START) -> Tuple[int, ...]:
    """Deterministic, ascending, duplicate-free tuning indices.  ``spec`` holds exactly one of ``first`` (N), ``indices`` (list), ``ranges``
    (list of [start, stop)) or ``random`` ({seed, n}: ``random.Random(seed).sample`` of the tuning range, reproducible in the same Python version)."""
    if heldout_start > HELDOUT_START:
        raise EvalConfigError(f"the held-out boundary can only be {HELDOUT_START} or lower; got {heldout_start}")
    if not isinstance(spec, Mapping) or len(spec) != 1 or next(iter(spec)) not in _SAMPLE_MODES:
        raise EvalConfigError(f"samples must hold exactly one of {_SAMPLE_MODES}; got {spec!r}")
    mode, value = next(iter(spec.items()))
    limit = _tuning_limit(n_records, heldout_start)
    if mode == "first":
        n = _int(value, "samples.first", 1)
        if n > heldout_start:
            raise EvalConfigError(f"samples.first={n} would reach the held-out boundary ({heldout_start}); at most {heldout_start} tuning samples exist")
        if n > limit:
            raise EvalConfigError(f"samples.first={n} but the annotation file has only {limit} tuning records")
        return tuple(range(n))
    if mode == "indices":
        if not isinstance(value, (list, tuple)) or not value:
            raise EvalConfigError("samples.indices must be a non-empty list")
        idx = [_check_index(i, limit, heldout_start, "samples.indices") for i in value]
        if len(set(idx)) != len(idx):
            raise EvalConfigError(f"samples.indices has duplicates: {sorted({i for i in idx if idx.count(i) > 1})}")
        return tuple(sorted(idx))
    if mode == "ranges":
        if not isinstance(value, (list, tuple)) or not value:
            raise EvalConfigError("samples.ranges must be a non-empty list of [start, stop) pairs")
        out: List[int] = []
        for r in value:
            if not isinstance(r, (list, tuple)) or len(r) != 2:
                raise EvalConfigError(f"samples.ranges entries must be [start, stop); got {r!r}")
            a, b = _int(r[0], "range start", 0), _int(r[1], "range stop", 0)
            if b <= a:
                raise EvalConfigError(f"empty or reversed range [{a}, {b})")
            if b > heldout_start:
                raise EvalConfigError(f"range [{a}, {b}) reaches the held-out boundary ({heldout_start}); stop must be <= {heldout_start}")
            if b > limit:
                raise EvalConfigError(f"range [{a}, {b}) goes past the {limit} tuning records of the annotation file")
            out.extend(range(a, b))
        if len(set(out)) != len(out):
            raise EvalConfigError("samples.ranges overlap")
        return tuple(sorted(out))
    # random subset
    if not isinstance(value, Mapping) or set(value) != {"seed", "n"}:
        raise EvalConfigError("samples.random must be {seed: int, n: int}")
    seed, n = _int(value["seed"], "samples.random.seed", 0), _int(value["n"], "samples.random.n", 1)
    if n > limit:
        raise EvalConfigError(f"samples.random.n={n} exceeds the {limit} tuning records")
    import random as _random
    return tuple(sorted(_random.Random(seed).sample(range(limit), n)))


@dataclass
class Annotations:
    records: List[Dict[str, Any]]               # tuning records only (index < heldout_start)
    n_total: int                                # records in the file (a count; the held-out ones were dropped)
    sha256: str


def load_annotations(path: Path, heldout_start: int = HELDOUT_START) -> Annotations:
    """Parse ``val.json`` and keep ONLY the records below the boundary; the rest is discarded at once and never indexed or logged."""
    if heldout_start > HELDOUT_START:
        raise EvalConfigError(f"the held-out boundary can only be {HELDOUT_START} or lower; got {heldout_start}")
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise EvalConfigError(f"{path} must hold a JSON list of annotation records")
    n_total = len(data)
    records = data[:heldout_start]
    del data[heldout_start:]
    del data
    for i, r in enumerate(records):
        if not isinstance(r, dict) or not isinstance(r.get("image"), str) or not isinstance(r.get("question"), str) or not isinstance(r.get("answers"), list):
            raise EvalConfigError(f"{path}: record {i} needs string 'image' and 'question' and a list 'answers'")
        if not r["image"] or "/" in r["image"] or "\\" in r["image"] or r["image"].startswith("."):
            raise EvalConfigError(f"{path}: record {i} has an unsafe image name {r['image']!r}")
        answer_strings(r["answers"])                           # raises a clear TypeError on an unsupported answer entry
    return Annotations(records, n_total, sha256_file(path))


def assert_tuning_index(idx: int, heldout_start: int = HELDOUT_START) -> None:
    if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0 or idx >= heldout_start:
        raise EvalConfigError(f"refusing to touch sample index {idx!r}: only tuning indices 0..{heldout_start - 1} may be evaluated")


class ReferenceFormatError(ValueError):
    """The reference-predictions file is not in the expected form (never skipped silently)."""


@dataclass
class ReferencePredictions:
    predictions: Dict[int, str]                 # idx -> prediction, for the requested tuning indices that the file holds
    requested: Tuple[int, ...]                  # the tuning indices that were asked for
    missing: Tuple[int, ...]                    # requested but not found in the file


_IDX_KEY = re.compile(rb'(?<!\\)"idx"\s*:\s*(\d+)')
_IDX_SCAN_BYTES = 512


def read_reference_predictions(path: Path, indices: Sequence[int], heldout_start: int = HELDOUT_START) -> ReferencePredictions:
    """Predictions of an earlier baseline run (``results/baseline/predictions.jsonl``) for the requested tuning indices only.

    The file must be in ascending ``idx`` order, one JSON object per line.  The index of a line is read from the ``"idx"`` field with a byte regex (any
    key order); a line is JSON-decoded ONLY when its index is requested, and the scan stops at the first line whose index is >= ``heldout_start`` (or beyond the
    largest requested index) WITHOUT decoding it, so no held-out prediction is ever decoded.  Anything unexpected below that point -- a line without an index,
    an index out of order or repeated, an undecodable requested line, a requested line without a string ``pred`` -- raises ``ReferenceFormatError`` naming the
    line instead of being skipped.  Requested indices that the file does not hold are reported in ``missing``."""
    want = sorted(set(int(i) for i in indices))
    for i in want:
        assert_tuning_index(i, heldout_start)
    wanted = set(want)
    last = want[-1] if want else -1
    out: Dict[int, str] = {}
    previous = -1
    with open(path, "rb") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            m = _IDX_KEY.search(line[:_IDX_SCAN_BYTES])
            if not m:
                raise ReferenceFormatError(f"{path}: line {n} has no recognisable \"idx\" field in its first {_IDX_SCAN_BYTES} bytes; refusing to skip it")
            i = int(m.group(1))
            if i <= previous:
                raise ReferenceFormatError(f"{path}: line {n} has idx {i} after idx {previous}: the file must be in strictly ascending idx order")
            previous = i
            if i >= heldout_start or i > last:
                break
            if i in wanted:
                try:
                    row = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as e:
                    raise ReferenceFormatError(f"{path}: line {n} (idx {i}) is not valid JSON: {e}") from None
                if not isinstance(row, dict) or row.get("idx") != i or not isinstance(row.get("pred"), str):
                    raise ReferenceFormatError(f"{path}: line {n} (idx {i}) must be an object with the same integer idx and a string pred")
                out[i] = row["pred"]
    return ReferencePredictions(out, tuple(want), tuple(i for i in want if i not in out))


def load_reference_predictions(path: Path, indices: Sequence[int], heldout_start: int = HELDOUT_START) -> Dict[int, str]:
    """The predictions found by ``read_reference_predictions`` (kept for callers that only need the mapping)."""
    return read_reference_predictions(path, indices, heldout_start).predictions


# ============================================================================ metrics
def score_prediction(pred: Optional[str], answers: Sequence[Any]) -> Dict[str, Any]:
    """The project's own metrics: official VQA accuracy and the separate, lenient any-annotator match."""
    if pred is None:
        return {"pred_norm": None, "vqa_acc": None, "any_match": None}
    gts = answer_strings(answers)
    return {"pred_norm": norm(pred), "vqa_acc": float(vqa_acc(pred, gts)), "any_match": bool(any_match(pred, gts))}


# ============================================================================ time and GPU memory
@dataclass
class Measurement:
    ms: float
    peak_alloc_mib: Optional[float]
    peak_reserved_mib: Optional[float]
    alloc_before_mib: Optional[float]


class Probe:
    """``begin()`` ... ``end()`` around one phase: wall time with ``torch.cuda.synchronize()`` on both sides and the CUDA peaks since a reset.
    Without CUDA the memory fields are ``None``.  ``clock`` is injectable for tests."""

    def __init__(self, use_cuda: Optional[bool] = None, clock: Callable[[], float] = time.perf_counter) -> None:
        self.use_cuda = torch.cuda.is_available() if use_cuda is None else bool(use_cuda)
        self._clock = clock
        self._t0 = 0.0
        self._a0: Optional[int] = None

    def _sync(self) -> None:
        if self.use_cuda:
            torch.cuda.synchronize()

    def begin(self) -> None:
        self._sync()
        if self.use_cuda:
            torch.cuda.reset_peak_memory_stats()
            self._a0 = torch.cuda.memory_allocated()
        self._t0 = self._clock()

    def end(self) -> Measurement:
        try:
            self._sync()
        except Exception:                                  # a failed kernel must not hide the original error
            pass
        ms = (self._clock() - self._t0) * 1000.0
        if not self.use_cuda:
            return Measurement(ms, None, None, None)
        return Measurement(ms, torch.cuda.max_memory_allocated() / MIB, torch.cuda.max_memory_reserved() / MIB,
                           (self._a0 or 0) / MIB)


def is_oom(exc: BaseException) -> bool:
    oom_t = getattr(torch.cuda, "OutOfMemoryError", None)
    return (oom_t is not None and isinstance(exc, oom_t)) or "out of memory" in str(exc).lower()


# ============================================================================ rows
def lean_detail(detail: Dict[str, Any]) -> Dict[str, Any]:
    """Replace the long per-position / per-patch lists by their length (the 'lean' level); everything else is kept."""
    fields = dict(detail.get("fields") or {})
    for key in ("positions", "weights"):
        if key in fields:
            fields[f"{key}_len"] = len(fields.pop(key))
    return {**detail, "fields": fields}


def _round(x: Optional[float]) -> Optional[float]:
    return None if x is None else round(float(x), 3)


def _ground_truth_unanswerable(row: Mapping[str, Any]) -> Optional[bool]:
    """Whether the annotators' answer is "unanswerable": from the annotation's ``answerable`` flag, else from ``answer_type``; ``None`` if neither is there."""
    a = row.get("answerable")
    if a in (0, 1) and a is not None:
        return a == 0
    t = row.get("answer_type")
    return (t == "unanswerable") if isinstance(t, str) else None


class _AnswerabilityAcc:
    """The answerable / unanswerable split of ONE strategy's ok rows.  Used by ``summarize`` (new runs) and ``derive_answerability`` (the annotation of
    earlier runs), so both give the same numbers from the same rows."""

    def __init__(self) -> None:
        self.n = 0                                  # ok rows
        self.acc_answerable: List[float] = []
        self.acc_unanswerable: List[float] = []
        self.n_unknown = 0
        self.says_unanswerable = 0                  # predictions equal to "unanswerable" (all ok rows)
        self.says_unanswerable_known = 0            # ... among rows whose answerability is known
        self.true_positive = 0                      # says "unanswerable" and the annotators agree

    def add(self, row: Mapping[str, Any]) -> None:
        self.n += 1
        says = row.get("pred_norm") == "unanswerable"
        self.says_unanswerable += int(says)
        gt_u = _ground_truth_unanswerable(row)
        if gt_u is None:
            self.n_unknown += 1
            return
        (self.acc_unanswerable if gt_u else self.acc_answerable).append(float(row["vqa_acc"]))
        self.says_unanswerable_known += int(says)
        self.true_positive += int(says and gt_u)

    def result(self) -> Dict[str, Any]:
        mean = lambda v: round(statistics.fmean(v), 4) if v else None
        known = len(self.acc_answerable) + len(self.acc_unanswerable)
        return {"n_answerable": len(self.acc_answerable), "n_ground_truth_unanswerable": len(self.acc_unanswerable), "n_answerability_unknown": self.n_unknown,
                "vqa_acc_answerable_only": mean(self.acc_answerable), "vqa_acc_ground_truth_unanswerable_only": mean(self.acc_unanswerable),
                "unanswerable_answer_rate": round(self.says_unanswerable / self.n, 4) if self.n else None,
                "ground_truth_unanswerable_share": round(len(self.acc_unanswerable) / known, 4) if known else None,
                "unanswerable_precision": round(self.true_positive / self.says_unanswerable_known, 4) if self.says_unanswerable_known else None,
                "unanswerable_recall": round(self.true_positive / len(self.acc_unanswerable), 4) if self.acc_unanswerable else None}


def derive_answerability(rows: Iterable[Mapping[str, Any]], heldout_start: int = HELDOUT_START) -> Dict[str, Dict[str, Any]]:
    """``{strategy_id: answerability metrics}`` from stored result rows (only ``status == "ok"`` rows count).  A held-out row is refused."""
    accs: Dict[str, _AnswerabilityAcc] = {}
    for r in rows:
        if r["idx"] >= heldout_start:
            raise ValueError("a held-out row reached the answerability metrics")
        if r["status"] == "ok":
            accs.setdefault(r["strategy_id"], _AnswerabilityAcc()).add(r)
    return {sid: a.result() for sid, a in accs.items()}


def make_row(*, idx: int, image: str, ex: Mapping[str, Any], slot: Slot, status: str, record: Optional[Dict[str, Any]], error: Optional[BaseException],
             score: Measurement, gen: Optional[Measurement], n_patches: int, prompt_tokens_base: int, warmup: bool, detail: str,
             needs_scores: bool) -> Dict[str, Any]:
    pred = record["answer"] if record else None
    n_vis = record["n_visual_tokens"] if record else None
    gts = answer_strings(ex["answers"])
    row: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "run_key": run_key(idx, slot.strategy_id), "idx": idx, "image": image, "strategy": slot.kind,
        "strategy_id": slot.strategy_id, "seed": slot.seed, "status": status,
        "error_type": type(error).__name__ if error is not None else None,
        "error_message": (str(error)[:500] if error is not None else None),
        "pred": pred, "answer_type": ex.get("answer_type"), "answerable": ex.get("answerable"), "gt_answers": gts,
        **score_prediction(pred, ex["answers"]),
        "token_ids": record["token_ids"] if record else None, "n_visual_tokens": n_vis,
        "token_reduction": None if n_vis is None else _round(1.0 - n_vis / n_patches),
        "n_prompt_tokens": None if n_vis is None else prompt_tokens_base + n_vis,
        "position_mode": record["position_mode"] if record else None, "kept": record["kept"] if record else None,
        "params": record["params"] if record else slot.spec, "needs_scores": bool(needs_scores), "matches_baseline": None,
        "score_ms": _round(score.ms), "gen_ms": _round(gen.ms) if gen else None,
        "end_to_end_ms": _round(gen.ms + (score.ms if needs_scores else 0.0)) if gen else None,
        "peak_alloc_mib": _round(gen.peak_alloc_mib) if gen else None, "peak_reserved_mib": _round(gen.peak_reserved_mib) if gen else None,
        "alloc_before_mib": _round(gen.alloc_before_mib) if gen else None,
        "score_peak_alloc_mib": _round(score.peak_alloc_mib), "warmup": bool(warmup),
        "detail": None}
    if record is not None:
        d = record["detail"]
        row["detail"] = lean_detail(d) if detail == "lean" else d
    return row


# ============================================================================ the loop
@dataclass
class RunOutcome:
    status: str                                 # complete | interrupted | stopped_on_error
    n_selected: int
    n_done_this_run: int
    n_complete: int
    error: Optional[Dict[str, Any]] = None


def run_evaluation(*, slots: Sequence[Slot], runner: Any, scorer: Any, records: Sequence[Mapping[str, Any]], indices: Sequence[int],
                   image_dir: Path, load_image: Callable[[Path], Any], store: ResultStore, detail: str = "lean", warmup: int = DEFAULT_WARMUP,
                   on_error: str = "stop", probe: Optional[Probe] = None, stop_requested: Callable[[], bool] = lambda: False,
                   log: Callable[[str], None] = print, heldout_start: int = HELDOUT_START, gc_every: int = 25) -> RunOutcome:
    """Run every slot on every not-yet-complete sample.  Failures are RECORDED (an ``error`` / ``oom`` row), never skipped silently; with
    ``on_error="stop"`` the run stops after writing them (resumable), with ``"continue"`` the remaining strategies and samples go on."""
    if detail not in DETAIL_LEVELS or on_error not in ON_ERROR:
        raise ValueError("bad detail / on_error")
    if on_error == "stop" and not store.retries_errors:
        raise ValueError("on_error='stop' needs a store opened with retry_errors=True: otherwise a failed sample whose strategies all have a row would "
                         "count as complete and the next resume would move past the failure instead of trying it again")
    probe = probe or Probe()
    pipes = {s.strategy_id: lp.LadpPipeline(runner, scorer, s.strategy) for s in slots}
    position = {int(i): n for n, i in enumerate(indices)}
    todo = [i for i in indices if i not in store.complete]
    log(f"{len(indices)} samples selected, {len(indices) - len(todo)} already complete, {len(todo)} to run; strategies: {[s.strategy_id for s in slots]}")
    done_now = 0
    error_info: Optional[Dict[str, Any]] = None
    for k, idx in enumerate(todo, 1):
        if stop_requested():
            return RunOutcome("interrupted", len(indices), done_now, len(store.complete))
        assert_tuning_index(idx, heldout_start)                                      # BEFORE any file access
        ex = records[idx]
        pos = position[idx]
        is_warm = pos < warmup or done_now < warmup                                  # first W of the selection, and the first W of this process
        image = load_image(image_dir / ex["image"])
        probe.begin()
        score_err: Optional[BaseException] = None
        scored = None
        try:
            scored = scorer.score(image, ex["question"])
        except Exception as e:                                                       # recorded, never skipped silently
            score_err = e
        score_m = probe.end()
        if score_err is not None:
            status = "oom" if is_oom(score_err) else "error"
            if status == "oom":
                gc.collect()
                if probe.use_cuda:
                    torch.cuda.empty_cache()
            failing = slots[:1] if on_error == "stop" else slots           # stop: ONE error row, so the sample stays incomplete and is re-run on resume
            err = RuntimeError(f"scoring failed: {type(score_err).__name__}: {score_err}")
            rows = [make_row(idx=idx, image=ex["image"], ex=ex, slot=sl, status=status, record=None, error=err, score=score_m, gen=None, n_patches=1,
                             prompt_tokens_base=0, warmup=is_warm, detail=detail, needs_scores=sl.strategy.needs_scores) for sl in failing]
            error_info = {"idx": idx, "strategy_id": None, "phase": "score", "status": status, "error_type": type(score_err).__name__,
                          "error_message": str(score_err)[:500]}
            log(f"!! sample {idx}: scoring failed ({status}): {type(score_err).__name__}: {str(score_err)[:200]}")
            store.append_sample(idx, rows)
            done_now += 1
            del image, rows
            if on_error == "stop":
                return RunOutcome("stopped_on_error", len(indices), done_now, len(store.complete), error_info)
            continue
        prompt = runner.current_prompt
        n_patches, base = int(scored.T.shape[0]), int(prompt.prompt_len - prompt.n_image_tokens)
        rows: List[Dict[str, Any]] = []
        slim_by_id: Dict[str, Any] = {}
        stop_after = False
        for slot in slots:
            probe.begin()
            err: Optional[BaseException] = None
            res = None
            try:
                res = pipes[slot.strategy_id].run_scored(scored, image)
            except Exception as e:                                                   # recorded below; KeyboardInterrupt is not caught
                err = e
            gen_m = probe.end()
            if err is not None:
                status = "oom" if is_oom(err) else "error"
                if status == "oom":
                    gc.collect()
                    if probe.use_cuda:
                        torch.cuda.empty_cache()
                rows.append(make_row(idx=idx, image=ex["image"], ex=ex, slot=slot, status=status, record=None, error=err, score=score_m, gen=gen_m,
                                     n_patches=n_patches, prompt_tokens_base=base, warmup=is_warm, detail=detail, needs_scores=slot.strategy.needs_scores))
                error_info = {"idx": idx, "strategy_id": slot.strategy_id, "phase": "generate", "status": status, "error_type": type(err).__name__, "error_message": str(err)[:500]}
                log(f"!! sample {idx} strategy {slot.strategy_id}: {status}: {type(err).__name__}: {str(err)[:200]}")
                if on_error == "stop":
                    stop_after = True
                    break
                continue
            slim = slim_result(res)
            del res                                                                  # Stage 2A: from here on only the slim result exists
            record = result_to_record(slim)
            slim_by_id[slot.strategy_id] = slim
            rows.append(make_row(idx=idx, image=ex["image"], ex=ex, slot=slot, status="ok", record=record, error=None, score=score_m, gen=gen_m,
                                 n_patches=n_patches, prompt_tokens_base=base, warmup=is_warm, detail=detail, needs_scores=slot.strategy.needs_scores))
        _mark_identity_vs_baseline(rows, slots, slim_by_id)
        store.append_sample(idx, rows)
        done_now += 1
        accs = ", ".join(f"{r['strategy_id']}={r['vqa_acc']:.2f}" for r in rows if r["vqa_acc"] is not None)
        log(f"[{k}/{len(todo)}] idx={idx} score {score_m.ms:.0f} ms | {accs}")
        del scored, image, rows, slim_by_id
        if gc_every and done_now % gc_every == 0:
            gc.collect()
        if stop_after:
            return RunOutcome("stopped_on_error", len(indices), done_now, len(store.complete), error_info)
    return RunOutcome("complete", len(indices), done_now, len(store.complete), error_info)


def _mark_identity_vs_baseline(rows: List[Dict[str, Any]], slots: Sequence[Slot], slim_by_id: Mapping[str, Any]) -> None:
    base = [s.strategy_id for s in slots if s.kind == "baseline" and s.strategy_id in slim_by_id]
    ident = [s.strategy_id for s in slots if s.kind == "identity" and s.strategy_id in slim_by_id]
    if not base or not ident:
        return
    ref = slim_by_id[base[0]]
    for r in rows:
        if r["strategy_id"] in ident:
            cur = slim_by_id[r["strategy_id"]]
            r["matches_baseline"] = bool(torch.equal(cur.token_ids, ref.token_ids))


# ============================================================================ summaries and derived files
def _stats(values: Sequence[float]) -> Optional[Dict[str, Any]]:
    v = sorted(float(x) for x in values if x is not None)
    if not v:
        return None
    return {"n": len(v), "mean": round(statistics.fmean(v), 4), "median": round(statistics.median(v), 4), "p95": round(v[min(len(v) - 1, int(0.95 * len(v)))], 4),
            "min": round(v[0], 4), "max": round(v[-1], 4)}


def summarize(rows: Iterable[Mapping[str, Any]], slots: Sequence[Slot], *, n_selected: int, heldout_start: int, warmup: int,
              reference: Optional[Mapping[int, str]] = None, reference_requested: Optional[int] = None, maturity: Optional[str] = None,
              provenance: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Tuning-only aggregates.  Warm-up rows count in accuracy / tokens / memory, NOT in the latency statistics.  Every key that existed before the
    answerability metrics, the maturity label and the provenance were added is unchanged (the earlier runs' summaries are still reproduced exactly)."""
    if maturity is not None and maturity not in MATURITY_LEVELS:
        raise ValueError(f"maturity must be one of {MATURITY_LEVELS}; got {maturity!r}")
    acc: Dict[str, Dict[str, Any]] = {s.strategy_id: dict(n=0, ok=0, err=0, oom=0, vqa=[], anym=[], by_type={}, vis=[], red=[], prompt=[], score=[], gen=[],
                                                              e2e=[], pa=[], pr=[], delta=[], per_idx={}, matches=[], ans=_AnswerabilityAcc()) for s in slots}
    base_ids = [s.strategy_id for s in slots if s.kind == "baseline"]
    base_pred: Dict[int, str] = {}
    for r in rows:
        a = acc.get(r["strategy_id"])
        if a is None:
            continue
        if r["idx"] >= heldout_start:
            raise ValueError("a held-out row reached the summary")
        a["n"] += 1
        if r["status"] != "ok":
            a["err" if r["status"] == "error" else "oom"] += 1
            continue
        a["ok"] += 1
        a["ans"].add(r)
        a["vqa"].append(r["vqa_acc"])
        a["anym"].append(1.0 if r["any_match"] else 0.0)
        a["by_type"].setdefault(r["answer_type"], []).append(r["vqa_acc"])
        a["vis"].append(r["n_visual_tokens"])
        a["red"].append(r["token_reduction"])
        a["prompt"].append(r["n_prompt_tokens"])
        a["per_idx"][r["idx"]] = r["vqa_acc"]
        for key, name in (("pa", "peak_alloc_mib"), ("pr", "peak_reserved_mib")):
            if r.get(name) is not None:
                a[key].append(r[name])
        if not r["warmup"]:
            a["score"].append(r["score_ms"]), a["gen"].append(r["gen_ms"]), a["e2e"].append(r["end_to_end_ms"])
        if r.get("matches_baseline") is not None:
            a["matches"].append(1.0 if r["matches_baseline"] else 0.0)
        if r["strategy_id"] in base_ids[:1]:
            base_pred[r["idx"]] = r["pred"]
    out: Dict[str, Any] = {}
    base_per_idx = acc[base_ids[0]]["per_idx"] if base_ids else {}
    mean = lambda v: round(statistics.fmean(v), 4) if v else None
    for s in slots:
        a = acc[s.strategy_id]
        entry = {"kind": s.kind, "seed": s.seed, "params": s.spec, "n": a["n"], "n_ok": a["ok"], "n_error": a["err"], "n_oom": a["oom"],
                 "vqa_acc": mean(a["vqa"]), "any_match_rate": mean(a["anym"]),
                 "by_answer_type": {t: {"n": len(v), "vqa_acc": mean(v)} for t, v in sorted(a["by_type"].items(), key=lambda kv: str(kv[0]))},
                 "n_visual_tokens": _stats(a["vis"]), "token_reduction": _stats(a["red"]), "n_prompt_tokens": _stats(a["prompt"]),
                 "latency_ms_excluding_warmup": {"score": _stats(a["score"]), "gen": _stats(a["gen"]), "end_to_end": _stats(a["e2e"])},
                 "peak_alloc_mib": _stats(a["pa"]), "peak_reserved_mib": _stats(a["pr"]), "answerability": a["ans"].result()}
        if base_per_idx and s.strategy_id != base_ids[0]:
            d = [a["per_idx"][i] - base_per_idx[i] for i in a["per_idx"] if i in base_per_idx]
            entry["paired_vs_baseline"] = {"n_pairs": len(d), "mean_delta_vqa_acc": mean(d)}
        if a["matches"]:
            entry["identity_matches_baseline_rate"] = mean(a["matches"])
        out[s.strategy_id] = entry
    seeds: Dict[str, Any] = {}
    for eid in sorted({s.entry_id for s in slots if s.seed is not None}):
        per = {s.seed: out[s.strategy_id]["vqa_acc"] for s in slots if s.entry_id == eid and out[s.strategy_id]["vqa_acc"] is not None}
        v = list(per.values())
        seeds[eid] = {"per_seed_vqa_acc": {str(k): per[k] for k in sorted(per)}, "n_seeds": len(v), "mean": mean(v) if v else None,
                      "std": round(statistics.stdev(v), 4) if len(v) > 1 else None}
    summary: Dict[str, Any] = {"schema_version": SCHEMA_VERSION, "split": "tuning", "heldout_start": heldout_start, "n_samples_selected": n_selected,
                               "warmup_samples": warmup, "note": "warm-up rows are excluded from latency statistics only", "strategies": out,
                               "random_seed_aggregate": seeds}
    if reference is not None and base_pred:
        both = sorted(set(reference) & set(base_pred))
        same = [i for i in both if reference[i] == base_pred[i]]
        summary["baseline_reproduction"] = {"compared": len(both), "identical_predictions": len(same),
                                            "differences": [{"idx": i, "ours": base_pred[i], "reference": reference[i]} for i in both if i not in same][:20]}
        if reference_requested is not None:
            summary["baseline_reproduction"]["reference_requested"] = int(reference_requested)
    if maturity is not None:
        summary["maturity"] = {"label": maturity, "note": MATURITY_NOTE}
    if provenance is not None:
        summary["provenance"] = dict(provenance)
    return summary


RESULT_COLUMNS = ("idx", "image", "strategy_id", "strategy", "seed", "status", "error_type", "pred", "pred_norm", "vqa_acc", "any_match", "answer_type",
                  "answerable", "n_visual_tokens", "token_reduction", "n_prompt_tokens", "position_mode", "needs_scores", "matches_baseline", "score_ms",
                  "gen_ms", "end_to_end_ms", "peak_alloc_mib", "peak_reserved_mib", "alloc_before_mib", "score_peak_alloc_mib", "warmup")


def _csv_text(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    for r in rows:
        w.writerow(["" if v is None else (str(v).lower() if isinstance(v, bool) else v) for v in r])
    return buf.getvalue()


def write_derived(store: ResultStore, slots: Sequence[Slot], records: Sequence[Mapping[str, Any]], indices: Sequence[int], *, heldout_start: int,
                  warmup: int, reference: Optional[Mapping[int, str]] = None, reference_requested: Optional[int] = None, maturity: Optional[str] = None,
                  provenance: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """``results.csv``, ``samples.csv`` and ``summary.json`` from ``results.jsonl`` (the source of truth), each written atomically."""
    store.write_text("results.csv", _csv_text(RESULT_COLUMNS, ([r.get(c) for c in RESULT_COLUMNS] for r in store.iter_rows())))
    store.write_text("samples.csv", _csv_text(("idx", "image", "question", "answer_type", "answerable", "gt_answers_json"),
                                              ([i, records[i]["image"], records[i]["question"], records[i].get("answer_type"), records[i].get("answerable"),
                                                dumps_json(answer_strings(records[i]["answers"]))] for i in indices)))
    summary = summarize(store.iter_rows(), slots, n_selected=len(indices), heldout_start=heldout_start, warmup=warmup, reference=reference,
                        reference_requested=reference_requested, maturity=maturity, provenance=provenance)
    store.write_json("summary.json", summary)
    return summary
