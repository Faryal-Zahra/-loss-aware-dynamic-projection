"""Paired comparisons with image-level resampling.

The resampling unit is the IMAGE: all questions of an image are drawn, or sign-flipped, together.  The estimate is the question-weighted mean of
the per-question paired difference.

* 95% interval: percentile bootstrap over images.
* p-value: two-sided sign-flip permutation of the per-image difference sums.
* One primary comparison, tested at alpha without correction.  The secondary comparisons form one family, Holm-adjusted.
* Random seeds are averaged per question into one arm before anything is compared.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Sequence

import numpy as np


class AnalysisError(ValueError):
    """The results cannot be compared in pairs."""


def per_arm(rows: Iterable[Mapping[str, Any]], field: str = "vqa_acc"):
    """``({arm: {question_id: score}}, {question_id: image_id}, {question_id: answer_type})``.  Every arm must cover the same questions, all ``ok``."""
    raw: Dict[str, Dict[int, Dict[Any, float]]] = {}
    image: Dict[int, int] = {}
    atype: Dict[int, str] = {}
    for r in rows:
        if r["status"] != "ok":
            raise AnalysisError(f"row {r['run_key']} has status {r['status']!r}: finish or retry the run first (no question is dropped silently)")
        seed, sid = r.get("seed"), r["strategy_id"]
        arm = sid[: -len(f"_s{seed}")] if seed is not None else sid
        q = r["question_id"]
        cell = raw.setdefault(arm, {}).setdefault(q, {})
        if seed in cell:
            raise AnalysisError(f"duplicate row for arm {arm!r}, question {q}")
        cell[seed] = float(r[field])
        image[q], atype[q] = r["image_id"], r["answer_type"]
    if not raw:
        raise AnalysisError("no rows")
    for arm, cells in raw.items():
        if set(cells) != set(image):
            raise AnalysisError(f"arm {arm!r} does not cover the same questions as the others")
        if len({frozenset(c) for c in cells.values()}) != 1:
            raise AnalysisError(f"arm {arm!r} has different seeds on different questions")
    return {a: {q: float(np.mean(list(c.values()))) for q, c in cells.items()} for a, cells in raw.items()}, image, atype


def _clusters(diff: Mapping[int, float], image: Mapping[int, int]):
    sums: Dict[int, float] = {}
    counts: Dict[int, int] = {}
    for q in sorted(diff):
        sums[image[q]] = sums.get(image[q], 0.0) + diff[q]
        counts[image[q]] = counts.get(image[q], 0) + 1
    keys = sorted(sums)
    return np.array([sums[k] for k in keys]), np.array([counts[k] for k in keys], dtype=np.float64)


def paired(a: Mapping[int, float], b: Mapping[int, float], image: Mapping[int, int], *, n_resamples: int, seed: int, alpha: float = 0.05,
           chunk: int = 500) -> Dict[str, Any]:
    """``a - b`` over the questions of ``image`` (a subset of the scored ones may be passed to restrict the analysis)."""
    qs = list(image)
    s, c = _clusters({q: a[q] - b[q] for q in qs}, image)
    n = len(s)
    if n < 2:
        raise AnalysisError("at least two images are needed")
    total = c.sum()
    estimate = float(s.sum() / total)
    rng = np.random.default_rng(seed)
    boot, extreme, done = [], 0, 0
    while done < n_resamples:
        m = min(chunk, n_resamples - done)
        idx = rng.integers(0, n, size=(m, n))
        boot.append(s[idx].sum(axis=1) / c[idx].sum(axis=1))
        flips = rng.integers(0, 2, size=(m, n)) * 2.0 - 1.0
        extreme += int((np.abs(flips @ s) / total >= abs(estimate) - 1e-12).sum())
        done += m
    lo, hi = np.quantile(np.concatenate(boot), [alpha / 2, 1 - alpha / 2])
    return {"difference": estimate, "ci_low": float(lo), "ci_high": float(hi), "p": (1 + extreme) / (1 + n_resamples),
            "n_questions": int(total), "n_images": int(n)}


def holm(p: Sequence[float]) -> List[float]:
    """Holm step-down adjusted p-values, in the input order."""
    order = sorted(range(len(p)), key=lambda i: p[i])
    out, running = [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        out[i] = running
    return out


def analyse(rows: Sequence[Mapping[str, Any]], plan: Mapping[str, Any], excluded_images: Sequence[int] = (), field: str = "vqa_acc") -> Dict[str, Any]:
    """The planned analysis on the questions whose image is not excluded."""
    scores, image, atype = per_arm(rows, field)
    keep = {q: i for q, i in image.items() if i not in set(excluded_images)}
    kw = dict(n_resamples=int(plan["n_resamples"]), seed=int(plan["seed"]), alpha=float(plan["alpha"]))
    comparisons = [plan["primary"], *plan["secondary"]]
    missing = sorted({x for c in comparisons for x in (c["a"], c["b"]) if x not in scores})
    if missing:
        raise AnalysisError(f"the run has no arm(s) {missing} named by the analysis plan")
    results = [{"a": c["a"], "b": c["b"], **paired(scores[c["a"]], scores[c["b"]], keep, **kw)} for c in comparisons]
    for r, adj in zip(results[1:], holm([r["p"] for r in results[1:]])):
        r["p_holm"] = adj
    by_type = {t: {a: float(np.mean([v[q] for q in keep if atype[q] == t])) for a, v in sorted(scores.items())}
               for t in sorted({atype[q] for q in keep})}
    return {"score_field": field, "n_questions": len(keep), "n_images": len(set(keep.values())), "excluded_images": sorted(excluded_images),
            "accuracy": {a: float(np.mean([v[q] for q in keep])) for a, v in sorted(scores.items())},
            "accuracy_by_answer_type_descriptive": by_type, "primary": results[0], "secondary_holm": results[1:]}
