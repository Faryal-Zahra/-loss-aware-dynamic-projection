"""POST-HOC, EXPLORATORY comparison of SR and HRR (S_clearclip) with the completed VQAv2 final run.

    python scripts/analyze_posthoc_sr_hrr.py [--final results/vqav2/vqav2_final] [--posthoc results/vqav2/posthoc_sr_hrr]

Pairs the rows of both runs by question and reports, for the primary set (nine viewed images left out) and all images: accuracy per arm, the
paired difference of SR and HRR to baseline, random (mean of 3 seeds), HT S_clearclip and each other, with image-level bootstrap intervals
(the analysis plan's resamples, seed and alpha), and runtime / memory.  p-values are unadjusted: nothing here is confirmatory.
"""
import argparse
import json
import statistics as st
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vqav2 import stats  # noqa: E402

NEW = ("sr_amplify", "hrr_densest")
REFS = ("baseline", "random", "S_clearclip")


def rows_of(run: Path):
    meta = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
    if meta.get("status") != "complete":
        sys.exit(f"{run}: the run is not complete")
    return [json.loads(x) for x in (run / "results.jsonl").read_text(encoding="utf-8").splitlines()], meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", default="results/vqav2/vqav2_final")
    ap.add_argument("--posthoc", default="results/vqav2/posthoc_sr_hrr")
    a = ap.parse_args()
    base, bmeta = rows_of(ROOT / a.final)
    new, nmeta = rows_of(ROOT / a.posthoc)
    plan = yaml.safe_load((ROOT / "configs" / "vqav2" / "analysis_plan.yaml").read_text(encoding="utf-8"))
    kw = dict(n_resamples=int(plan["n_resamples"]), seed=int(plan["seed"]), alpha=float(plan["alpha"]))
    excluded = set(json.loads((ROOT / "vqav2" / "final_exclusions.json").read_text(encoding="utf-8"))["image_ids"])
    keep_arms = {"baseline", "random_s0", "random_s1", "random_s2", "S_clearclip", "L", "R_clearclip", "centre"}
    rows = [r for r in base if r["strategy_id"] in keep_arms] + new
    out = {"note": "post-hoc, exploratory; unadjusted p", "runs": {"final": bmeta["fingerprint"], "posthoc": nmeta["fingerprint"]}, "sets": {}}
    for field in ("vqa_acc", "vqa_acc_official_strict"):
        scores, image, atype = stats.per_arm(rows, field)
        for label, ex in (("primary", excluded), ("all", set())):
            keep = {q: i for q, i in image.items() if i not in ex}
            res = {"n_questions": len(keep), "n_images": len(set(keep.values())), "accuracy": {}, "by_type": {}, "paired": []}
            for arm, v in sorted(scores.items()):
                res["accuracy"][arm] = 100 * st.fmean(v[q] for q in keep)
                res["by_type"][arm] = {t: 100 * st.fmean(v[q] for q in keep if atype[q] == t) for t in ("yes/no", "number", "other")}
            pairs = [(n, r) for n in NEW for r in REFS] + [("sr_amplify", "hrr_densest")]
            for x, y in pairs:
                d = stats.paired(scores[x], scores[y], keep, **kw)
                res["paired"].append({"a": x, "b": y, "diff": 100 * d["difference"], "lo": 100 * d["ci_low"], "hi": 100 * d["ci_high"], "p": d["p"]})
            out["sets"][f"{field}/{label}"] = res
    for name, rr in (("sr_amplify", [r for r in new if r["strategy_id"] == "sr_amplify"]), ("hrr_densest", [r for r in new if r["strategy_id"] == "hrr_densest"]),
                     ("baseline", [r for r in base if r["strategy_id"] == "baseline"]), ("S_clearclip HT", [r for r in base if r["strategy_id"] == "S_clearclip"])):
        g = sorted(r["gen_ms"] for r in rr if not r["warmup"])
        out.setdefault("runtime", {})[name] = {"gen_ms_median": g[len(g) // 2], "visual_tokens": sorted({r["n_visual_tokens"] for r in rr}),
                                                "peak_alloc_mib": max(r["peak_alloc_mib"] for r in rr), "peak_reserved_mib": max(r["peak_reserved_mib"] for r in rr)}
    out["runtime"]["score_ms_median"] = st.median(r["score_ms"] for r in new)
    dest = ROOT / a.posthoc / "posthoc_analysis.json"
    dest.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for key, res in out["sets"].items():
        print(f"== {key}: {res['n_questions']} questions / {res['n_images']} images")
        for arm in ("baseline", "random", "S_clearclip", "sr_amplify", "hrr_densest", "L", "R_clearclip", "centre"):
            print(f"  {arm:12s} {res['accuracy'][arm]:.2f}   " + "  ".join(f"{t} {v:.2f}" for t, v in res["by_type"][arm].items()))
        for p in res["paired"]:
            print(f"  {p['a']} - {p['b']}: {p['diff']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}] p={p['p']:.4f}")
    print(json.dumps(out["runtime"], indent=1))
    print("written:", dest)


if __name__ == "__main__":
    main()
