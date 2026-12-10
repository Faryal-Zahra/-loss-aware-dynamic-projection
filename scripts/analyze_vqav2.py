"""Planned analysis of a COMPLETE VQAv2 run (CPU only).  Writes ``analysis.json`` into the run directory.

    python scripts/analyze_vqav2.py --run results/vqav2/<name>

Refuses an incomplete run (no DONE) and a changed analysis plan or exclusion list.  For the final split the primary analysis leaves out the
documented exclusions; the all-images analysis is reported beside it as a sensitivity check.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from src import eval_metadata as md  # noqa: E402
from src.eval_store import atomic_write_json  # noqa: E402
from vqav2 import stats  # noqa: E402


def main(argv=None, plan_path: Path = ROOT / "configs" / "vqav2" / "analysis_plan.yaml") -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run", required=True)
    run = Path(p.parse_args(argv).run)
    if not (run / "DONE").exists():
        print("the run is not complete (no DONE file): nothing is analysed", file=sys.stderr)
        return 1
    meta = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
    if meta.get("dataset") != "vqav2":
        print("not a VQAv2 run", file=sys.stderr)
        return 1
    if md.config_file_sha256(plan_path) != meta["fingerprint_inputs"]["analysis_plan_sha256"]:
        print("the analysis plan differs from the one recorded when the run started", file=sys.stderr)
        return 1
    plan = yaml.safe_load(plan_path.read_text(encoding="utf-8"))
    with open(run / "results.jsonl", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    excluded = meta["primary_excluded_images"]
    out = {"split": meta["split"], "plan": plan, "primary_analysis": stats.analyse(rows, plan, excluded),
           "sensitivity_strict_official_score": stats.analyse(rows, plan, excluded, field="vqa_acc_official_strict")}
    if excluded:
        out["sensitivity_all_images"] = stats.analyse(rows, plan)
    atomic_write_json(run / "analysis.json", out)
    r = out["primary_analysis"]["primary"]
    print(f"primary {r['a']} - {r['b']}: {100 * r['difference']:+.2f} points, 95% CI [{100 * r['ci_low']:+.2f}, {100 * r['ci_high']:+.2f}], "
          f"p = {r['p']:.4f} ({r['n_questions']} questions, {r['n_images']} images)\nwritten: {run / 'analysis.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
