"""VQAv2 evaluation (development or frozen final split) with the existing LADP strategies.  Inference only; Hugging Face is forced offline.

    python scripts/run_vqav2_eval.py --config configs/vqav2/smoke20.yaml --dry-run                 # validate, load no model, write nothing
    python scripts/run_vqav2_eval.py --config configs/vqav2/smoke20.yaml --output-dir <new dir>
    python scripts/run_vqav2_eval.py --config ... --output-dir <dir> --resume                       # same fingerprint only
    python scripts/run_vqav2_eval.py --config configs/vqav2/final.yaml --output-dir <dir> --freeze <freeze.json>

The loop, strategies and result store are the VizWiz harness's, unchanged.  This script supplies VQAv2 records, the prompt, the scorer, its own
fingerprint, the final-set guard and, for development, the data isolation of vqav2/isolation.py (installed before any dataset file is opened).
The final records are opened only after the approval has been accepted; a final dry run opens none.  For the final split no accuracy is printed, and derived files are written only when the run is complete.

Exit codes as in run_ladp_eval.py: 0 finished, 1 configuration, 2 interrupted, 3 stopped on error, 4 run directory / locked final set, 5 crash.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import traceback
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import types  # noqa: E402

import yaml  # noqa: E402

from src import eval_metadata as md  # noqa: E402
from src import ladp_eval as ev  # noqa: E402
from src.config_paths import default_checkpoint_paths, project_root_for  # noqa: E402
from src.eval_store import ResultStore, ResumeMismatch, RunLocked, StoreCorrupt, StoreError, fingerprint_of, utc_now  # noqa: E402
from src.vqa_eval import GENERATION  # noqa: E402
from vqav2 import data, guard, isolation, posthoc, scorer as vs  # noqa: E402
from vqav2.prompting import PROMPTS  # noqa: E402

APPROVED_RUN_NAME, APPROVED_RECONSTRUCTOR = "recon_paper_10k_mlp3_paper", "mlp3_paper"
EXIT_OK, EXIT_CONFIG, EXIT_INTERRUPTED, EXIT_ERROR_STOP, EXIT_STORE, EXIT_RUNTIME = 0, 1, 2, 3, 4, 5
PLAN = "configs/vqav2/analysis_plan.yaml"
SCORER_ID = "vqav2-official-normalisation-always-v1"


@dataclass
class Env:
    """Everything that touches a model, a GPU or the data location (replaced by a tiny mock in the tests)."""
    make_runner_and_scorer: Callable[[Path, dict, str, str], Any]
    load_image: Callable[[Path], Any]
    checkpoint_info: Callable[[Path, Path], dict]
    source: Callable[[str], data.SplitSource]      # the files of the requested split, nothing else
    probe: Optional[ev.Probe] = None
    environment_info: Callable[[], dict] = md.environment_info
    hardware_info: Callable[[], Optional[dict]] = md.hardware_info
    git_info: Callable[[Path], dict] = md.git_info
    set_offline: bool = True
    shim_geometry: tuple = (336, 14)
    plan: Path = ROOT / PLAN                    # analysis plan whose hash is part of the fingerprint


def default_env() -> Env:
    def make(base_cfg_path: Path, base_cfg: dict, device: str, prompt_name: str):
        from src.score_integration import RunnerScorer
        from vqav2.prompting import PromptRunner
        model = base_cfg.get("model") or {}
        runner = PromptRunner.from_pretrained(model.get("name", "llava-hf/llava-1.5-7b-hf"), device=device, precision=model.get("precision", "fp16"))
        runner.prompt_name = prompt_name
        return runner, RunnerScorer.from_default_config(runner, config_path=str(base_cfg_path), clip_device="cpu")

    def load_image(path: Path):
        from PIL import Image
        return Image.open(path).convert("RGB")

    return Env(make, load_image, md.checkpoint_info, lambda split: data.SplitSource.default(ROOT, split))


class Vqav2Store(ResultStore):
    """Rescores every row with the VQAv2 scorer BEFORE it is written (the harness's rows carry the VizWiz score) and adds the ids the analysis needs."""

    def __init__(self, directory, records) -> None:
        super().__init__(directory)
        self._records = records

    def append_sample(self, idx, rows):
        ex = self._records[idx]
        for r in rows:
            r["question_id"], r["image_id"] = ex["question_id"], ex["image_id"]
            pred = r["pred"]
            r["pred_norm"] = None if pred is None else vs.normalise(pred)
            r["vqa_acc"] = None if pred is None else vs.accuracy(pred, ex["answers"])
            r["vqa_acc_official_strict"] = None if pred is None else vs.official_accuracy(pred, ex["answers"])
            r["any_match"] = None if pred is None else vs.any_match(pred, ex["answers"])
        return super().append_sample(idx, rows)


def source_hashes(root: Path) -> dict:
    """``src/**`` (as the VizWiz fingerprint) plus the VQAv2 package and script."""
    extra = [*sorted((root / "vqav2").glob("*.py")), root / "scripts" / "run_vqav2_eval.py"]
    return {**md.source_hashes(root), **{p.relative_to(root).as_posix(): md.config_file_sha256(p) for p in extra}}


def parse_config(path: Path):
    """``({split, select, prompt}, EvalConfig-without-samples, raw evaluation mapping)``."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or set(raw) != {"vqav2", "evaluation"}:
        raise ev.EvalConfigError("a VQAv2 config has exactly the sections 'vqav2' and 'evaluation'")
    v = raw["vqav2"]
    if not isinstance(v, dict) or not {"split", "select", "prompt"} <= set(v) <= {"split", "select", "prompt", "score_map"}             or v["split"] not in data.SPLITS or v["prompt"] not in PROMPTS:
        raise ev.EvalConfigError(f"vqav2 needs split {data.SPLITS}, select and prompt {sorted(PROMPTS)} (and optionally score_map for SR / HRR)")
    e = dict(raw["evaluation"])
    if "samples" in e:
        raise ev.EvalConfigError("samples are chosen by vqav2.split / vqav2.select, not by evaluation.samples")
    return v, ev.parse_eval_config({"evaluation": {**e, "samples": {"first": 1}}})


def _slots(cfg, runner, v):
    """The harness's slots; with ``vqav2.score_map`` the SR / HRR slots take that priority-score variant (vqav2/posthoc.py)."""
    slots = ev.build_slots(cfg.entries, runner)
    return posthoc.apply_score_map(slots, v["score_map"]) if v.get("score_map") else slots


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", required=True)
    p.add_argument("--output-dir", default=None, help="run directory (default: results/vqav2/<evaluation.name>)")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--retry-errors", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="validate and print the plan and fingerprint; load no model, write nothing")
    p.add_argument("--freeze", default=None, help="approval file for the final split")
    p.add_argument("--device", default="cuda")
    return p


def _abs(p) -> Path:
    q = Path(p)
    return q if q.is_absolute() else ROOT / q


def main(argv: Optional[List[str]] = None, env: Optional[Env] = None) -> int:
    args = build_parser().parse_args(argv)
    env = env or default_env()
    if env.set_offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    try:
        v, cfg = parse_config(_abs(args.config))                   # the evaluation YAML only: no dataset file
        split = v["split"]
        src = env.source(split)
        if src.split != split:
            raise ev.EvalConfigError(f"the data source is for {src.split!r}, the configuration for {split!r}")
    except (ValueError, TypeError, KeyError, OSError, yaml.YAMLError) as e:
        print(f"configuration error: {type(e).__name__}: {e}", file=sys.stderr)
        return EXIT_CONFIG
    policy = isolation.Policy(src.protected, src.readable()) if split == "dev" else None
    try:
        with isolation.active(policy) if policy else nullcontext():
            return _run(args, argv, env, v, cfg, src, policy)
    except isolation.IsolationError as e:
        print(f"data isolation: {e}", file=sys.stderr)
        return EXIT_STORE


def _load(env: Env, src: data.SplitSource, select, policy):
    """``(records, indices)``; under development isolation only the selected images become readable."""
    records = data.load_split(src)
    indices = data.select(records, select, src.split)
    if policy is not None:
        policy.allow(src.images_dir / records[i]["image"] for i in indices)
    absent = [records[i]["image"] for i in indices if not (src.images_dir / records[i]["image"]).is_file()]
    if absent:
        raise ev.EvalConfigError(f"{len(absent)} image file(s) are missing")
    return records, indices


def _run(args, argv, env: Env, v, cfg, src: data.SplitSource, policy) -> int:
    split = v["split"]
    try:
        base_path = _abs(cfg.base_config)
        base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
        if (base.get("training") or {}).get("run_name") != APPROVED_RUN_NAME or (base.get("loss") or {}).get("reconstructor") != APPROVED_RECONSTRUCTOR:
            raise ev.EvalConfigError(f"{base_path}: only checkpoints/{APPROVED_RUN_NAME} may be used")
        shim = types.SimpleNamespace(model=types.SimpleNamespace(config=types.SimpleNamespace(
            vision_config=types.SimpleNamespace(image_size=env.shim_geometry[0], patch_size=env.shim_geometry[1]))))
        slots = _slots(cfg, shim, v)
        records, exclusions_sha = None, None
        if split == "dev":
            records, indices = _load(env, src, v["select"], policy)
            indices_sha, n_questions = md.indices_hash(indices), len(indices)
            n_images = len({records[i]["image_id"] for i in indices})
        else:                                                    # nothing of the final records is opened before the guard
            key = v["select"] if isinstance(v["select"], str) else None
            if key not in src.indices_sha256:
                raise ev.EvalConfigError("a final selection is 'all' or 'one_per_image'")
            indices_sha, n_images = src.indices_sha256[key], src.n_images
            n_questions = src.n_questions if key == "all" else src.n_images
            exclusions_sha = md.config_file_sha256(src.exclusions)
        plan_sha = md.config_file_sha256(env.plan)
        best, norm_stats = (Path(p) for p in default_checkpoint_paths(base, project_root_for(base_path)))
        ckpt = env.checkpoint_info(best, norm_stats)
    except (ValueError, TypeError, KeyError, OSError, yaml.YAMLError) as e:
        print(f"configuration error: {type(e).__name__}: {e}", file=sys.stderr)
        return EXIT_CONFIG

    environment, git, code_files = env.environment_info(), env.git_info(ROOT), source_hashes(ROOT)
    prompt = PROMPTS[v["prompt"]]
    strategies = [{"id": s.strategy_id, "kind": s.kind, "seed": s.seed, "spec": s.spec} for s in slots]
    settings = {k: val for k, val in cfg.as_dict().items() if k != "samples"}
    fp_inputs = {
        "dataset": "vqav2", "vqav2": v, "eval": settings, "slots": strategies, "indices_sha256": indices_sha,
        "data_sha256": dict(src.sha256), "analysis_plan_sha256": plan_sha,
        **({"exclusions_sha256": exclusions_sha} if split == "final" else {}),
        "scorer": SCORER_ID, "prompt": prompt, "generation": GENERATION,
        "checkpoint": {"best_sha256": ckpt["best_sha256"], "norm_stats_sha256": ckpt["norm_stats_sha256"]},
        "llava": {k: (base.get("model") or {}).get(k) for k in ("name", "precision")}, "clip": base.get("clip"),
        "base_config_sha256": fingerprint_of(json.loads(json.dumps(base, default=str))),
        "python": {"version": environment["python_version"], "implementation": environment["python_implementation"]},
        "packages": {k: environment["packages"].get(k) for k in md.FINGERPRINT_PACKAGES},
        **{f"code/{p}": h for p, h in code_files.items()}}
    fingerprint = fingerprint_of(fp_inputs)
    out_dir = _abs(args.output_dir) if args.output_dir else ROOT / "results" / "vqav2" / cfg.name

    if args.dry_run:
        print(f"DRY RUN (no model loaded, nothing written)\n  evaluation: {cfg.name}   split: {split}   select: {v['select']}")
        types_note = f"types: {data.type_counts(records, indices)}" if records is not None else "(final records not opened)"
        print(f"  questions: {n_questions}   images: {n_images}   {types_note}")
        print(f"  strategies ({len(slots)}): " + ", ".join(s.strategy_id for s in slots))
        print(f"  prompt: {prompt!r}\n  output dir: {out_dir}\n  run fingerprint: {fingerprint}")
        return EXIT_OK
    try:
        approval = guard.check(split, fingerprint, _abs(args.freeze) if args.freeze else None)
    except guard.FinalSetLocked as e:
        print(f"final-set guard: {e}", file=sys.stderr)
        return EXIT_STORE

    excluded = ()
    if split == "final":                                          # approved: only now are the final files opened
        try:
            records, indices = _load(env, src, v["select"], None)
            if md.indices_hash(indices) != indices_sha:
                raise data.DataError("the selection differs from the approved one")
            excluded = data.load_exclusions(src)
        except (ValueError, TypeError, KeyError, OSError) as e:
            print(f"configuration error: {type(e).__name__}: {e}", file=sys.stderr)
            return EXIT_CONFIG

    metadata = {"run_name": cfg.name, "dataset": "vqav2", "split": split, "argv": list(argv if argv is not None else sys.argv[1:]),
                "fingerprint_inputs": fp_inputs, "environment": environment, "hardware": env.hardware_info(), "git": git, "checkpoint": ckpt,
                "strategies": strategies, "n_selected": len(indices), "final_approval": approval,
                "primary_excluded_images": list(excluded), "development_isolation": policy is not None}
    stop = {"flag": False}

    def _sigint(signum, frame):
        if stop["flag"]:
            raise KeyboardInterrupt
        stop["flag"] = True
        print("\nstop requested: finishing the current question", file=sys.stderr)

    with Vqav2Store(out_dir, records) as store:
        try:
            store.open(metadata, fingerprint, [s.strategy_id for s in slots], resume=args.resume,
                       retry_errors=args.retry_errors or cfg.on_error == "stop")
        except (ResumeMismatch, StoreCorrupt, RunLocked, StoreError) as e:
            print(f"run directory problem: {type(e).__name__}: {e}", file=sys.stderr)
            return EXIT_STORE
        logfile = open(out_dir / "run.log", "a", encoding="utf-8")
        previous = None

        def log(msg: str) -> None:
            if split == "final" and msg.startswith("["):
                msg = msg.split(" | ")[0]                       # never show final-set accuracy while running
            print(msg.encode("ascii", "replace").decode("ascii"), flush=True)
            logfile.write(f"{utc_now()} {msg}\n")
            logfile.flush()

        try:
            runner, scorer = env.make_runner_and_scorer(base_path, base, args.device, v["prompt"])
            try:
                previous = signal.signal(signal.SIGINT, _sigint)
            except (ValueError, OSError):
                previous = None
            outcome = ev.run_evaluation(slots=_slots(cfg, runner, v), runner=runner, scorer=scorer, records=records, indices=indices,
                                        image_dir=src.images_dir, load_image=env.load_image, store=store, detail=cfg.detail,
                                        warmup=cfg.warmup, on_error=cfg.on_error, probe=env.probe, stop_requested=lambda: stop["flag"], log=log,
                                        heldout_start=len(records))      # VQAv2 has no index boundary; its protection is vqav2.guard
            complete = outcome.status == "complete" and outcome.n_complete == len(indices)
            if complete or split == "dev":
                summary = ev.write_derived(store, slots, records, indices, heldout_start=len(records), warmup=cfg.warmup, maturity="exploratory")
                summary.pop("maturity", None)                            # the note is VizWiz-specific
                for entry in summary["strategies"].values():
                    entry.pop("answerability", None)                     # VizWiz-only metric
                summary.update(split=f"vqav2-{split}", scorer=SCORER_ID,
                               note="all selected questions; planned comparisons and the final exclusions are applied by scripts/analyze_vqav2.py")
                summary.pop("heldout_start", None)
                store.write_json("summary.json", summary)
            store.set_status(outcome.status, n_complete=outcome.n_complete, error=outcome.error)
            if complete:
                store.mark_done()
            log(f"finished: {outcome.status}; {outcome.n_complete}/{len(indices)} questions complete")
            return {"complete": EXIT_OK, "interrupted": EXIT_INTERRUPTED, "stopped_on_error": EXIT_ERROR_STOP}[outcome.status]
        except isolation.IsolationError:
            store.set_status("failed", error={"error_type": "IsolationError", "error_message": "a protected file was requested"})
            raise
        except Exception as e:
            store.set_status("failed", error={"error_type": type(e).__name__, "error_message": str(e)[:500]})
            log(f"!! FAILED: {type(e).__name__}: {str(e)[:300]}")
            traceback.print_exc()
            return EXIT_RUNTIME
        finally:
            if previous is not None:
                signal.signal(signal.SIGINT, previous)
            logfile.close()


if __name__ == "__main__":
    sys.exit(main())
