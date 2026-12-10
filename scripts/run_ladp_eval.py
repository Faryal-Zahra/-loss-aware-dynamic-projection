"""LADP evaluation on VizWiz TUNING samples (Stage 2C): baseline, identity, HT, RandomSelect, SR and HRR as separate strategies.

Inference only.  Nothing is trained, downloaded or written to a checkpoint (Hugging Face is forced offline).  Held-out samples (index >= 3800) can
neither be selected nor read: there is no flag for it.

    python scripts/run_ladp_eval.py --config configs/eval_pilot50.yaml --dry-run            # validate everything, load no model, write nothing
    python scripts/run_ladp_eval.py --config configs/eval_pilot50.yaml                      # run (a NEW output directory)
    python scripts/run_ladp_eval.py --config configs/eval_pilot50.yaml --resume             # continue an interrupted run of the SAME configuration

A run can only be resumed by the same code, configuration, data and environment: the run fingerprint covers the sha256 of every source file, the whole base
configuration, the checkpoint hashes, the indices, the annotation file and the Python / package versions (the Git commit is recorded but is NOT part of it,
so committing does not block a resume).

Exit codes: 0 finished, 1 invalid configuration / arguments, 2 interrupted (resumable), 3 stopped on a recorded error (resumable), 4 run directory problem
(resume mismatch, corrupt results file, locked directory), 5 the model could not be loaded or the run crashed (recorded in metadata.json, resumable).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import signal
import sys
import traceback
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from src import eval_metadata as md  # noqa: E402
from src import ladp_eval as ev  # noqa: E402
from src.config_paths import default_checkpoint_paths, project_root_for, resolve_config_paths  # noqa: E402
from src.eval_store import (ResultStore, ResumeMismatch, RunLocked, StoreCorrupt, StoreError, fingerprint_of, utc_now)  # noqa: E402
from src.vqa_eval import GENERATION, PROMPT  # noqa: E402

DEFAULT_BASE_CONFIG = "configs/paper_10k_mlp3_paper.yaml"
APPROVED_RUN_NAME, APPROVED_RECONSTRUCTOR = "recon_paper_10k_mlp3_paper", "mlp3_paper"
EXIT_OK, EXIT_CONFIG, EXIT_INTERRUPTED, EXIT_ERROR_STOP, EXIT_STORE, EXIT_RUNTIME = 0, 1, 2, 3, 4, 5
FINGERPRINT_SCHEME = 2          # 1 = the first Stage 2C scheme (Git commit, partial base config); 2 = source-file hashes + the whole base configuration


@dataclass
class Env:
    """Everything that touches a model, a GPU, the disk layout or git, so the whole CLI can be exercised with a tiny mock model."""
    make_runner_and_scorer: Callable[[Path, dict, str], Any]
    load_image: Callable[[Path], Any]
    checkpoint_info: Callable[[Path, Path], dict]
    probe: Optional[ev.Probe]
    environment_info: Callable[[], dict]
    hardware_info: Callable[[], Optional[dict]]
    git_info: Callable[[Path], dict]
    set_offline: bool = True
    shim_geometry: tuple = (336, 14)                          # (image_size, patch_size) used to validate the strategies before the model is loaded
    source_hashes: Callable[[Path], dict] = md.source_hashes  # {relative path: sha256} of the files that can change a result


def default_env() -> Env:
    def make(base_cfg_path: Path, base_cfg: dict, device: str):
        from src.llava_runner import LlavaRunner
        from src.score_integration import RunnerScorer
        model = base_cfg.get("model") or {}
        runner = LlavaRunner.from_pretrained(model.get("name", "llava-hf/llava-1.5-7b-hf"), device=device, precision=model.get("precision", "fp16"))
        scorer = RunnerScorer.from_default_config(runner, config_path=str(base_cfg_path), clip_device="cpu")
        return runner, scorer

    def load_image(path: Path):
        from PIL import Image
        return Image.open(path).convert("RGB")                 # exactly as run_baseline.py / run_diagnostic.py (no EXIF transpose)

    return Env(make, load_image, md.checkpoint_info, None, md.environment_info, md.hardware_info, md.git_info)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="evaluation YAML (an 'evaluation' section)")
    p.add_argument("--output-dir", default=None, help="run directory (default: results/ladp_eval/<evaluation.name>)")
    p.add_argument("--resume", action="store_true", help="continue the run in --output-dir (same configuration required)")
    p.add_argument("--retry-errors", action="store_true", help="on resume, run again the samples that have error / oom rows (always the case with on_error=stop)")
    p.add_argument("--dry-run", action="store_true", help="validate everything and print the plan; load no model, write nothing")
    p.add_argument("--detail", choices=ev.DETAIL_LEVELS, default=None, help="override evaluation.detail (default lean)")
    p.add_argument("--device", default="cuda", help="device of LLaVA and g_phi (default cuda)")
    p.add_argument("--maturity", choices=ev.MATURITY_LEVELS, default="exploratory",
                   help="how much the numbers of this run may be trusted; written into summary.json (default exploratory; 'confirmatory' needs a "
                        "pre-registered hypothesis and is not available here)")
    p.add_argument("--compare-baseline", default=None, metavar="PREDICTIONS_JSONL",
                   help="earlier baseline predictions (e.g. results/baseline/predictions.jsonl): compare the baseline rows with them; only tuning "
                        "lines are decoded; the file must be in ascending idx order")
    return p


def _abs(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else ROOT / q


def _portable(p: str) -> str:
    """A path as it may be written to a committed file: relative to the project root when it is inside it, otherwise just the file name."""
    try:
        return _abs(p).resolve().relative_to(ROOT.resolve()).as_posix()
    except (ValueError, OSError):
        return Path(p).name


def _shim_runner(grid_image_size: int = 336, patch: int = 14) -> Any:
    """Just enough of a runner (the vision geometry) to build the strategies for validation without loading LLaVA."""
    vc = types.SimpleNamespace(image_size=grid_image_size, patch_size=patch)
    return types.SimpleNamespace(model=types.SimpleNamespace(config=types.SimpleNamespace(vision_config=vc)))


def _legacy_directory_message(out_dir: Path) -> Optional[str]:
    """A clear refusal for a run directory written under another fingerprint scheme (instead of a long list of 'changed' keys)."""
    meta = out_dir / "metadata.json"
    if not meta.exists():
        return None
    try:
        old = json.loads(meta.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    scheme = (old.get("fingerprint_inputs") or {}).get("fingerprint_scheme", 1)
    if scheme != FINGERPRINT_SCHEME:
        return (f"{out_dir} was written with fingerprint scheme {scheme}; this code uses scheme {FINGERPRINT_SCHEME} (it also covers every source file and the whole "
                "base configuration, and no longer the Git commit). It cannot be resumed: start a new output directory.")
    return None


def _record(store: ResultStore, status: str, error: dict) -> None:
    """Best effort: a failure to write the status must never hide the original problem."""
    try:
        store.set_status(status, error=error)
    except Exception:
        pass


def main(argv: Optional[List[str]] = None, env: Optional[Env] = None) -> int:
    args = build_parser().parse_args(argv)
    env = env or default_env()
    if env.set_offline:
        os.environ["HF_HUB_OFFLINE"] = "1"                      # nothing may be downloaded
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    def console(msg: str) -> None:
        try:
            print(msg, flush=True)
        except UnicodeEncodeError:                              # a Windows console must never crash a long run (messages may hold non-ASCII text)
            print(msg.encode("ascii", "replace").decode("ascii"), flush=True)
    log = console
    try:
        eval_cfg_raw = yaml.safe_load(_abs(args.config).read_text(encoding="utf-8"))
        cfg = ev.parse_eval_config(eval_cfg_raw)
        if args.detail:
            cfg = ev.EvalConfig(cfg.name, cfg.base_config, cfg.samples, cfg.entries, args.detail, cfg.warmup, cfg.on_error)
        base_path = _abs(cfg.base_config or DEFAULT_BASE_CONFIG)
        base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
        root = project_root_for(base_path)
        data_cfg = base.get("data") or {}
        if int(data_cfg.get("vizwiz_heldout_start", ev.HELDOUT_START)) != ev.HELDOUT_START:
            raise ev.EvalConfigError(f"{base_path}: data.vizwiz_heldout_start must be {ev.HELDOUT_START}")
        if (base.get("training") or {}).get("run_name") != APPROVED_RUN_NAME or (base.get("loss") or {}).get("reconstructor") != APPROVED_RECONSTRUCTOR:
            raise ev.EvalConfigError(f"{base_path} is not the approved 10k mlp3_paper config: only checkpoints/{APPROVED_RUN_NAME} may be used")
        rc = resolve_config_paths(base, root)
        ann_path, img_dir = Path(rc["data"]["vizwiz_questions"]), Path(rc["data"]["vizwiz_images"])
        best, norm_stats = (Path(p) for p in default_checkpoint_paths(base, root))
        ann = ev.load_annotations(ann_path, ev.HELDOUT_START)
        indices = ev.select_indices(cfg.samples, ann.n_total, ev.HELDOUT_START)
        slots = ev.build_slots(cfg.entries, _shim_runner(*env.shim_geometry))
        # the reference predictions are read (tuning lines only) BEFORE anything expensive, so a malformed file fails the run at once
        reference_info = ev.read_reference_predictions(_abs(args.compare_baseline), indices, ev.HELDOUT_START) if args.compare_baseline else None
    except (ev.EvalConfigError, ValueError, TypeError, KeyError, OSError, yaml.YAMLError) as e:
        print(f"configuration error: {type(e).__name__}: {e}", file=sys.stderr)
        return EXIT_CONFIG

    out_dir = _abs(args.output_dir) if args.output_dir else ROOT / "results" / "ladp_eval" / cfg.name
    ckpt = env.checkpoint_info(best, norm_stats)
    environment = env.environment_info()
    git = env.git_info(ROOT)                                   # informational: recorded, NOT part of the fingerprint
    code_files = env.source_hashes(ROOT)
    base_sha = fingerprint_of(json.loads(json.dumps(base, default=str)))
    fp_inputs = {
        "fingerprint_scheme": FINGERPRINT_SCHEME, "schema_version": 1, "eval": cfg.as_dict(),
        "slots": [{"id": s.strategy_id, "kind": s.kind, "seed": s.seed, "spec": s.spec} for s in slots],
        "indices_sha256": md.indices_hash(indices), "annotations_sha256": ann.sha256, "heldout_start": ev.HELDOUT_START,
        "checkpoint": {"best_sha256": ckpt["best_sha256"], "norm_stats_sha256": ckpt["norm_stats_sha256"],
                       "model_sha256": (ckpt.get("norm_stats_meta") or {}).get("model_sha256")},
        "llava": {"name": (base.get("model") or {}).get("name"), "precision": (base.get("model") or {}).get("precision")},
        "clip": base.get("clip"), "base_config_sha256": base_sha, "prompt": PROMPT, "generation": GENERATION,
        "python": {"version": environment["python_version"], "implementation": environment["python_implementation"]},
        "packages": {k: environment["packages"].get(k) for k in md.FINGERPRINT_PACKAGES},
        **{f"code/{path}": digest for path, digest in code_files.items()}}        # one key per source file: a refused resume names the file that changed
    fingerprint = fingerprint_of(fp_inputs)
    code_digest = md.code_sha256(code_files)

    if args.dry_run:
        log(f"DRY RUN (no model loaded, nothing written)\n  evaluation: {cfg.name}   detail={cfg.detail} warmup={cfg.warmup} on_error={cfg.on_error} maturity={args.maturity}")
        log(f"  output dir: {out_dir}\n  samples: {len(indices)} tuning samples, indices {indices[0]}..{indices[-1]} (held-out boundary {ev.HELDOUT_START}; "
            f"{ann.n_total} records in the file, held-out records dropped on load)")
        log(f"  strategies ({len(slots)}): " + ", ".join(f"{s.strategy_id}[{s.kind}]" for s in slots))
        log(f"  checkpoint: best.pt sha256 {ckpt['best_sha256'][:16]}..., norm_stats sha256 {ckpt['norm_stats_sha256'][:16]}...")
        log(f"  python {environment['python_version']} {environment['python_implementation']} | torch {environment['packages'].get('torch')} | "
            f"transformers {environment['packages'].get('transformers')} | git {str(git.get('commit'))[:10]} (informational)")
        log(f"  code: {len(code_files)} source files, code_sha256 {code_digest[:16]}...")
        if reference_info is not None:
            log(f"  reference predictions: {len(reference_info.predictions)} of {len(reference_info.requested)} requested indices found")
        log(f"  run fingerprint (scheme {FINGERPRINT_SCHEME}): {fingerprint[:16]}...")
        return EXIT_OK

    if args.resume:
        legacy = _legacy_directory_message(out_dir)
        if legacy:
            print(f"run directory problem: {legacy}", file=sys.stderr)
            return EXIT_STORE

    hardware = env.hardware_info()
    dataset = md.dataset_info(ann_path, img_dir, ann.n_total, ev.HELDOUT_START, dict(cfg.samples), indices)
    # configuration files are hashed with the rule of the source files (CRLF turned into LF): the hash must not depend on the platform's line endings
    config_block = {"evaluation_file": _abs(args.config), "evaluation_file_sha256": md.config_file_sha256(_abs(args.config)),
                    "base_config_file": base_path, "base_config_sha256": md.config_file_sha256(base_path), "evaluation": cfg.as_dict(), "base_config": base,
                    "config_hash_rule": md.HASH_RULES["source_and_config_files"]}
    metadata = {
        "run_name": cfg.name, "argv": list(argv if argv is not None else sys.argv[1:]), "fingerprint_scheme": FINGERPRINT_SCHEME, "fingerprint_inputs": fp_inputs,
        "environment": environment, "hardware": hardware, "git": git, "checkpoint": ckpt, "dataset": dataset,
        "code": {"sha256": code_digest, "files": code_files},
        "config": {**config_block, "evaluation_file": str(config_block["evaluation_file"]), "base_config_file": str(config_block["base_config_file"])},
        "maturity": args.maturity,
        "strategies": [{"id": s.strategy_id, "kind": s.kind, "seed": s.seed, "spec": s.spec} for s in slots], "strategy_order": [s.strategy_id for s in slots],
        "prompt": PROMPT, "generation": GENERATION, "note": "RandomSelect is reproducible only within the same Python version and implementation (see environment)"}
    evaluation_portable = {**cfg.as_dict(), "base_config": _portable(cfg.base_config or DEFAULT_BASE_CONFIG)}
    provenance = md.runtime_provenance(
        fingerprint=fingerprint, fingerprint_scheme=FINGERPRINT_SCHEME, code_files=code_files, checkpoint=ckpt, environment=environment, hardware=hardware, git=git,
        configuration={"evaluation": evaluation_portable, "evaluation_file_sha256": config_block["evaluation_file_sha256"],
                       "base_config_file_sha256": config_block["base_config_sha256"], "base_config_content_sha256": base_sha,
                       "models": {"llava": {"name": (base.get("model") or {}).get("name"), "precision": (base.get("model") or {}).get("precision")},
                                  "clip": base.get("clip")},
                       "strategies": [{"id": s.strategy_id, "kind": s.kind, "seed": s.seed, "spec": s.spec} for s in slots], "prompt": PROMPT, "generation": GENERATION},
        dataset={k: v for k, v in dataset.items() if k not in ("annotations_path", "images_dir")})

    stop = {"flag": False}

    def _sigint(signum, frame):                               # first Ctrl-C: finish the current sample; second: abort immediately
        if stop["flag"]:
            raise KeyboardInterrupt
        stop["flag"] = True
        print("\nstop requested: finishing the current sample (Ctrl-C again to abort now; the sample is then re-run on resume)", file=sys.stderr)

    with ResultStore(out_dir) as store:
        try:
            # on_error=stop: a sample with a recorded failure is NEVER complete, so every resume tries it again (a failure is never skipped over);
            # on_error=continue: failures are final results unless --retry-errors is given
            report = store.open(metadata, fingerprint, [s.strategy_id for s in slots], resume=args.resume,
                                retry_errors=args.retry_errors or cfg.on_error == "stop")
        except (ResumeMismatch, StoreCorrupt, RunLocked, StoreError) as e:
            print(f"run directory problem: {type(e).__name__}: {e}", file=sys.stderr)
            return EXIT_STORE
        logfile = open(out_dir / "run.log", "a", encoding="utf-8")
        previous = None

        def log(msg: str) -> None:                           # console + run.log (appended across resumes)
            console(msg)
            logfile.write(f"{utc_now()} {msg}\n")
            logfile.flush()
        try:
            log(f"run directory {out_dir}: {report}")
            if reference_info is not None:
                log(f"reference predictions: {len(reference_info.predictions)} of {len(reference_info.requested)} requested indices found")
                if reference_info.missing:
                    log(f"!! {len(reference_info.missing)} requested indices are missing from the reference file (first: {list(reference_info.missing[:10])}); "
                        "baseline_reproduction compares only the indices found")
            runner, scorer = env.make_runner_and_scorer(base_path, base, args.device)
            resident = None
            try:
                import torch
                resident = round(torch.cuda.memory_allocated() / 2 ** 20, 1) if torch.cuda.is_available() else None
            except Exception:
                pass
            store.set_status("running", models=md.model_info(runner, base), resident_alloc_mib_after_load=resident)
            log(f"models loaded; resident GPU memory {resident} MiB")
            real_slots = ev.build_slots(cfg.entries, runner)
            if [(s.strategy_id, s.spec) for s in real_slots] != [(s.strategy_id, s.spec) for s in slots]:
                store.set_status("aborted", reason="strategy specs differ between validation and the real runner")
                print("the strategies built for the real model differ from the validated ones (vision geometry?)", file=sys.stderr)
                return EXIT_CONFIG
            try:                                              # only now: a Ctrl-C while the models load must interrupt at once, not just set a flag
                previous = signal.signal(signal.SIGINT, _sigint)
            except (ValueError, OSError, AttributeError):
                previous = None
            outcome = ev.run_evaluation(slots=real_slots, runner=runner, scorer=scorer, records=ann.records, indices=indices, image_dir=img_dir,
                                        load_image=env.load_image, store=store, detail=cfg.detail, warmup=cfg.warmup, on_error=cfg.on_error,
                                        probe=env.probe, stop_requested=lambda: stop["flag"], log=log)
            summary = ev.write_derived(store, real_slots, ann.records, indices, heldout_start=ev.HELDOUT_START, warmup=cfg.warmup,
                                       reference=reference_info.predictions if reference_info is not None else None,
                                       reference_requested=len(reference_info.requested) if reference_info is not None else None,
                                       maturity=args.maturity, provenance=provenance)
            store.set_status(outcome.status, n_complete=outcome.n_complete, n_selected=outcome.n_selected, error=outcome.error)
            if outcome.status == "complete" and outcome.n_complete == len(indices):
                store.mark_done()
            log(f"finished: {outcome.status}; {outcome.n_complete}/{outcome.n_selected} samples complete; summary: {out_dir / 'summary.json'}")
            del runner, scorer
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            return {"complete": EXIT_OK, "interrupted": EXIT_INTERRUPTED, "stopped_on_error": EXIT_ERROR_STOP}[outcome.status]
        except KeyboardInterrupt:                             # a hard abort (second Ctrl-C, or Ctrl-C while loading): record it, then let it propagate
            _record(store, "interrupted", {"idx": None, "strategy_id": None, "phase": "load_or_run", "status": "interrupted", "error_type": "KeyboardInterrupt",
                                           "error_message": "aborted by the user; the run is resumable"})
            log("interrupted by the user (hard abort); the run directory is resumable")
            raise
        except Exception as e:                                # the model could not be loaded, or the run crashed outside the per-strategy handling
            _record(store, "failed", {"idx": None, "strategy_id": None, "phase": "load_or_run", "status": "failed", "error_type": type(e).__name__,
                                      "error_message": str(e)[:500]})
            log(f"!! FAILED: {type(e).__name__}: {str(e)[:300]} (recorded in metadata.json; the run directory is resumable)")
            traceback.print_exc()
            return EXIT_RUNTIME
        finally:
            if previous is not None:
                signal.signal(signal.SIGINT, previous)
            logfile.close()


if __name__ == "__main__":
    sys.exit(main())
