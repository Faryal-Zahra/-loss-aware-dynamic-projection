"""
Tests for scripts/run_ladp_eval.py (Stage 2C CLI), end to end on the tiny random LLaVA with a mock environment (no real model, no real data, no checkpoint,
no download).  Verified: dry run, a complete run and every output file, metadata (Python version and implementation, packages, git, checkpoint, dataset,
resolved configuration), resume / duplicate protection / mismatch refusal, interruption and recovery, recorded errors with a safe stop, the held-out
boundary at every entry point, the approved-checkpoint rule, offline mode and the absence of any held-out switch.  The remediation of PR #20 adds: the fingerprint
scheme 2 (source-file hashes and the whole base configuration instead of the Git commit), the provenance block, maturity label and answerability metrics in a new
run's summary, the recorded failure of a model load or of a crash, the late SIGINT handler and the strict reference-predictions file.
"""
import csv
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _eval_helpers import SENTINEL, default_evaluation, make_runner_scorer, write_project  # noqa: E402
from src import eval_metadata as md  # noqa: E402
from src import eval_store as es  # noqa: E402
from src import ladp_eval as ev  # noqa: E402

spec = importlib.util.spec_from_file_location("run_ladp_eval", ROOT / "scripts" / "run_ladp_eval.py")
cli = importlib.util.module_from_spec(spec)
sys.modules["run_ladp_eval"] = cli                      # a dataclass in the script needs its module registered
spec.loader.exec_module(cli)


def fake_checkpoint_info(best, norm_stats):
    return {"best_path": str(best), "norm_stats_path": str(norm_stats), "best_sha256": es.sha256_file(best), "best_bytes": Path(best).stat().st_size,
            "norm_stats_sha256": es.sha256_file(norm_stats), "norm_stats_meta": {"model_sha256": "m" * 64, "depth": "mlp3_paper", "param_count": 27282432},
            "norm_stats_L_p5": 0.03, "norm_stats_L_p95": 0.29}


def tiny_env(scorer_wrapper=None, **over):
    rs, runner = make_runner_scorer()
    scorer = scorer_wrapper(rs) if scorer_wrapper else rs
    made = {"n": 0}

    def make(base_path, base_cfg, device):
        made["n"] += 1
        return runner, scorer
    from PIL import Image
    kw = dict(make_runner_and_scorer=make, load_image=lambda p: Image.open(p).convert("RGB"), checkpoint_info=fake_checkpoint_info, probe=ev.Probe(use_cuda=False),
              environment_info=md.environment_info, hardware_info=lambda: None, git_info=lambda root: {"available": True, "commit": "c" * 40, "branch": "t",
                                                                                                        "tracked_modified": [], "untracked": []},
              set_offline=False, shim_geometry=(56, 14))
    kw.update(over)
    env = cli.Env(**kw)
    env.made = made
    return env


def run(args, env, tmp, out="out"):
    return cli.main([*args, "--output-dir", str(tmp / out)], env)


def read_rows(out):
    return [json.loads(x) for x in (out / "results.jsonl").read_text(encoding="utf-8").splitlines()]


@pytest.fixture()
def proj(tmp_path):
    path, root = write_project(tmp_path)
    return path, tmp_path


# ============================================================================ dry run
def test_dry_run_validates_everything_loads_no_model_and_writes_nothing(proj, capsys):
    path, tmp = proj
    env = tiny_env()
    assert run(["--config", str(path), "--dry-run"], env, tmp) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "DRY RUN" in out and "baseline[baseline]" in out and "hrr1[hrr]" in out and "indices 0..5" in out and "run fingerprint" in out
    assert env.made["n"] == 0 and not (tmp / "out").exists()                                  # no model factory call, no run directory
    assert SENTINEL not in out


# ============================================================================ a complete run
def test_a_complete_run_writes_every_output_file(proj):
    path, tmp = proj
    env = tiny_env()
    assert run(["--config", str(path)], env, tmp) == cli.EXIT_OK
    out = tmp / "out"
    assert {f.name for f in out.iterdir()} == {"metadata.json", "results.jsonl", "results.csv", "samples.csv", "summary.json", "DONE", "run.log"}     # no lock, no temp files
    log = (out / "run.log").read_text(encoding="utf-8")
    assert "samples selected" in log and "models loaded" in log and "finished: complete" in log
    rows = read_rows(out)
    assert len(rows) == 6 * 4 and {r["strategy_id"] for r in rows} == {"baseline", "identity", "sr", "hrr1"} and all(r["status"] == "ok" for r in rows)
    assert len(list(csv.DictReader(open(out / "results.csv", encoding="utf-8")))) == 24 and len(list(csv.DictReader(open(out / "samples.csv", encoding="utf-8")))) == 6
    m = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert m["status"] == "complete" and "completed_utc" in m and m["n_complete"] == 6 and m["n_selected"] == 6
    assert m["models"]["llava"]["name"] == "tiny" and m["models"]["clip"]["name"] == "tiny-clip" and "resident_alloc_mib_after_load" in m
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["split"] == "tuning" and summary["heldout_start"] == 3800 and set(summary["strategies"]) == {"baseline", "identity", "sr", "hrr1"}
    assert summary["strategies"]["baseline"]["n_ok"] == 6 and summary["strategies"]["identity"]["identity_matches_baseline_rate"] == 1.0
    assert env.made["n"] == 1


def test_metadata_records_everything_needed_to_reproduce_the_run(proj):
    path, tmp = proj
    run(["--config", str(path)], tiny_env(), tmp)
    m = json.loads((tmp / "out" / "metadata.json").read_text(encoding="utf-8"))
    e = m["environment"]
    assert e["python_version"] == sys.version.split()[0] and e["python_implementation"] == "CPython" and e["packages"]["torch"] == torch.__version__
    assert e["packages"]["transformers"] and e["platform"] and "HF_HUB_OFFLINE" in e["env"] and "python_executable" in e
    assert m["git"]["commit"] == "c" * 40 and m["checkpoint"]["best_sha256"] == es.sha256_file(tmp / "checkpoints/recon_paper_10k_mlp3_paper/best.pt")
    assert m["checkpoint"]["norm_stats_meta"]["model_sha256"] == "m" * 64
    d = m["dataset"]
    assert d["annotations_sha256"] == es.sha256_file(tmp / "data/vizwiz/val.json") and d["heldout_start"] == 3800 and d["n_selected"] == 6 and d["split"] == "tuning"
    assert d["selection"] == {"first": 6} and d["indices_sha256"] == md.indices_hash(range(6)) and d["n_records_in_file"] == 3810 and d["max_selected_index_below_heldout"]
    assert m["config"]["evaluation"]["strategies"][0] == {"id": "baseline", "name": "baseline"} and m["config"]["base_config"]["loss"]["reconstructor"] == "mlp3_paper"
    assert m["config"]["evaluation_file_sha256"] == md.config_file_sha256(path) and m["strategy_order"] == ["baseline", "identity", "sr", "hrr1"]
    assert m["prompt"].startswith("USER: <image>") and m["generation"] == {"max_new_tokens": 16, "do_sample": False}
    assert m["fingerprint"] == es.fingerprint_of(m["fingerprint_inputs"]) and m["fingerprint_inputs"]["python"] == {"version": sys.version.split()[0], "implementation": "CPython"}
    assert "RandomSelect is reproducible only within the same Python version" in m["note"] and m["argv"][0] == "--config"
    assert SENTINEL not in json.dumps(m)


def test_random_select_runs_record_the_seeds_and_the_python_version(tmp_path):
    ev_cfg = default_evaluation(first=4, strategies=[{"id": "baseline", "name": "baseline"},
                                                     {"id": "rnd", "name": "random_select", "top_k": 144, "seeds": [0, 1, 2]}])
    path, _ = write_project(tmp_path, ev_cfg)
    # 144 > the 16 patches of the tiny model: the run must RECORD that failure and stop, with the seeds and Python version in the metadata
    env = tiny_env()
    assert run(["--config", str(path)], env, tmp_path) == cli.EXIT_ERROR_STOP
    out = tmp_path / "out"
    m = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert [s["id"] for s in m["strategies"]] == ["baseline", "rnd_s0", "rnd_s1", "rnd_s2"] and [s["seed"] for s in m["strategies"]] == [None, 0, 1, 2]
    assert m["environment"]["python_version"] and m["environment"]["python_implementation"] and m["status"] == "stopped_on_error"
    assert m["error"]["strategy_id"] == "rnd_s0" and m["error"]["status"] == "error" and "exceeds the number of patches" in m["error"]["error_message"]


# ============================================================================ detail levels
def test_lean_is_the_default_and_full_is_explicit(proj):
    path, tmp = proj
    run(["--config", str(path)], tiny_env(), tmp, out="lean")
    run(["--config", str(path), "--detail", "full"], tiny_env(), tmp, out="full")
    lean = {r["strategy_id"]: r for r in read_rows(tmp / "lean")}
    full = {r["strategy_id"]: r for r in read_rows(tmp / "full")}
    assert "weights_len" in lean["sr"]["detail"]["fields"] and "weights" not in lean["sr"]["detail"]["fields"]
    assert len(full["sr"]["detail"]["fields"]["weights"]) == 16 and "weights_len" not in full["sr"]["detail"]["fields"]
    assert json.loads((tmp / "full" / "metadata.json").read_text())["config"]["evaluation"]["detail"] == "full"
    assert (tmp / "lean" / "results.jsonl").stat().st_size < (tmp / "full" / "results.jsonl").stat().st_size


# ============================================================================ resume and protection
def test_a_directory_with_a_run_is_not_reused_without_resume_and_a_finished_run_resumes_to_the_same_files(proj):
    path, tmp = proj
    assert run(["--config", str(path)], tiny_env(), tmp) == cli.EXIT_OK
    before = (tmp / "out" / "results.jsonl").read_bytes()
    assert run(["--config", str(path)], tiny_env(), tmp) == cli.EXIT_STORE                    # no --resume: refused
    assert (tmp / "out" / "results.jsonl").read_bytes() == before
    env = tiny_env()
    assert run(["--config", str(path), "--resume"], env, tmp) == cli.EXIT_OK                 # nothing left to do
    assert (tmp / "out" / "results.jsonl").read_bytes() == before and len(read_rows(tmp / "out")) == 24


def test_resume_with_a_changed_configuration_is_refused_and_touches_nothing(proj):
    path, tmp = proj
    run(["--config", str(path)], tiny_env(), tmp)
    before = {f.name: f.read_bytes() for f in (tmp / "out").iterdir()}
    assert run(["--config", str(path), "--resume", "--detail", "full"], tiny_env(), tmp) == cli.EXIT_STORE
    cfg = yaml.safe_load(path.read_text())
    cfg["evaluation"]["samples"] = {"first": 7}
    path.write_text(yaml.safe_dump(cfg))
    assert run(["--config", str(path), "--resume"], tiny_env(), tmp) == cli.EXIT_STORE
    assert {f.name: f.read_bytes() for f in (tmp / "out").iterdir()} == before


def test_resume_with_another_python_or_package_version_is_refused(proj, monkeypatch):
    path, tmp = proj
    assert cli.main(["--config", str(path), "--output-dir", str(tmp / "out")], tiny_env()) == cli.EXIT_OK
    for key, value in (("python_version", "3.99.0"), ("python_implementation", "PyPy")):
        def other_env(key=key, value=value):
            e = md.environment_info()
            e[key] = value
            return e
        assert run(["--config", str(path), "--resume"], tiny_env(environment_info=other_env), tmp) == cli.EXIT_STORE
    def other_torch():
        e = md.environment_info()
        e["packages"] = {**e["packages"], "torch": "0.0.0"}
        return e
    assert run(["--config", str(path), "--resume"], tiny_env(environment_info=other_torch), tmp) == cli.EXIT_STORE
    assert run(["--config", str(path), "--resume"], tiny_env(git_info=lambda r: {"available": True, "commit": "d" * 40}), tmp) == cli.EXIT_OK     # the commit is informational only
    assert run(["--config", str(path), "--resume"], tiny_env(checkpoint_info=lambda b, n: {**fake_checkpoint_info(b, n), "best_sha256": "0" * 64}), tmp) == cli.EXIT_STORE


def test_a_keyboard_interrupt_leaves_a_resumable_run_without_duplicates(proj):
    path, tmp = proj

    class Interrupting:
        def __init__(self, inner):
            self.inner, self.runner, self.n = inner, inner.runner, 0

        def score(self, image, question):
            self.n += 1
            if self.n == 4:
                raise KeyboardInterrupt
            return self.inner.score(image, question)
    with pytest.raises(KeyboardInterrupt):
        run(["--config", str(path)], tiny_env(scorer_wrapper=Interrupting), tmp)
    out = tmp / "out"
    assert not (out / ".lock").exists() and not (out / "DONE").exists() and json.loads((out / "metadata.json").read_text())["status"] == "interrupted"
    assert len(read_rows(out)) == 3 * 4                                                          # 3 whole samples, nothing half-written
    assert run(["--config", str(path), "--resume"], tiny_env(), tmp) == cli.EXIT_OK
    rows = read_rows(out)
    assert len(rows) == 24 and len({r["run_key"] for r in rows}) == 24 and (out / "DONE").exists()
    reference = tmp / "ref"
    assert run(["--config", str(path)], tiny_env(), tmp, out="ref") == cli.EXIT_OK
    strip = lambda rs: {r["run_key"]: {k: v for k, v in r.items() if k not in ("score_ms", "gen_ms", "end_to_end_ms", "warmup")} for r in rs}
    assert strip(rows) == strip(read_rows(reference))                                            # same results as the uninterrupted run


def test_a_second_process_cannot_use_a_locked_directory(proj):
    path, tmp = proj
    out = tmp / "out"
    out.mkdir()
    (out / ".lock").write_text('{"pid": 4242}')
    assert run(["--config", str(path)], tiny_env(), tmp) == cli.EXIT_STORE and (out / ".lock").read_text() == '{"pid": 4242}'


def test_a_recorded_error_stops_the_run_with_exit_code_3_and_stays_resumable(tmp_path):
    ev_cfg = default_evaluation(first=3, strategies=[{"id": "baseline", "name": "baseline"}, {"id": "ht144", "name": "hard_threshold", "top_k": 144}])
    path, _ = write_project(tmp_path, ev_cfg)
    assert run(["--config", str(path)], tiny_env(), tmp_path) == cli.EXIT_ERROR_STOP           # 144 tokens cannot be kept from 16 patches: recorded, then stop
    out = tmp_path / "out"
    rows = read_rows(out)
    assert [(r["idx"], r["strategy_id"], r["status"]) for r in rows] == [(0, "baseline", "ok"), (0, "ht144", "error")]
    assert rows[1]["error_type"] == "ValueError" and "exceeds the number of patches" in rows[1]["error_message"] and rows[1]["pred"] is None
    assert not (out / ".lock").exists() and not (out / "DONE").exists()
    m = json.loads((out / "metadata.json").read_text())
    assert m["status"] == "stopped_on_error" and m["error"]["idx"] == 0
    assert json.loads((out / "summary.json").read_text())["strategies"]["ht144"]["n_error"] == 1
    assert run(["--config", str(path), "--resume"], tiny_env(), tmp_path) == cli.EXIT_ERROR_STOP            # the same failure again, at the SAME sample: never skipped over
    again = read_rows(out)
    assert [(r["idx"], r["strategy_id"], r["status"]) for r in again] == [(0, "baseline", "ok"), (0, "ht144", "error")]
    assert len(list(out.glob("results.jsonl.bak-*"))) == 1 and json.loads((out / "metadata.json").read_text())["error"]["idx"] == 0      # the first attempt is kept as history


def test_the_on_error_continue_mode_finishes_and_exits_cleanly_with_the_failures_recorded(tmp_path):
    ev_cfg = default_evaluation(first=3, on_error="continue", strategies=[{"id": "baseline", "name": "baseline"}, {"id": "ht144", "name": "hard_threshold", "top_k": 144}])
    path, _ = write_project(tmp_path, ev_cfg)
    assert run(["--config", str(path)], tiny_env(), tmp_path) == cli.EXIT_OK
    rows = read_rows(tmp_path / "out")
    assert len(rows) == 6 and [r["status"] for r in rows if r["strategy_id"] == "ht144"] == ["error"] * 3
    assert run(["--config", str(path), "--resume"], tiny_env(), tmp_path) == cli.EXIT_OK and len(read_rows(tmp_path / "out")) == 6              # errors stay complete


def test_compare_baseline_reads_only_tuning_predictions(proj):
    path, tmp = proj
    ref = tmp / "predictions.jsonl"
    ref.write_bytes(b'{"idx": 0, "pred": "REFERENCE"}\n{"idx": 1, "pred": "x"}\n{"idx": 3800, "pred": GARBAGE ' + SENTINEL.encode() + b'\n')
    assert run(["--config", str(path), "--compare-baseline", str(ref)], tiny_env(), tmp) == cli.EXIT_OK
    s = json.loads((tmp / "out" / "summary.json").read_text())
    assert s["baseline_reproduction"]["compared"] == 2 and s["baseline_reproduction"]["differences"][0]["reference"] == "REFERENCE"


# ============================================================================ held-out protection and approved checkpoint
@pytest.mark.parametrize("samples", [{"first": 3801}, {"first": 4319}, {"indices": [3800]}, {"indices": [1, 3801]}, {"ranges": [[0, 3801]]}, {"ranges": [[3800, 3810]]},
                                     {"random": {"seed": 0, "n": 3801}}])
def test_a_selection_reaching_the_heldout_boundary_is_refused_before_anything_runs(tmp_path, samples, capsys):
    path, _ = write_project(tmp_path, default_evaluation(samples=samples))
    env = tiny_env()
    assert run(["--config", str(path)], env, tmp_path) == cli.EXIT_CONFIG
    err = capsys.readouterr().err
    assert "configuration error" in err and ("held-out" in err or "tuning records" in err or "exceeds" in err)
    assert env.made["n"] == 0 and not (tmp_path / "out").exists() and SENTINEL not in err


def test_there_is_no_way_to_switch_the_boundary_or_include_heldout_data(tmp_path, capsys):
    path, _ = write_project(tmp_path)
    with pytest.raises(SystemExit) as e:
        cli.main(["--config", str(path), "--heldout-start", "4000"], tiny_env())
    assert e.value.code == 2
    with pytest.raises(SystemExit):
        cli.main(["--config", str(path), "--include-heldout"], tiny_env())
    cfg = yaml.safe_load(path.read_text())
    for extra in ({"heldout_start": 4000}, {"include_heldout": True}):
        path.write_text(yaml.safe_dump({**cfg, **extra}))
        assert run(["--config", str(path)], tiny_env(), tmp_path) == cli.EXIT_CONFIG
    cfg["evaluation"]["heldout_start"] = 4000
    path.write_text(yaml.safe_dump(cfg))
    assert run(["--config", str(path)], tiny_env(), tmp_path) == cli.EXIT_CONFIG
    path2, _ = write_project(tmp_path / "p2", heldout=4000)
    assert run(["--config", str(path2)], tiny_env(), tmp_path) == cli.EXIT_CONFIG
    assert "heldout_start must be 3800" in capsys.readouterr().err


def test_the_run_reads_no_heldout_image_or_record(tmp_path):
    path, _ = write_project(tmp_path, default_evaluation(first=3))
    opened = []
    from PIL import Image

    def li(p):
        opened.append(Path(p).name)
        return Image.open(p).convert("RGB")
    assert run(["--config", str(path)], tiny_env(load_image=li), tmp_path) == cli.EXIT_OK
    assert opened == [f"VizWiz_val_{i:08d}.jpg" for i in range(3)]
    for f in (tmp_path / "out").iterdir():
        assert SENTINEL.encode() not in f.read_bytes(), f.name


def test_only_the_approved_10k_checkpoint_run_is_accepted(tmp_path, capsys):
    for run_name, rec in (("recon_pilot", "mlp3_paper"), ("recon_paper_10k_mlp3_paper", "mlp3"), ("recon", "mlp3_small")):
        path, _ = write_project(tmp_path / run_name, run_name=run_name, reconstructor=rec)
        assert run(["--config", str(path)], tiny_env(), tmp_path / run_name) == cli.EXIT_CONFIG
        assert "not the approved 10k mlp3_paper config" in capsys.readouterr().err


@pytest.mark.parametrize("mutate,match", [(lambda c: c["evaluation"]["strategies"].append({"id": "x", "name": "baseline", "foo": 1}), "unknown key"),
                                          (lambda c: c["evaluation"]["strategies"].append({"id": "baseline", "name": "identity"}), "duplicate"),
                                          (lambda c: c["evaluation"].update(strategies=[{"id": "h", "name": "hard_threshold", "top_k": 100}]), "not a supported budget"),
                                          (lambda c: c["evaluation"].update(strategies=[{"id": "r", "name": "random_select", "top_k": 144}]), "seeds"),
                                          (lambda c: c["evaluation"].update(strategies=[{"id": "s", "name": "soft_reweight", "sr": {"form": "amplify", "gamma": 5}}]), "gamma")])
def test_invalid_strategy_configurations_exit_with_a_clear_message(tmp_path, capsys, mutate, match):
    path, _ = write_project(tmp_path)
    cfg = yaml.safe_load(path.read_text())
    mutate(cfg)
    path.write_text(yaml.safe_dump(cfg))
    assert run(["--config", str(path)], tiny_env(), tmp_path) == cli.EXIT_CONFIG
    assert match in capsys.readouterr().err and not (tmp_path / "out").exists()


def test_missing_files_exit_with_a_configuration_error(tmp_path, capsys):
    assert cli.main(["--config", str(tmp_path / "nope.yaml"), "--output-dir", str(tmp_path / "o")], tiny_env()) == cli.EXIT_CONFIG
    assert "configuration error" in capsys.readouterr().err


# ============================================================================ offline, GPU-free and signal handling
def test_huggingface_is_forced_offline_by_default(proj, monkeypatch):
    path, tmp = proj
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    assert run(["--config", str(path), "--dry-run"], tiny_env(set_offline=True), tmp) == cli.EXIT_OK
    assert os.environ["HF_HUB_OFFLINE"] == "1" and os.environ["TRANSFORMERS_OFFLINE"] == "1"
    assert cli.default_env().set_offline is True


def test_the_sigint_handler_is_restored_after_a_run(proj):
    import signal
    path, tmp = proj
    before = signal.getsignal(signal.SIGINT)
    run(["--config", str(path)], tiny_env(), tmp)
    assert signal.getsignal(signal.SIGINT) is before


def test_the_default_environment_loads_images_like_the_existing_scripts(tmp_path):
    from PIL import Image
    p = tmp_path / "x.png"
    Image.new("RGBA", (5, 4), (1, 2, 3, 4)).save(p)
    img = cli.default_env().load_image(p)
    assert img.mode == "RGB" and img.size == (5, 4)


def test_a_non_ascii_console_message_never_crashes_the_run(tmp_path, monkeypatch):
    ev_cfg = default_evaluation(first=2, strategies=[{"id": "baseline", "name": "baseline"}])
    path, _ = write_project(tmp_path, ev_cfg)
    real_print = print

    def ascii_only_print(msg="", *a, **k):
        msg.encode("ascii")                                                                      # like a console that cannot show non-ASCII text
        return real_print(msg, *a, **k)

    class Unicode:
        def __init__(self, inner):
            self.runner = inner.runner

        def score(self, image, question):
            raise RuntimeError("fehler " + chr(228) + chr(246) + chr(252) + " " + chr(0x2603))
    monkeypatch.setattr("builtins.print", ascii_only_print)
    assert run(["--config", str(path)], tiny_env(scorer_wrapper=Unicode), tmp_path) == cli.EXIT_ERROR_STOP      # printing the message must not raise
    assert "scoring failed" in (tmp_path / "out" / "run.log").read_text(encoding="utf-8")


# ============================================================================ PR #20 remediation: fingerprint scheme 2 (M4), provenance and label (M1, M3), failure handling (m2), reference file (m1)
def _all_strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _all_strings(k)
            yield from _all_strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _all_strings(v)


def read_meta(tmp, out="out"):
    return json.loads((tmp / out / "metadata.json").read_text(encoding="utf-8"))


def test_the_git_commit_is_informational_only_and_committing_never_blocks_a_resume(proj):
    path, tmp = proj
    assert run(["--config", str(path)], tiny_env(), tmp) == cli.EXIT_OK
    first = read_meta(tmp)
    assert "git_commit" not in first["fingerprint_inputs"] and first["fingerprint_scheme"] == 2 == first["fingerprint_inputs"]["fingerprint_scheme"]
    assert first["git"]["commit"] == "c" * 40                                                    # recorded, but not part of the fingerprint
    other = tiny_env(git_info=lambda root: {"available": True, "commit": "d" * 40, "branch": "other", "tracked_modified": ["x.py"], "untracked": ["y.py"]})
    assert run(["--config", str(path), "--resume"], other, tmp) == cli.EXIT_OK                   # another commit, a dirty tree: the same code, so it resumes
    assert read_meta(tmp)["fingerprint"] == first["fingerprint"]


def test_the_fingerprint_covers_every_source_file_by_content(proj):
    path, tmp = proj
    run(["--config", str(path)], tiny_env(), tmp)
    keys = [k for k in read_meta(tmp)["fingerprint_inputs"] if k.startswith("code/")]
    assert keys == [f"code/{p}" for p in md.source_hashes(ROOT)] and "code/src/ladp_eval.py" in keys and "code/scripts/run_ladp_eval.py" in keys
    assert cli.default_env().source_hashes is md.source_hashes


@pytest.mark.parametrize("change", ["edit", "add", "remove"])
def test_a_resume_after_a_source_change_is_refused_and_names_the_file(proj, capsys, change):
    path, tmp = proj
    real = md.source_hashes(ROOT)
    assert run(["--config", str(path)], tiny_env(source_hashes=lambda root: real), tmp) == cli.EXIT_OK
    changed = dict(real)
    if change == "edit":
        changed["src/ladp_eval.py"] = "0" * 64
    elif change == "add":
        changed["src/a_new_module.py"] = "1" * 64
    else:
        del changed["src/ladp_eval.py"]
    before = {f.name: f.read_bytes() for f in (tmp / "out").iterdir()}
    capsys.readouterr()
    assert run(["--config", str(path), "--resume"], tiny_env(source_hashes=lambda root: changed), tmp) == cli.EXIT_STORE
    err = capsys.readouterr().err
    assert "run directory problem" in err and ("code/src/a_new_module.py" if change == "add" else "code/src/ladp_eval.py") in err
    assert {f.name: f.read_bytes() for f in (tmp / "out").iterdir()} == before                  # nothing was touched


@pytest.mark.parametrize("section", [{"priority": {"mode": "additive", "alpha": 0.9, "beta": 0.1}}, {"relevance": {"scorer": "clip_cosine", "norm": "rank"}},
                                     {"loss": {"reconstructor": "mlp3_paper", "norm": "per_image"}}])
def test_the_whole_base_configuration_is_in_the_fingerprint_not_only_the_clip_and_llava_sections(proj, capsys, section):
    path, tmp = proj
    assert run(["--config", str(path)], tiny_env(), tmp) == cli.EXIT_OK
    base = tmp / "configs" / "base.yaml"
    cfg = yaml.safe_load(base.read_text(encoding="utf-8"))
    cfg.update(section)                                                                         # these sections change S, so they change the results
    base.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    capsys.readouterr()
    assert run(["--config", str(path), "--resume"], tiny_env(), tmp) == cli.EXIT_STORE
    assert "base_config_sha256" in capsys.readouterr().err


def test_a_directory_written_with_the_first_fingerprint_scheme_cannot_be_resumed(proj, capsys):
    path, tmp = proj
    assert run(["--config", str(path)], tiny_env(), tmp) == cli.EXIT_OK
    meta_path = tmp / "out" / "metadata.json"
    m = json.loads(meta_path.read_text(encoding="utf-8"))
    m["fingerprint_inputs"].pop("fingerprint_scheme")                                            # what a first-scheme directory looks like
    m.pop("fingerprint_scheme")
    meta_path.write_text(json.dumps(m), encoding="utf-8")
    before = meta_path.read_bytes()
    capsys.readouterr()
    assert run(["--config", str(path), "--resume"], tiny_env(), tmp) == cli.EXIT_STORE
    err = capsys.readouterr().err
    assert "fingerprint scheme 1" in err and "start a new output directory" in err and meta_path.read_bytes() == before


def test_the_summary_of_a_new_run_carries_the_provenance_the_label_and_the_answerability_metrics(proj):
    path, tmp = proj
    assert run(["--config", str(path)], tiny_env(), tmp) == cli.EXIT_OK
    meta, s = read_meta(tmp), json.loads((tmp / "out" / "summary.json").read_text(encoding="utf-8"))
    p = s["provenance"]
    assert p["kind"] == "run_provenance" and p["fingerprint_scheme"] == 2 and p["run_fingerprint"] == meta["fingerprint"]
    assert p["code"]["identity_recorded_at_run_time"] is True and p["code"]["files"] == md.source_hashes(ROOT) and p["code"]["sha256"] == md.code_sha256(p["code"]["files"])
    assert p["code"]["sha256"] == meta["code"]["sha256"]
    assert p["checkpoint"]["best_sha256"] == es.sha256_file(tmp / "checkpoints/recon_paper_10k_mlp3_paper/best.pt") and p["checkpoint"]["weights_fingerprint"] == "m" * 64
    assert p["checkpoint"]["norm_stats_sha256"] == es.sha256_file(tmp / "checkpoints/recon_paper_10k_mlp3_paper/norm_stats.pt")
    e = p["environment"]
    assert e["python_version"] == sys.version.split()[0] and e["python_implementation"] == "CPython" and e["packages"]["torch"] == torch.__version__
    assert set(e["packages"]) == set(md.FINGERPRINT_PACKAGES)
    assert p["dataset"]["indices_sha256"] == md.indices_hash(range(6)) and p["dataset"]["annotations_sha256"] == es.sha256_file(tmp / "data/vizwiz/val.json")
    assert "annotations_path" not in p["dataset"] and "images_dir" not in p["dataset"]
    assert p["configuration"]["evaluation"]["base_config"] == "base.yaml"                       # a path outside the repository is reduced to its file name
    assert p["configuration"]["evaluation_file_sha256"] == md.config_file_sha256(path) and p["git_informational"]["commit"] == "c" * 40
    assert md.find_local_paths(s) == []                                                          # nothing in it is a local path (checked on the parsed strings: JSON text escapes backslashes)
    assert not any(str(tmp) in x or sys.executable in x for x in _all_strings(s))
    assert s["maturity"] == {"label": "exploratory", "note": ev.MATURITY_NOTE} and meta["maturity"] == "exploratory"
    assert all("answerability" in v and v["answerability"]["n_answerable"] + v["answerability"]["n_ground_truth_unanswerable"] == 6 for v in s["strategies"].values())


def test_the_maturity_is_exploratory_or_preliminary_and_never_confirmatory(proj):
    path, tmp = proj
    assert run(["--config", str(path), "--maturity", "preliminary"], tiny_env(), tmp) == cli.EXIT_OK
    assert json.loads((tmp / "out" / "summary.json").read_text())["maturity"]["label"] == "preliminary" and read_meta(tmp)["maturity"] == "preliminary"
    with pytest.raises(SystemExit) as e:
        cli.main(["--config", str(path), "--maturity", "confirmatory"], tiny_env())
    assert e.value.code == 2


def test_the_dry_run_prints_the_code_identity_and_the_fingerprint_scheme(proj, capsys):
    path, tmp = proj
    assert run(["--config", str(path), "--dry-run"], tiny_env(), tmp) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "code: " in out and "code_sha256" in out and "fingerprint (scheme 2)" in out and "maturity=exploratory" in out


def test_a_model_load_failure_is_recorded_releases_the_lock_and_stays_resumable(proj, capsys):
    path, tmp = proj

    def boom(*a):
        raise RuntimeError("CUDA out of memory while loading the model")
    assert run(["--config", str(path)], tiny_env(make_runner_and_scorer=boom), tmp) == cli.EXIT_RUNTIME
    out = tmp / "out"
    m = read_meta(tmp)
    assert m["status"] == "failed" and m["error"]["status"] == "failed" and m["error"]["error_type"] == "RuntimeError"
    assert "out of memory while loading" in m["error"]["error_message"] and m["error"]["phase"] == "load_or_run"
    assert not (out / ".lock").exists() and not (out / "DONE").exists() and read_rows(out) == [] and not (out / "summary.json").exists()
    assert "FAILED" in (out / "run.log").read_text(encoding="utf-8") and "RuntimeError" in capsys.readouterr().err        # the traceback is printed too
    assert run(["--config", str(path), "--resume"], tiny_env(), tmp) == cli.EXIT_OK and (out / "DONE").exists()
    assert read_meta(tmp)["status"] == "complete" and len(read_rows(out)) == 24


def test_a_keyboard_interrupt_while_the_models_load_is_recorded_and_propagates(proj):
    path, tmp = proj

    def interrupted(*a):
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        run(["--config", str(path)], tiny_env(make_runner_and_scorer=interrupted), tmp)
    out = tmp / "out"
    m = read_meta(tmp)
    assert m["status"] == "interrupted" and m["error"]["error_type"] == "KeyboardInterrupt" and not (out / ".lock").exists() and not (out / "DONE").exists()
    assert run(["--config", str(path), "--resume"], tiny_env(), tmp) == cli.EXIT_OK and read_meta(tmp)["status"] == "complete"


def test_a_crash_outside_the_per_strategy_handling_is_recorded_as_failed_with_nothing_half_written(proj):
    path, tmp = proj
    from PIL import Image
    n = {"i": 0}

    def flaky(p):
        n["i"] += 1
        if n["i"] == 3:
            raise OSError("disk read error")
        return Image.open(p).convert("RGB")
    assert run(["--config", str(path)], tiny_env(load_image=flaky), tmp) == cli.EXIT_RUNTIME
    out = tmp / "out"
    m = read_meta(tmp)
    assert m["status"] == "failed" and m["error"]["error_type"] == "OSError" and not (out / ".lock").exists() and not (out / "DONE").exists()
    assert len(read_rows(out)) == 2 * 4                                                          # two whole samples, nothing of the third
    assert run(["--config", str(path), "--resume"], tiny_env(), tmp) == cli.EXIT_OK
    rows = read_rows(out)
    assert len(rows) == 24 and len({r["run_key"] for r in rows}) == 24


def test_the_sigint_handler_is_installed_only_after_the_models_are_loaded(proj):
    import signal
    path, tmp = proj
    seen = {}
    original = signal.getsignal(signal.SIGINT)

    def make_env():
        env = tiny_env()
        inner = env.make_runner_and_scorer

        def make(base_path, base_cfg, device):
            seen["handler_while_loading"] = signal.getsignal(signal.SIGINT)
            return inner(base_path, base_cfg, device)
        env.make_runner_and_scorer = make
        return env
    assert run(["--config", str(path)], make_env(), tmp) == cli.EXIT_OK
    assert seen["handler_while_loading"] is original                                            # while loading, Ctrl-C behaves as usual (it interrupts at once)
    assert signal.getsignal(signal.SIGINT) is original


def test_a_malformed_reference_file_fails_the_run_before_the_model_is_loaded(proj, capsys):
    path, tmp = proj
    ref = tmp / "ref.jsonl"
    ref.write_bytes(b'{"idx": 0, "pred": "a"}\n{"no": "index"}\n')
    env = tiny_env()
    assert run(["--config", str(path), "--compare-baseline", str(ref)], env, tmp) == cli.EXIT_CONFIG
    assert env.made["n"] == 0 and not (tmp / "out").exists() and "no recognisable" in capsys.readouterr().err


def test_the_reference_coverage_is_logged_and_recorded_in_the_summary(proj):
    path, tmp = proj
    ref = tmp / "ref.jsonl"
    ref.write_bytes(b'{"idx": 0, "pred": "REF"}\n{"pred": "x", "idx": 1}\n')                    # swapped key order must work; indices 2..5 are absent
    assert run(["--config", str(path), "--compare-baseline", str(ref)], tiny_env(), tmp) == cli.EXIT_OK
    s = json.loads((tmp / "out" / "summary.json").read_text(encoding="utf-8"))
    assert s["baseline_reproduction"]["compared"] == 2 and s["baseline_reproduction"]["reference_requested"] == 6
    log = (tmp / "out" / "run.log").read_text(encoding="utf-8")
    assert "reference predictions: 2 of 6 requested indices found" in log and "4 requested indices are missing" in log


def test_the_script_imports_neither_transformers_nor_the_hub_before_it_forces_offline_mode():
    import subprocess
    code = ("import sys, importlib.util; sys.path.insert(0, r'%s'); spec = importlib.util.spec_from_file_location('run_ladp_eval', r'%s'); "
            "m = importlib.util.module_from_spec(spec); sys.modules['run_ladp_eval'] = m; spec.loader.exec_module(m); "
            "print('IMPORTED', 'transformers' in sys.modules, 'huggingface_hub' in sys.modules)" % (ROOT, ROOT / "scripts" / "run_ladp_eval.py"))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-500:]
    assert out.stdout.strip().splitlines()[-1] == "IMPORTED False False"                         # a later import then sees HF_HUB_OFFLINE


def test_the_run_log_is_closed_after_every_kind_of_exit(proj, monkeypatch):
    import builtins
    path, tmp = proj
    opened = []
    real_open = builtins.open

    def tracking(file, *a, **k):
        f = real_open(file, *a, **k)
        if str(file).endswith("run.log"):
            opened.append(f)
        return f
    monkeypatch.setattr(builtins, "open", tracking)

    def boom(*a):
        raise RuntimeError("load failed")

    def interrupted(*a):
        raise KeyboardInterrupt
    assert run(["--config", str(path)], tiny_env(), tmp, out="ok") == cli.EXIT_OK                                  # a normal finish
    assert run(["--config", str(path)], tiny_env(make_runner_and_scorer=boom), tmp, out="failed") == cli.EXIT_RUNTIME     # a recorded failure
    with pytest.raises(KeyboardInterrupt):
        run(["--config", str(path)], tiny_env(make_runner_and_scorer=interrupted), tmp, out="interrupted")                # a hard abort
    assert len(opened) == 3 and all(f.closed for f in opened)
