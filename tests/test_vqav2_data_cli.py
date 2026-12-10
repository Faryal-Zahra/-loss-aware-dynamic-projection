"""CPU tests: VQAv2 per-split loader, development data isolation, final guard, run script (tiny random LLaVA), resume / fingerprint, and the
unchanged VizWiz behaviour.  Synthetic fixtures, except two tests that read the real DEVELOPMENT files only, under isolation.  No test reads
real final records, final CSVs or the combined files."""
import csv
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _vqav2_helpers import DEV, EXCLUDED, FINAL, MARKER, ROOT, make_project
from _eval_helpers import make_runner_scorer
from src import eval_metadata as md
from src import ladp_eval as ev
from src import vqa_eval
from vqav2 import data, guard, isolation
from vqav2 import scorer as vs
from vqav2.prompting import PROMPTS, PromptRunner


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


cli, analyze = _script("run_vqav2_eval"), _script("analyze_vqav2")
REAL_DEV = data.SplitSource.default(ROOT, "dev")
needs_real_dev = pytest.mark.skipif(not all(p.is_file() for p in REAL_DEV.readable()), reason="the local development files are absent")

# an independent record of every file opened (not the isolation hook itself)
_opened = None


def _recorder(event, args):
    if _opened is not None and event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        _opened.append(os.path.normcase(os.path.abspath(os.fsdecode(args[0]))))


sys.addaudithook(_recorder)


class recording:
    def __enter__(self):
        global _opened
        _opened = []
        return _opened

    def __exit__(self, *exc):
        global _opened
        _opened = None


def _norm(path):
    return os.path.normcase(os.path.abspath(path))


# ============================================================================ per-split loader
def test_loader_builds_harness_records_for_its_split_only(tmp_path):
    p = make_project(tmp_path)
    dev, final = data.load_split(p.source("dev")), data.load_split(p.source("final"))
    assert set(dev[0]) == {"image", "image_id", "question_id", "question", "answers", "answer_type"}
    assert dev[0]["image"] == "000000000101.jpg" and len(dev[0]["answers"]) == 10
    assert {r["image_id"] for r in dev} == set(DEV) and {r["image_id"] for r in final} == set(FINAL)
    assert MARKER not in json.dumps(dev)
    src = p.source("dev")
    assert src.exclusions is None and not any("final" in str(f.relative_to(tmp_path)) for f in src.readable())
    ev.answer_strings(dev[0]["answers"])


def test_changed_or_inconsistent_files_are_refused(tmp_path):
    p = make_project(tmp_path)
    src = p.source("dev")
    original = src.records.read_text(encoding="utf-8")
    records = json.loads(original)
    src.records.write_text(original + " ", encoding="utf-8")
    with pytest.raises(data.DataError, match="sha256"):
        data.load_split(src)
    for broken in (records[:-1], records[::-1], [{**records[0], "image_id": 201, "image": "000000000201.jpg"}, *records[1:]]):
        src.records.write_text(json.dumps(broken), encoding="utf-8")
        p.repin()                                                                   # refused even if the hash were updated
        with pytest.raises(data.DataError):
            data.load_split(p.source("dev"))


def test_selection_is_deterministic_and_restricted(tmp_path):
    p = make_project(tmp_path)
    dev, final = data.load_split(p.source("dev")), data.load_split(p.source("final"))
    one = data.select(dev, "one_per_image", "dev")
    assert [dev[i]["image_id"] for i in one] == DEV and one == data.select(dev, "one_per_image", "dev")
    assert md.indices_hash(one) == p.source("dev").indices_sha256["one_per_image"]
    assert data.select(dev, {"images": 3}, "dev") == one[:3]
    assert len(data.select(final, "all", "final")) == len(final)
    for bad, split in (({"images": 3}, "final"), ({"images": 0}, "dev"), ({"images": 99}, "dev"), ("first", "dev")):
        with pytest.raises(data.DataError):
            data.select(dev, bad, split)


def test_exclusions_belong_to_final(tmp_path):
    p = make_project(tmp_path)
    assert data.load_exclusions(p.source("final")) == tuple(EXCLUDED)
    with pytest.raises(data.DataError):
        data.load_exclusions(p.source("dev"))
    for ids in ([101], [201, 201], []):
        p.source("final").exclusions.write_text(json.dumps({"split": "final", "image_ids": ids}), encoding="utf-8")
        with pytest.raises(data.DataError):
            data.load_exclusions(p.source("final"))


# ============================================================================ isolation
def test_forbidden_files_raise_also_through_relative_and_upper_case_paths(tmp_path, monkeypatch):
    p = make_project(tmp_path)
    src = p.source("dev")
    final_image = src.images_dir / f"{FINAL[0]:012d}.jpg"
    policy = isolation.Policy(src.protected, src.readable())
    monkeypatch.chdir(tmp_path)
    forbidden = [*p.final_files(), final_image, src.images_dir / "000000000101.jpg", tmp_path / "data" / "vqav2" / "splits" / "new.json"]
    with isolation.active(policy):
        for path in forbidden:
            variants = [path, str(path), os.path.relpath(path), os.fsencode(str(path))]
            if os.name == "nt":
                variants += [str(path).upper(), os.path.relpath(path).replace(os.sep, "/").upper()]
            for variant in variants:
                with pytest.raises(isolation.IsolationError):
                    open(variant, "rb")
        with pytest.raises(isolation.IsolationError):
            os.open(str(p.source("final").exclusions), os.O_RDONLY)
        with pytest.raises(isolation.IsolationError):
            open(tmp_path / "data" / "vqav2" / "splits" / "dev" / ".." / "final" / "records.json", "rb")
        with pytest.raises(isolation.IsolationError):
            os.replace(p.source("final").records, tmp_path / "moved.json")
        for path in src.readable():
            open(path, "rb").close()
        policy.allow([src.images_dir / "000000000101.jpg"])
        open(src.images_dir / "000000000101.jpg", "rb").close()
        open(tmp_path / "unprotected.txt", "w").close()
    assert policy.refused
    open(p.source("final").records, "rb").close()                                   # nothing is blocked outside the policy
    with pytest.raises(isolation.IsolationError):
        isolation.Policy(())


@needs_real_dev
def test_real_development_files_give_the_smoke20_selection_under_isolation():
    policy = isolation.Policy(REAL_DEV.protected, REAL_DEV.readable())
    with recording() as opened, isolation.active(policy):
        records = data.load_split(REAL_DEV)
        smoke = data.select(records, {"images": 20}, "dev")
    assert (len(records), len({r["image_id"] for r in records})) == (2665, 500)
    assert set(opened) == {_norm(p) for p in REAL_DEV.readable()} and not policy.refused
    out = ROOT / "results" / "vqav2" / "smoke20"
    if not (out / "samples.csv").is_file():
        pytest.skip("the smoke20 outputs are absent")
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert md.indices_hash(smoke) == meta["fingerprint_inputs"]["indices_sha256"]
    with open(out / "samples.csv", newline="", encoding="utf-8") as fh:
        samples = list(csv.DictReader(fh))
    assert tuple(int(s["idx"]) for s in samples) == smoke
    for s in samples:
        r = records[int(s["idx"])]
        assert (s["image"], s["question"], s["answer_type"], json.loads(s["gt_answers_json"])) == (r["image"], r["question"], r["answer_type"], r["answers"])


def test_pins_equal_the_attestation():
    doc = json.loads((ROOT / "vqav2" / "split_attestation.json").read_text(encoding="utf-8"))
    for split, pins in data.SPLIT_PINS.items():
        o = doc["outputs"][split]
        assert (pins["sha256"]["records"], pins["n_images"], pins["n_questions"], pins["indices_sha256"]) == (
            o["sha256"], o["images"], o["questions"], o["indices_sha256"])


@pytest.mark.parametrize("name, n_slots, split, select", [("smoke20", 12, "dev", {"images": 20}), ("dev", 12, "dev", "all"), ("final", 11, "final", "all")])
def test_the_real_configs_are_valid(name, n_slots, split, select):             # configuration files only: no data is read
    v, cfg = cli.parse_config(ROOT / "configs" / "vqav2" / f"{name}.yaml")
    assert (v["split"], v["select"]) == (split, select)
    shim = importlib.import_module("types").SimpleNamespace
    slots = ev.build_slots(cfg.entries, shim(model=shim(config=shim(vision_config=shim(image_size=336, patch_size=14)))))
    assert len(slots) == n_slots
    plan = yaml.safe_load((ROOT / "configs" / "vqav2" / "analysis_plan.yaml").read_text(encoding="utf-8"))
    arms = {s.entry_id for s in slots}
    assert {c[k] for c in [plan["primary"], *plan["secondary"]] for k in ("a", "b")} <= arms


# ============================================================================ VizWiz behaviour is untouched
def test_vizwiz_guard_prompt_and_scorer_are_unchanged(tmp_path):
    assert ev.HELDOUT_START == 3800
    with pytest.raises(ev.EvalConfigError):
        ev.select_indices({"indices": [3800]}, 100000)
    with pytest.raises(ev.EvalConfigError):
        ev.select_indices({"first": 3801}, 100000)
    with pytest.raises(ev.EvalConfigError):
        ev.select_indices({"first": 5}, 100000, heldout_start=12697)
    with pytest.raises(ev.EvalConfigError):
        ev.assert_tuning_index(3800)
    (tmp_path / "v.json").write_text(json.dumps([{"image": "a.jpg", "question": "q", "answers": ["x"]}] * 3810), encoding="utf-8")
    assert len(ev.load_annotations(tmp_path / "v.json").records) == 3800
    assert "Unanswerable" in vqa_eval.PROMPT and vqa_eval.build_prompt("Q?") == vqa_eval.PROMPT.format(q="Q?")
    assert vqa_eval.norm("5.") == "5."                                              # the historical VizWiz normalisation stays as it was
    assert "Unanswerable" not in PROMPTS["vqav2_short"]
    assert not any(k.startswith("vqav2") for k in md.source_hashes(ROOT))           # the VizWiz code fingerprint does not see this package


# ============================================================================ run script, guard, resume
class Setup:
    def __init__(self, tmp: Path):
        self.tmp, self.project, self.made, self.prompts, self.images = tmp, make_project(tmp), 0, [], []
        (tmp / "configs").mkdir(exist_ok=True)
        ck = tmp / "checkpoints" / "recon_paper_10k_mlp3_paper"
        ck.mkdir(parents=True)
        (ck / "best.pt").write_bytes(b"w")
        (ck / "norm_stats.pt").write_bytes(b"s")
        (tmp / "configs" / "base.yaml").write_text(yaml.safe_dump({
            "model": {"name": "tiny", "precision": "fp32"}, "clip": {"name": "tiny"}, "loss": {"reconstructor": "mlp3_paper"},
            "training": {"run_name": "recon_paper_10k_mlp3_paper"}, "checkpoints_dir": "checkpoints"}), encoding="utf-8")
        self.plan = tmp / "plan.yaml"
        self.plan.write_text(yaml.safe_dump({"n_resamples": 200, "seed": 0, "alpha": 0.05, "primary": {"a": "identity", "b": "baseline"},
                                             "secondary": []}), encoding="utf-8")

    def config(self, split="dev", select="all", warmup=1):
        path = self.tmp / f"{split}.yaml"
        path.write_text(yaml.safe_dump({"vqav2": {"split": split, "select": select, "prompt": "vqav2_short"}, "evaluation": {
            "name": "t", "base_config": str(self.tmp / "configs" / "base.yaml"), "warmup": warmup,
            "strategies": [{"id": "baseline", "name": "baseline"}, {"id": "identity", "name": "identity"}]}}), encoding="utf-8")
        return str(path)

    def env(self):
        def make(base_path, base, device, prompt_name):
            self.made += 1
            scorer, runner = make_runner_scorer()
            runner.__class__ = PromptRunner
            runner.prompt_name = prompt_name
            call = runner.processor
            prompts = self.prompts

            class Spy:
                def __call__(self, images, text, return_tensors):
                    prompts.append(text)
                    return call(images=images, text=text, return_tensors=return_tensors)

                def __getattr__(self, name):
                    return getattr(call, name)
            runner.processor = Spy()
            return runner, scorer
        info = lambda b, n: {"best_sha256": data.sha256(b), "norm_stats_sha256": data.sha256(n)}
        return cli.Env(make, self.load_image, info, self.project.source, probe=ev.Probe(use_cuda=False), hardware_info=lambda: None,
                       git_info=lambda root: {"available": False}, set_offline=False, shim_geometry=(56, 14), plan=self.plan)

    def load_image(self, path):
        self.images.append(path.name)
        return Image.open(path).convert("RGB")

    def run(self, *args, out="out"):
        return cli.main([*args, "--output-dir", str(self.tmp / out)], self.env())


def _fingerprint(setup, capsys, *args):
    capsys.readouterr()
    assert setup.run(*args, "--dry-run") == cli.EXIT_OK
    return capsys.readouterr().out.split("run fingerprint: ")[1].strip()


def test_dev_run_dry_run_scoring_prompt_and_analysis(tmp_path, capsys):
    s = Setup(tmp_path)
    cfg = s.config()
    _fingerprint(s, capsys, "--config", cfg)
    assert s.made == 0 and not (tmp_path / "out").exists()
    assert s.run("--config", cfg) == cli.EXIT_OK
    out = tmp_path / "out"
    rows = [json.loads(x) for x in (out / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    records = {r["question_id"]: r for r in data.load_split(s.project.source("dev"))}
    assert len(rows) == 2 * len(records)
    for r in rows:
        ans = records[r["question_id"]]["answers"]
        assert r["vqa_acc"] == vs.accuracy(r["pred"], ans) and r["vqa_acc_official_strict"] == vs.official_accuracy(r["pred"], ans)
        assert r["image_id"] == records[r["question_id"]]["image_id"]
    assert s.prompts and all(p.endswith("? Answer the question using a single word or phrase. ASSISTANT:") for p in s.prompts)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["split"] == "vqav2-dev" and "maturity" not in summary and (out / "DONE").exists()
    assert analyze.main(["--run", str(out)], plan_path=s.plan) == 0
    a = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    assert a["primary_analysis"]["primary"]["difference"] == 0.0 and "sensitivity_all_images" not in a
    (out / "DONE").unlink()
    assert analyze.main(["--run", str(out)], plan_path=s.plan) == 1


def test_resume_needs_the_same_fingerprint(tmp_path, capsys):
    s = Setup(tmp_path)
    cfg = s.config()
    first = _fingerprint(s, capsys, "--config", cfg)
    assert first == _fingerprint(s, capsys, "--config", cfg)
    assert s.run("--config", cfg) == cli.EXIT_OK
    assert s.run("--config", cfg) == cli.EXIT_STORE                                 # never started over
    assert s.run("--config", cfg, "--resume") == cli.EXIT_OK
    assert len((tmp_path / "out" / "results.jsonl").read_text(encoding="utf-8").splitlines()) == 2 * len(data.load_split(s.project.source("dev")))
    changed = [s.config(warmup=2), s.config(select="one_per_image")]
    for c in changed:
        assert _fingerprint(s, capsys, "--config", c) != first
        assert s.run("--config", c, "--resume") == cli.EXIT_STORE
    cfg = s.config()
    for path in (s.plan,):                                                          # the analysis plan is covered too
        old = path.read_text(encoding="utf-8")
        path.write_text(old + " \n", encoding="utf-8")
        assert _fingerprint(s, capsys, "--config", cfg) != first
        path.write_text(old, encoding="utf-8")
    assert _fingerprint(s, capsys, "--config", cfg) == first
    # the exclusion list is part of the FINAL fingerprint only
    final = s.config(split="final")
    before = _fingerprint(s, capsys, "--config", final)
    excl = s.project.source("final").exclusions
    excl.write_text(excl.read_text(encoding="utf-8") + " \n", encoding="utf-8")
    assert _fingerprint(s, capsys, "--config", final) != before
    assert _fingerprint(s, capsys, "--config", s.config()) == first


def test_development_succeeds_when_every_final_and_combined_file_is_absent(tmp_path, capsys):
    s = Setup(tmp_path)
    for path in s.project.final_files():
        path.unlink()
    for i in FINAL:
        (s.project.source("dev").images_dir / f"{i:012d}.jpg").unlink()
    (s.project.root / "vqav2" / "split_attestation.json").unlink()
    assert s.run("--config", s.config()) == cli.EXIT_OK
    assert (tmp_path / "out" / "DONE").exists()


def test_development_never_opens_a_forbidden_file(tmp_path, capsys):
    s = Setup(tmp_path)
    cfg = s.config(select={"images": 3})
    src = s.project.source("dev")
    with recording() as opened:
        assert s.run("--config", cfg, "--dry-run") == cli.EXIT_OK
        assert s.run("--config", cfg) == cli.EXIT_OK
    protected = [_norm(p) for p in src.protected]
    inside = {f for f in opened if any(f == d or f.startswith(d + os.sep) for d in protected)}
    images = {_norm(src.images_dir / n) for n in set(s.images)}
    assert len(images) == 3 and inside == {_norm(p) for p in src.readable()} | images
    assert not inside & {_norm(p) for p in s.project.final_files()}
    out = "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "out").iterdir() if p.is_file()) + capsys.readouterr().out
    assert MARKER not in out
    meta = json.loads((tmp_path / "out" / "metadata.json").read_text(encoding="utf-8"))
    assert meta["development_isolation"] is True and "exclusions_sha256" not in meta["fingerprint_inputs"]
    assert set(meta["fingerprint_inputs"]["data_sha256"]) == {"records", "images_csv", "questions_csv"}


def test_a_run_that_reaches_for_a_final_image_is_stopped(tmp_path):
    s = Setup(tmp_path)
    target = s.project.source("dev").images_dir / f"{FINAL[0]:012d}.jpg"
    s.load_image = lambda path: Image.open(target).convert("RGB")                  # a faulty loader
    assert s.run("--config", s.config()) == cli.EXIT_STORE
    assert (tmp_path / "out" / "results.jsonl").read_text(encoding="utf-8") == ""


def test_final_records_are_opened_only_after_approval(tmp_path, capsys, monkeypatch):
    s = Setup(tmp_path)
    cfg = s.config(split="final")
    src = s.project.source("final")
    secret = {_norm(p) for p in (src.records, src.questions_csv, src.images_csv, *s.project.combined())}
    wrong = tmp_path / "wrong.json"
    wrong.write_text(json.dumps({"split": "final", "run_fingerprint": "0" * 64, "approved_by": "x", "approved_on": "d"}), encoding="utf-8")
    with recording() as opened:
        fp = _fingerprint(s, capsys, "--config", cfg)
        assert s.run("--config", cfg) == cli.EXIT_STORE
        assert s.run("--config", cfg, "--freeze", str(wrong)) == cli.EXIT_STORE
    assert not secret & set(opened) and s.made == 0 and not s.images
    freeze = tmp_path / "ok.json"
    freeze.write_text(json.dumps({"split": "final", "run_fingerprint": fp, "approved_by": "x", "approved_on": "d"}), encoding="utf-8")
    real_check, seen = guard.check, {}

    def check(*args):
        seen["before"] = list(cli_opened)
        return real_check(*args)
    monkeypatch.setattr(cli.guard, "check", check)
    with recording() as cli_opened:
        assert s.run("--config", cfg, "--freeze", str(freeze)) == cli.EXIT_OK
    assert not secret & set(seen["before"]) and _norm(src.records) in cli_opened
    assert not {_norm(p) for p in s.project.combined()} & set(cli_opened)           # never the combined files


def test_final_is_locked_without_a_matching_freeze(tmp_path, capsys):
    s = Setup(tmp_path)
    cfg = s.config(split="final")
    fp = _fingerprint(s, capsys, "--config", cfg)
    freeze = tmp_path / "freeze.json"
    assert s.run("--config", cfg) == cli.EXIT_STORE
    for body in ({"split": "final", "run_fingerprint": "0" * 64, "approved_by": "x", "approved_on": "d"},
                 {"split": "final", "run_fingerprint": fp, "approved_by": " ", "approved_on": "d"},
                 {"split": "dev", "run_fingerprint": fp, "approved_by": "x", "approved_on": "d"}):
        freeze.write_text(json.dumps(body), encoding="utf-8")
        assert s.run("--config", cfg, "--freeze", str(freeze)) == cli.EXIT_STORE
    assert s.made == 0 and not (tmp_path / "out").exists()
    freeze.write_text(json.dumps({"split": "final", "run_fingerprint": fp, "approved_by": "x", "approved_on": "d"}), encoding="utf-8")
    capsys.readouterr()
    assert s.run("--config", cfg, "--freeze", str(freeze)) == cli.EXIT_OK
    shown = capsys.readouterr().out + (tmp_path / "out" / "run.log").read_text(encoding="utf-8")
    assert "baseline=" not in shown                                                 # no final-set accuracy is printed or logged
    assert analyze.main(["--run", str(tmp_path / "out")], plan_path=s.plan) == 0
    a = json.loads((tmp_path / "out" / "analysis.json").read_text(encoding="utf-8"))
    assert a["primary_analysis"]["excluded_images"] == EXCLUDED and a["primary_analysis"]["n_images"] == len(FINAL) - 2
    assert a["sensitivity_all_images"]["n_images"] == len(FINAL)


def test_guard_rejects_freeze_on_dev(tmp_path):
    assert guard.check("dev", "f", None) is None
    with pytest.raises(guard.FinalSetLocked):
        guard.check("dev", "f", tmp_path / "x")
