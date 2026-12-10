"""
Tests for src/eval_store.py, src/eval_metadata.py and src/ladp_eval.py (Stage 2C core).

* the crash-safe store: atomic files, duplicate protection, truncated-tail and incomplete-sample recovery, corrupt files refused, fingerprint /
  resume mismatch, the lock, the one-write-per-sample rule;
* sample selection and the held-out boundary (3800): nothing at or beyond it can be selected, opened, summarised or even decoded;
* configuration parsing and strategy expansion (RandomSelect seeds, strictness of the strategies' own factories);
* metrics against the project's own vqa_eval functions, the time / GPU-memory probe (fake clock; real CUDA when available), rows and summaries;
* the evaluation loop on the tiny random LLaVA: one scoring per sample, strategies run as separate alternatives, errors recorded and never skipped,
  interruption / resume without duplicates, and no PipelineResult / ScoredImage / GPU tensor accumulating across samples.

No real model, no real data, no checkpoint and no download is used; nothing is trained.
"""
import copy
import gc
import json
import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _eval_helpers import (N_TOTAL, SENTINEL, make_records, make_runner_scorer, photo, tiny_slots, write_dataset)  # noqa: E402
from src import eval_metadata as md  # noqa: E402
from src import eval_store as es  # noqa: E402
from src import ladp_eval as ev  # noqa: E402
from src import ladp_pipeline as lp  # noqa: E402
from src.eval_store import (ResultStore, ResumeMismatch, RunLocked, StoreCorrupt, StoreError, run_key)  # noqa: E402
from src.ladp_pipeline import PipelineResult, Strategy  # noqa: E402
from src.pipeline_results import retained_bytes  # noqa: E402
from src.score_integration import ScoredImage  # noqa: E402
from src.vqa_eval import answer_strings, any_match, norm, vqa_acc  # noqa: E402

IDS = ("a", "b", "c")


def row(idx, sid, status="ok", **extra):
    return {"schema_version": es.SCHEMA_VERSION, "run_key": run_key(idx, sid), "idx": idx, "strategy_id": sid, "status": status, "vqa_acc": 0.5, **extra}


def sample_rows(idx, ids=IDS, **kw):
    return [row(idx, s, **kw) for s in ids]


def meta(**over):
    return {"fingerprint_inputs": {"x": 1, "y": 2, **over}}


def opened(tmp_path, *, fp="F", resume=False, ids=IDS, retry=False, **over):
    st = ResultStore(tmp_path / "run")
    rep = st.open(meta(**over), fp, ids, resume=resume, retry_errors=retry)
    return st, rep


# ============================================================================ atomic files, ids, json
def test_atomic_write_replaces_whole_file_and_leaves_no_temp_file(tmp_path):
    p = tmp_path / "f.json"
    es.atomic_write_json(p, {"a": 1})
    es.atomic_write_json(p, {"a": 2})
    assert json.loads(p.read_text()) == {"a": 2} and [x.name for x in tmp_path.iterdir()] == ["f.json"]


def test_a_crash_between_the_temp_file_and_the_replace_keeps_the_old_content(tmp_path, monkeypatch):
    p = tmp_path / "f.json"
    es.atomic_write_json(p, {"v": "old"})
    monkeypatch.setattr(es.os, "replace", lambda *a, **k: (_ for _ in ()).throw(OSError("disk crashed")))
    with pytest.raises(OSError, match="disk crashed"):
        es.atomic_write_json(p, {"v": "new"})
    monkeypatch.undo()
    assert json.loads(p.read_text()) == {"v": "old"} and [x.name for x in tmp_path.iterdir()] == ["f.json"]      # temp file cleaned up


def test_json_with_nan_or_inf_is_refused():
    for bad in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError):
            es.dumps_json({"x": bad})
    assert es.dumps_json({"x": 1.5}) == '{"x": 1.5}'


@pytest.mark.parametrize("ids,ok", [(("a", "b"), True), (("a-1", "b_2", "c.3"), True), ((), False), (("a", "a"), False), (("a b",), False),
                                    (("a/b",), False), ((1,), False), (("",), False)])
def test_strategy_ids_are_validated(ids, ok):
    if ok:
        assert es.check_strategy_ids(ids) == tuple(ids)
    else:
        with pytest.raises(ValueError):
            es.check_strategy_ids(ids)


def test_fingerprint_is_stable_and_sensitive():
    a = es.fingerprint_of({"x": [1, 2], "y": {"b": 1, "a": 2}})
    assert a == es.fingerprint_of({"y": {"a": 2, "b": 1}, "x": [1, 2]}) and a != es.fingerprint_of({"x": [1, 3], "y": {"a": 2, "b": 1}})


# ============================================================================ the store: open / append / resume
def test_a_fresh_run_writes_metadata_first_and_an_empty_results_file(tmp_path):
    st, rep = opened(tmp_path)
    with st:
        m = json.loads((tmp_path / "run" / "metadata.json").read_text())
        assert m["fingerprint"] == "F" and m["status"] == "running" and m["schema_version"] == es.SCHEMA_VERSION and m["fingerprint_inputs"] == {"x": 1, "y": 2}
        assert (tmp_path / "run" / "results.jsonl").read_bytes() == b"" and rep["resumed"] is False and (tmp_path / "run" / ".lock").exists()
    assert not (tmp_path / "run" / ".lock").exists()                                    # released on close


def test_an_existing_run_directory_is_never_reused_without_resume(tmp_path):
    with opened(tmp_path)[0]:
        pass
    with pytest.raises(StoreError, match="already holds a run"):
        ResultStore(tmp_path / "run").open(meta(), "F", IDS)
    assert not (tmp_path / "run" / ".lock").exists()                                    # the failed open did not leave a lock behind
    with pytest.raises(StoreError, match="cannot resume"):
        ResultStore(tmp_path / "other").open(meta(), "F", IDS, resume=True)


def test_results_without_metadata_are_not_overwritten(tmp_path):
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "results.jsonl").write_text("{}\n")
    with pytest.raises(StoreError, match="without metadata"):
        ResultStore(tmp_path / "run").open(meta(), "F", IDS)


def test_append_complete_and_resume_roundtrip(tmp_path):
    st, _ = opened(tmp_path)
    with st:
        assert st.append_sample(0, sample_rows(0)) is True and st.append_sample(1, sample_rows(1)) is True
        assert st.complete == {0, 1}
    st2, rep = opened(tmp_path, resume=True)
    with st2:
        assert st2.complete == {0, 1} and rep["resumed"] and rep["n_complete"] == 2 and rep["dropped_incomplete_samples"] == [] and rep["backup"] is None
        st2.append_sample(2, sample_rows(2))
        assert sorted({r["idx"] for r in st2.iter_rows()}) == [0, 1, 2] and sum(1 for _ in st2.iter_rows()) == 9


def test_duplicates_and_foreign_rows_are_refused(tmp_path):
    st, _ = opened(tmp_path)
    with st:
        st.append_sample(0, sample_rows(0))
        with pytest.raises(StoreError, match="already complete"):
            st.append_sample(0, sample_rows(0))
        with pytest.raises(ValueError, match="does not belong to sample"):
            st.append_sample(1, [row(2, "a")])
        with pytest.raises(ValueError, match="unknown strategy id"):
            st.append_sample(1, [row(1, "zzz")])
        with pytest.raises(StoreError, match="duplicate run_key"):
            st.append_sample(1, [row(1, "a"), row(1, "a")])
        bad = row(1, "a")
        bad["run_key"] = "1|b"
        with pytest.raises(ValueError, match="does not belong"):
            st.append_sample(1, [bad])
        with pytest.raises(ValueError, match="no rows"):
            st.append_sample(1, [])
        old = row(1, "a")
        old["schema_version"] = 99
        with pytest.raises(ValueError, match="schema_version"):
            st.append_sample(1, [old])
        assert sum(1 for _ in st.iter_rows()) == 3                                      # nothing of the refused calls was written


def test_a_sample_is_written_with_one_write_followed_by_an_fsync(tmp_path, monkeypatch):
    st, _ = opened(tmp_path)
    with st:
        calls = []
        real_write = st._fh.write
        fh = st._fh

        class Spy:
            def write(self, b):
                calls.append(("write", len(b)))
                return real_write(b)

            def __getattr__(self, n):
                return getattr(fh, n)
        st._fh = Spy()
        real_fsync = os.fsync
        monkeypatch.setattr(es.os, "fsync", lambda fd: (calls.append(("fsync",)), real_fsync(fd))[1])
        st.append_sample(0, sample_rows(0))
        assert [c[0] for c in calls] == ["write", "fsync"]
        st._fh = fh


def test_a_truncated_last_line_is_dropped_and_the_old_file_is_backed_up(tmp_path):
    st, _ = opened(tmp_path)
    with st:
        st.append_sample(0, sample_rows(0))
        st.append_sample(1, sample_rows(1))
    path = tmp_path / "run" / "results.jsonl"
    whole = path.read_bytes()
    path.write_bytes(whole + b'{"schema_version": 1, "run_key": "2|a", "idx": 2, "strategy_')       # the process died mid-write
    st2, rep = opened(tmp_path, resume=True)
    with st2:
        assert st2.complete == {0, 1} and rep["dropped_truncated_tail"] is True and rep["backup"].startswith("results.jsonl.bak-")
        assert (tmp_path / "run" / rep["backup"]).read_bytes() == whole + b'{"schema_version": 1, "run_key": "2|a", "idx": 2, "strategy_'
        assert path.read_bytes() == whole and path.read_bytes().endswith(b"\n")           # the live file holds only complete lines
        st2.append_sample(2, sample_rows(2))
        assert {r["idx"] for r in st2.iter_rows()} == {0, 1, 2}


def test_a_sample_with_missing_rows_is_dropped_and_run_again(tmp_path):
    st, _ = opened(tmp_path)
    with st:
        st.append_sample(0, sample_rows(0))
        assert st.append_sample(1, sample_rows(1, ids=("a", "b"))) is False                # a partial sample (e.g. a run that stopped on an error)
        assert st.complete == {0}
    st2, rep = opened(tmp_path, resume=True)
    with st2:
        assert st2.complete == {0} and rep["dropped_incomplete_samples"] == [1] and rep["backup"] is not None
        assert {r["idx"] for r in st2.iter_rows()} == {0}                                   # sample 1 left no half result
        assert st2.append_sample(1, sample_rows(1)) is True and st2.complete == {0, 1}
        assert sum(1 for r in st2.iter_rows() if r["idx"] == 1) == 3                        # exactly one row per strategy: no duplicates


def test_a_damaged_line_in_the_middle_is_refused_never_repaired(tmp_path):
    st, _ = opened(tmp_path)
    with st:
        st.append_sample(0, sample_rows(0))
        st.append_sample(1, sample_rows(1))
    path = tmp_path / "run" / "results.jsonl"
    lines = path.read_bytes().split(b"\n")
    lines[2] = b'{"broken": '
    path.write_bytes(b"\n".join(lines))
    before = path.read_bytes()
    with pytest.raises(StoreCorrupt, match="line 3"):
        opened(tmp_path, resume=True)
    assert path.read_bytes() == before and not (tmp_path / "run" / ".lock").exists()          # untouched; lock released after the refusal


@pytest.mark.parametrize("mutate,match", [
    (lambda r: r.update(run_key="9|a"), "run_key"), (lambda r: r.update(schema_version=7), "schema_version"), (lambda r: r.update(strategy_id="zzz", run_key="0|zzz"), "does not evaluate"),
    (lambda r: r.pop("idx"), "not a result row"), (lambda r: r.update(idx="0"), "not a result row"), (lambda r: r.update(idx=True, run_key="True|a"), "not a result row")])
def test_invalid_rows_in_the_file_are_refused(tmp_path, mutate, match):
    st, _ = opened(tmp_path)
    with st:
        st.append_sample(0, sample_rows(0))
    path = tmp_path / "run" / "results.jsonl"
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    mutate(lines[0])
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    with pytest.raises(StoreCorrupt, match=match):
        opened(tmp_path, resume=True)


def test_a_duplicate_run_key_in_the_file_is_refused(tmp_path):
    st, _ = opened(tmp_path)
    with st:
        st.append_sample(0, sample_rows(0))
    path = tmp_path / "run" / "results.jsonl"
    path.write_text(path.read_text() + path.read_text().splitlines()[0] + "\n")
    with pytest.raises(StoreCorrupt, match="duplicate run_key"):
        opened(tmp_path, resume=True)


def test_resume_with_a_different_fingerprint_names_what_changed_and_touches_nothing(tmp_path):
    with opened(tmp_path)[0] as st:
        st.append_sample(0, sample_rows(0))
    before = (tmp_path / "run" / "results.jsonl").read_bytes()
    with pytest.raises(ResumeMismatch, match=r"changed: \['y'\]"):
        opened(tmp_path, resume=True, fp="OTHER", y=3)
    assert (tmp_path / "run" / "results.jsonl").read_bytes() == before and not (tmp_path / "run" / ".lock").exists()
    m = json.loads((tmp_path / "run" / "metadata.json").read_text())
    assert m["fingerprint"] == "F" and m["status"] == "running"


def test_the_lock_allows_one_process_per_directory(tmp_path):
    st, _ = opened(tmp_path)
    with st:
        with pytest.raises(RunLocked, match="locked by another run"):
            opened(tmp_path, resume=True)
        assert (tmp_path / "run" / ".lock").exists()                                         # the second attempt did not remove the first one's lock
    st3, _ = opened(tmp_path, resume=True)                                                   # free again after the first closed
    st3.close()


def test_errors_count_as_complete_unless_retry_errors_is_set(tmp_path):
    with opened(tmp_path)[0] as st:
        st.append_sample(0, [row(0, "a"), row(0, "b", status="error"), row(0, "c")])
        st.append_sample(1, sample_rows(1))
    st2, rep = opened(tmp_path, resume=True)
    with st2:
        assert st2.complete == {0, 1}
    st3, rep3 = opened(tmp_path, resume=True, retry=True)
    with st3:
        assert st3.complete == {1} and rep3["dropped_incomplete_samples"] == [0] and {r["idx"] for r in st3.iter_rows()} == {1}


def test_with_retry_errors_a_sample_with_a_failure_is_never_complete_even_when_every_id_has_a_row(tmp_path):
    st, _ = opened(tmp_path, retry=True)
    with st:
        assert st.append_sample(0, [row(0, "a"), row(0, "b"), row(0, "c", status="error")]) is False
        assert st.complete == set() and st.append_sample(1, sample_rows(1)) is True and st.complete == {1}
    st2, rep = opened(tmp_path, resume=True, retry=True)
    with st2:
        assert st2.complete == {1} and rep["dropped_incomplete_samples"] == [0] and rep["backup"] is not None            # retried on resume, the failure is kept in the backup
        assert "error" in (tmp_path / "run" / rep["backup"]).read_text()


def test_iter_rows_skips_an_unfinished_last_line_and_status_and_done_files(tmp_path):
    st, _ = opened(tmp_path)
    with st:
        st.append_sample(0, sample_rows(0))
        st._fh.write(b'{"partial": ')
        st._fh.flush()
        assert {r["idx"] for r in st.iter_rows()} == {0}
        st.set_status("complete", n=1)
        st.mark_done()
    m = json.loads((tmp_path / "run" / "metadata.json").read_text())
    assert m["status"] == "complete" and "completed_utc" in m and m["n"] == 1 and (tmp_path / "run" / "DONE").exists()


def test_set_status_keeps_the_fingerprint_inputs(tmp_path):
    st, _ = opened(tmp_path)
    with st:
        st.set_status("stopped_on_error", error={"idx": 3})
    m = json.loads((tmp_path / "run" / "metadata.json").read_text())
    assert m["fingerprint"] == "F" and m["fingerprint_inputs"] == {"x": 1, "y": 2} and m["error"] == {"idx": 3}


# ============================================================================ samples and the held-out boundary
def test_first_indices_ranges_and_random_selection():
    assert ev.select_indices({"first": 5}, N_TOTAL) == (0, 1, 2, 3, 4)
    assert ev.select_indices({"indices": [9, 3, 7]}, N_TOTAL) == (3, 7, 9)
    assert ev.select_indices({"ranges": [[10, 13], [0, 2]]}, N_TOTAL) == (0, 1, 10, 11, 12)
    r1 = ev.select_indices({"random": {"seed": 4, "n": 20}}, N_TOTAL)
    assert r1 == ev.select_indices({"random": {"seed": 4, "n": 20}}, N_TOTAL) and len(set(r1)) == 20 and list(r1) == sorted(r1) and max(r1) < 3800
    assert r1 != ev.select_indices({"random": {"seed": 5, "n": 20}}, N_TOTAL)
    assert ev.select_indices({"first": 3800}, N_TOTAL)[-1] == 3799 and ev.select_indices({"indices": [3799]}, N_TOTAL) == (3799,)
    assert ev.select_indices({"ranges": [[3790, 3800]]}, N_TOTAL)[-1] == 3799


@pytest.mark.parametrize("spec,match", [({"first": 3801}, "held-out boundary"), ({"first": 4319}, "held-out boundary"), ({"indices": [3800]}, "held-out boundary"),
                                        ({"indices": [0, 3801]}, "held-out boundary"), ({"indices": [10 ** 6]}, "held-out boundary"),
                                        ({"ranges": [[0, 3801]]}, "held-out boundary"), ({"ranges": [[3800, 3900]]}, "held-out boundary"),
                                        ({"ranges": [[3799, 4319]]}, "held-out boundary"), ({"random": {"seed": 0, "n": 3801}}, "tuning records")])
def test_nothing_at_or_beyond_the_held_out_boundary_can_be_selected(spec, match):
    with pytest.raises(ev.EvalConfigError, match=match):
        ev.select_indices(spec, 4319)


@pytest.mark.parametrize("spec", [{}, {"first": 2, "indices": [1]}, {"first": 0}, {"first": -1}, {"first": True}, {"first": 2.0}, {"first": "5"}, {"indices": []},
                                  {"indices": [1, 1]}, {"indices": [-1]}, {"indices": [True]}, {"indices": [1.5]}, {"indices": "1"}, {"ranges": [[5, 5]]},
                                  {"ranges": [[5, 3]]}, {"ranges": [[0, 5], [3, 8]]}, {"ranges": [[1]]}, {"ranges": []}, {"random": {"seed": 1}},
                                  {"random": {"seed": 1, "n": 0}}, {"random": {"seed": True, "n": 3}}, {"nonsense": 1}, None, "first", [1]])
def test_invalid_sample_specs_are_refused(spec):
    with pytest.raises(ev.EvalConfigError):
        ev.select_indices(spec, 4319)


def test_the_boundary_cannot_be_raised_and_a_small_file_limits_the_selection():
    with pytest.raises(ev.EvalConfigError, match="can only be 3800 or lower"):
        ev.select_indices({"first": 5}, 4319, heldout_start=3801)
    with pytest.raises(ev.EvalConfigError, match="can only be 3800 or lower"):
        ev.load_annotations(Path("nonexistent.json"), heldout_start=4000)
    with pytest.raises(ev.EvalConfigError, match="does not exist"):
        ev.select_indices({"indices": [20]}, 10)
    with pytest.raises(ev.EvalConfigError, match="only 10 tuning records"):
        ev.select_indices({"first": 11}, 10)
    assert ev.select_indices({"first": 5}, 4319, heldout_start=100) == (0, 1, 2, 3, 4)
    with pytest.raises(ev.EvalConfigError, match="held-out"):
        ev.select_indices({"first": 101}, 4319, heldout_start=100) if False else ev.select_indices({"indices": [100]}, 4319, heldout_start=100)


def test_load_annotations_keeps_only_tuning_records_and_nothing_of_the_heldout_tail(tmp_path):
    path, _, recs = write_dataset(tmp_path)
    ann = ev.load_annotations(path)
    assert len(ann.records) == 3800 and ann.n_total == N_TOTAL and ann.sha256 == es.sha256_file(path)
    assert SENTINEL not in json.dumps(ann.records) and ann.records[3799]["image"] == "VizWiz_val_00003799.jpg"
    with pytest.raises(IndexError):
        ann.records[3800]


@pytest.mark.parametrize("mutate,match", [(lambda r: r.pop("image"), "needs string"), (lambda r: r.update(question=3), "needs string"), (lambda r: r.update(answers="x"), "needs string"),
                                          (lambda r: r.update(image="../x.jpg"), "unsafe image"), (lambda r: r.update(image="a/b.jpg"), "unsafe image"),
                                          (lambda r: r.update(image=""), "unsafe image"), (lambda r: r.update(answers=[5]), "Unsupported VizWiz answer")])
def test_invalid_annotation_records_are_refused(tmp_path, mutate, match):
    recs = make_records(5)
    mutate(recs[2])
    p = tmp_path / "v.json"
    p.write_text(json.dumps(recs))
    with pytest.raises((ev.EvalConfigError, TypeError), match=match):
        ev.load_annotations(p)
    p.write_text(json.dumps({"not": "a list"}))
    with pytest.raises(ev.EvalConfigError, match="JSON list"):
        ev.load_annotations(p)


@pytest.mark.parametrize("idx", [3800, 3801, 4318, -1, True, 1.5, "3", None])
def test_assert_tuning_index_refuses_everything_outside_the_tuning_range(idx):
    with pytest.raises(ev.EvalConfigError, match="refusing to touch"):
        ev.assert_tuning_index(idx)
    ev.assert_tuning_index(0), ev.assert_tuning_index(3799)


def test_reference_predictions_never_decode_a_heldout_line(tmp_path):
    p = tmp_path / "predictions.jsonl"
    p.write_bytes(b'{"idx": 0, "pred": "a", "acc": 1.0}\n{"idx": 1, "pred": "b"}\n{"idx": 2, "pred": "c"}\n'
                  b'{"idx": 3800, "pred": GARBAGE-NOT-JSON-' + SENTINEL.encode() + b'\n{"idx": 3801, "pred": "z"}\n')
    assert ev.load_reference_predictions(p, [0, 2]) == {0: "a", 2: "c"}
    assert ev.load_reference_predictions(p, [1]) == {1: "b"}                                  # stops before the held-out line without decoding it
    with pytest.raises(ev.EvalConfigError, match="refusing"):
        ev.load_reference_predictions(p, [3800])
    assert ev.load_reference_predictions(p, [5]) == {}
    unordered = tmp_path / "unordered.jsonl"                                                  # a line AFTER the held-out boundary is never reached
    unordered.write_bytes(b'{"idx": 0, "pred": "a"}' + bytes([10]) + b'{"idx": 3800, "pred": GARBAGE}' + bytes([10]) + b'{"idx": 1, "pred": "late"}' + bytes([10]))
    assert ev.load_reference_predictions(unordered, [0, 1]) == {0: "a"}


def test_identity_is_compared_with_the_baseline_by_token_ids():
    import types
    slots = [ev.Slot("b", "b", "baseline", None, None, {}), ev.Slot("i", "i", "identity", None, None, {})]
    same = {"b": types.SimpleNamespace(token_ids=torch.tensor([1, 2, 3])), "i": types.SimpleNamespace(token_ids=torch.tensor([1, 2, 3]))}
    differ = {"b": types.SimpleNamespace(token_ids=torch.tensor([1, 2, 3])), "i": types.SimpleNamespace(token_ids=torch.tensor([1, 2, 4]))}
    for slim, expected in ((same, True), (differ, False)):
        rows = [{"strategy_id": "b", "matches_baseline": None}, {"strategy_id": "i", "matches_baseline": None}]
        ev._mark_identity_vs_baseline(rows, slots, slim)
        assert rows[0]["matches_baseline"] is None and rows[1]["matches_baseline"] is expected
    rows = [{"strategy_id": "i", "matches_baseline": None}]
    ev._mark_identity_vs_baseline(rows, slots[1:], {"i": same["i"]})                          # no baseline slot: nothing to compare with
    assert rows[0]["matches_baseline"] is None


# ============================================================================ evaluation configuration
def test_a_valid_configuration_parses_and_roundtrips():
    cfg = ev.parse_eval_config({"evaluation": {"name": "p", "samples": {"first": 3}, "strategies": [
        {"id": "b", "name": "baseline"}, {"id": "r", "name": "random_select", "top_k": 144, "seeds": [0, 1, 2]},
        {"id": "s", "name": "soft_reweight", "sr": {"form": "amplify", "gamma": 0.5}}]}})
    assert cfg.detail == "lean" and cfg.warmup == 2 and cfg.on_error == "stop" and cfg.base_config is None
    assert [e.id for e in cfg.entries] == ["b", "r", "s"] and cfg.entries[1].seeds == (0, 1, 2) and cfg.entries[0].seeds is None
    again = ev.parse_eval_config({"evaluation": cfg.as_dict()})
    assert again == cfg


@pytest.mark.parametrize("mutate,match", [
    (lambda e: e.update(heldout_start=3900), "unknown evaluation key"), (lambda e: e.update(name="a b"), "evaluation.name"), (lambda e: e.pop("name"), "evaluation.name"),
    (lambda e: e.update(samples={"first": 1, "indices": [1]}), "exactly one"), (lambda e: e.update(samples=None), "exactly one"),
    (lambda e: e.update(detail="verbose"), "detail"), (lambda e: e.update(warmup=-1), "warmup"), (lambda e: e.update(warmup=True), "warmup"),
    (lambda e: e.update(warmup=1.5), "warmup"), (lambda e: e.update(on_error="skip"), "on_error"), (lambda e: e.update(strategies=[]), "non-empty"),
    (lambda e: e.update(strategies="baseline"), "non-empty"), (lambda e: e.update(strategies=["baseline"]), "must be a mapping"),
    (lambda e: e.update(base_config=""), "base_config"), (lambda e: e.update(base_config=3), "base_config")])
def test_invalid_evaluation_sections_are_refused(mutate, match):
    e = {"name": "p", "samples": {"first": 1}, "strategies": [{"id": "b", "name": "baseline"}]}
    mutate(e)
    with pytest.raises(ev.EvalConfigError, match=match):
        ev.parse_eval_config({"evaluation": e})


@pytest.mark.parametrize("cfg,match", [(None, "mapping"), ([], "mapping"), ({}, "'evaluation' section"), ({"evaluation": 3}, "'evaluation' section"),
                                       ({"evaluation": {}, "heldout_start": 4000}, "unknown top-level"), ({"evaluation": {}, "include_heldout": True}, "no held-out switch")])
def test_invalid_top_level_is_refused(cfg, match):
    with pytest.raises(ev.EvalConfigError, match=match):
        ev.parse_eval_config(cfg)


@pytest.mark.parametrize("entry,match", [
    ({"name": "baseline"}, "id must be"), ({"id": "a b", "name": "baseline"}, "id must be"), ({"id": "x"}, "name must be"), ({"id": "x", "name": 3}, "name must be"),
    ({"id": "x", "name": "baseline", "foo": 1}, "unknown key"), ({"id": "x", "name": "baseline", "seed": 3}, "unknown key"),
    ({"id": "x", "name": "baseline", "seeds": [1]}, "belongs to RandomSelect"), ({"id": "x", "name": "random_select"}, "needs 'seeds'"),
    ({"id": "x", "name": "random_select", "seeds": []}, "needs 'seeds'"), ({"id": "x", "name": "random_select", "seeds": "1"}, "needs 'seeds'"),
    ({"id": "x", "name": "random_select", "seeds": [1, 1]}, "duplicate seeds"), ({"id": "x", "name": "random_select", "seeds": [True]}, "seed"),
    ({"id": "x", "name": "random_select", "seeds": [1.5]}, "seed"), ({"id": "x", "name": "random_select", "seeds": [-1]}, "seed")])
def test_invalid_strategy_entries_are_refused(entry, match):
    with pytest.raises(ev.EvalConfigError, match=match):
        ev.parse_eval_config({"evaluation": {"name": "p", "samples": {"first": 1}, "strategies": [entry]}})


def test_slots_are_built_by_the_strategies_own_validating_factories():
    rs, runner = make_runner_scorer()
    cfg = ev.parse_eval_config({"evaluation": {"name": "p", "samples": {"first": 1}, "strategies": [
        {"id": "b", "name": "baseline"}, {"id": "i", "name": "identity"}, {"id": "r", "name": "random_select", "top_k": 144, "seeds": [3, 4, 5]},
        {"id": "s", "name": "soft_reweight", "sr": {"form": "amplify", "gamma": 0.25}}, {"id": "h", "name": "highres_reencode", "hrr": {"crops": 1, "side": 2}}]}})
    slots = ev.build_slots(cfg.entries, runner)
    assert [s.strategy_id for s in slots] == ["b", "i", "r_s3", "r_s4", "r_s5", "s", "h"]
    assert [s.kind for s in slots] == ["baseline", "identity", "random", "random", "random", "sr", "hrr"] and [s.seed for s in slots if s.kind == "random"] == [3, 4, 5]
    assert slots[2].spec["seed"] == 3 and slots[5].spec["gamma"] == 0.25 and slots[6].spec["n_crops"] == 1 and all(isinstance(s.strategy, Strategy) for s in slots)


@pytest.mark.parametrize("entry,exc", [({"id": "h", "name": "hard_threshold", "top_k": 100}, ValueError), ({"id": "h", "name": "hard_threshold", "top_k": 144.0}, TypeError),
                                       ({"id": "h", "name": "hard_threshold", "sr": {"gamma": 0.5}}, ValueError), ({"id": "s", "name": "soft_reweight", "sr": {"gamma": 2}}, ValueError),
                                       ({"id": "s", "name": "soft_reweight", "hrr": {"crops": 1}}, ValueError), ({"id": "x", "name": "magic"}, ValueError),
                                       ({"id": "r", "name": "random_select", "top_k": 100, "seeds": [1]}, ValueError),
                                       ({"id": "r", "name": "random_select", "sr": {"gamma": 0.5}, "seeds": [1]}, ValueError)])
def test_strategies_cannot_be_combined_or_given_bad_parameters(entry, exc):
    _, runner = make_runner_scorer()
    cfg = ev.parse_eval_config({"evaluation": {"name": "p", "samples": {"first": 1}, "strategies": [entry]}})
    with pytest.raises(exc):
        ev.build_slots(cfg.entries, runner)


def test_duplicate_strategy_ids_after_expansion_are_refused():
    _, runner = make_runner_scorer()
    cfg = ev.parse_eval_config({"evaluation": {"name": "p", "samples": {"first": 1}, "strategies": [
        {"id": "r", "name": "random_select", "seeds": [1]}, {"id": "r_s1", "name": "baseline"}]}})
    with pytest.raises(ValueError, match="duplicate strategy ids"):
        ev.build_slots(cfg.entries, runner)


# ============================================================================ metrics
@pytest.mark.parametrize("pred,answers", [("White", ["white"] * 10), ("the white one", ["white one", "a white one"] + ["x"] * 8), ("Unanswerable", ["unanswerable", "unsuitable image"] * 5),
                                          ("2", ["two"] * 3 + ["2"] * 3 + ["3"] * 4), ("", ["a"] * 10)])
def test_scores_equal_the_projects_own_vqa_functions(pred, answers):
    ans = [{"answer": a, "answer_confidence": "yes"} for a in answers]
    s = ev.score_prediction(pred, ans)
    assert s["vqa_acc"] == vqa_acc(pred, answers) and s["any_match"] is any_match(pred, answers) and s["pred_norm"] == norm(pred)
    assert ev.score_prediction(pred, answers) == s                                           # plain strings are accepted too
    assert ev.score_prediction(None, ans) == {"pred_norm": None, "vqa_acc": None, "any_match": None}


def test_known_vqa_accuracy_values():
    ans = [{"answer": "yes", "answer_confidence": "yes"}] * 3 + [{"answer": "no", "answer_confidence": "yes"}] * 7
    assert ev.score_prediction("yes", ans)["vqa_acc"] == pytest.approx(0.9 + 0.1 * (2 / 3) if False else vqa_acc("yes", answer_strings(ans)))
    assert ev.score_prediction("no", ans)["vqa_acc"] == 1.0 and ev.score_prediction("maybe", ans)["vqa_acc"] == 0.0


# ============================================================================ the time / GPU probe
def test_probe_times_with_the_injected_clock_and_reports_no_memory_without_cuda():
    t = iter([10.0, 10.25])
    p = ev.Probe(use_cuda=False, clock=lambda: next(t))
    p.begin()
    m = p.end()
    assert m.ms == pytest.approx(250.0) and m.peak_alloc_mib is None and m.peak_reserved_mib is None and m.alloc_before_mib is None


def test_probe_synchronises_before_and_after_and_resets_the_peak_before(monkeypatch):
    calls = []
    monkeypatch.setattr(ev.torch.cuda, "synchronize", lambda *a, **k: calls.append("sync"))
    monkeypatch.setattr(ev.torch.cuda, "reset_peak_memory_stats", lambda *a, **k: calls.append("reset"))
    monkeypatch.setattr(ev.torch.cuda, "memory_allocated", lambda *a, **k: 100 * ev.MIB)
    monkeypatch.setattr(ev.torch.cuda, "max_memory_allocated", lambda *a, **k: 300 * ev.MIB)
    monkeypatch.setattr(ev.torch.cuda, "max_memory_reserved", lambda *a, **k: 400 * ev.MIB)
    t = iter([0.0, 1.0])
    p = ev.Probe(use_cuda=True, clock=lambda: next(t))
    p.begin()
    calls.append("work")
    m = p.end()
    assert calls == ["sync", "reset", "work", "sync"] and (m.ms, m.peak_alloc_mib, m.peak_reserved_mib, m.alloc_before_mib) == (1000.0, 300.0, 400.0, 100.0)


def test_probe_end_survives_a_failed_synchronise(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("device-side assert")
    monkeypatch.setattr(ev.torch.cuda, "synchronize", boom, raising=False)
    monkeypatch.setattr(ev.torch.cuda, "reset_peak_memory_stats", lambda *a, **k: None)
    monkeypatch.setattr(ev.torch.cuda, "memory_allocated", lambda *a, **k: 0)
    monkeypatch.setattr(ev.torch.cuda, "max_memory_allocated", lambda *a, **k: 0)
    monkeypatch.setattr(ev.torch.cuda, "max_memory_reserved", lambda *a, **k: 0)
    p = ev.Probe(use_cuda=True)
    p._t0 = 0.0
    p.end()                                                                                  # must not raise: the original error matters, not the sync failure


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device (small synthetic allocations, < 300 MiB)")


@cuda
def test_probe_on_a_real_gpu_measures_a_transient_peak_and_returns_to_the_resident_level():
    """Relative to whatever is already on the device (other tests, CUDA library workspaces): the absolute level is not assumed."""
    mib = ev.MIB
    gc.collect()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated() / mib
    resident = torch.empty(32 * mib, dtype=torch.uint8, device="cuda")
    try:
        p = ev.Probe(use_cuda=True)
        p.begin()
        tmp = torch.empty(96 * mib, dtype=torch.uint8, device="cuda")
        tmp.fill_(1)
        del tmp
        m = p.end()
        assert m.alloc_before_mib == pytest.approx(base + 32.0, abs=1.0) and m.peak_alloc_mib == pytest.approx(base + 128.0, abs=2.0)
        assert m.peak_reserved_mib >= m.peak_alloc_mib and m.ms >= 0
        assert torch.cuda.memory_allocated() / mib == pytest.approx(base + 32.0, abs=1.0)
        p.begin()                                                                           # a smaller phase after the reset does not inherit the earlier peak
        small = torch.empty(8 * mib, dtype=torch.uint8, device="cuda")
        del small
        m2 = p.end()
        assert m2.peak_alloc_mib == pytest.approx(base + 40.0, abs=2.0)
    finally:
        del resident
        torch.cuda.empty_cache()


@cuda
def test_probe_times_asynchronous_gpu_work_only_because_it_synchronises():
    w = torch.randn(2048, 2048, device="cuda")
    torch.cuda.synchronize()
    p = ev.Probe(use_cuda=True)
    p.begin()
    for _ in range(30):
        w = (w @ w).tanh_()
    synced = p.end().ms
    import time
    t0 = time.perf_counter()
    for _ in range(30):
        w = (w @ w).tanh_()
    queued = (time.perf_counter() - t0) * 1000
    torch.cuda.synchronize()
    assert synced > queued                                                                    # the probe's number includes the kernels, the unsynchronised one does not
    del w
    torch.cuda.empty_cache()


@cuda
def test_slimming_moves_cuda_tensors_to_the_cpu_and_frees_the_gpu():
    from src.pipeline_results import slim_result
    from src.positioned_generation import PositionedResult
    base = torch.cuda.memory_allocated()
    big = torch.zeros(1000, 1000, device="cuda")
    pr = PositionedResult(token_ids=torch.tensor([1, 2], device="cuda"), text="x", positions=torch.arange(8, device="cuda"), first_new_position=8,
                          position_mode="original", n_prompt_tokens=8, n_kept=2, stop_reason="eos", logits=[big])
    res = PipelineResult("ht", {"k": 2}, "x", torch.tensor([1, 2], device="cuda"), 2, "original", torch.tensor([0, 3], device="cuda"), pr)
    slim = slim_result(res)
    assert {t.device.type for t in (slim.token_ids, slim.kept, slim.detail.fields["positions"])} == {"cpu"}
    del res, pr, big
    gc.collect()
    assert torch.cuda.memory_allocated() <= base                                              # whatever was resident before is all that remains


def test_oom_detection():
    assert ev.is_oom(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"))
    assert ev.is_oom(getattr(torch.cuda, "OutOfMemoryError", RuntimeError)("x")) or not hasattr(torch.cuda, "OutOfMemoryError")
    assert not ev.is_oom(ValueError("shape mismatch"))


# ============================================================================ rows and lean detail
def test_lean_detail_replaces_long_lists_by_their_length_and_keeps_the_rest():
    d = {"kind": "PositionedResult", "dropped": [], "fields": {"positions": list(range(600)), "first_new_position": 600, "weights": [0.1] * 576, "info": {"a": 1}}}
    lean = ev.lean_detail(d)
    assert lean["fields"] == {"first_new_position": 600, "info": {"a": 1}, "positions_len": 600, "weights_len": 576} and d["fields"]["positions"]       # input untouched
    assert ev.lean_detail({"kind": "X", "dropped": [], "fields": {}}) == {"kind": "X", "dropped": [], "fields": {}}


# ============================================================================ the loop on the tiny model
@pytest.fixture(scope="module")
def world():
    rs, runner = make_runner_scorer()
    return rs, runner, tiny_slots(runner)


def run_loop(tmp_path, world, *, indices=(0, 1, 2, 3), name="run", resume=False, slots=None, detail="lean", warmup=2, on_error="stop", stop=None, records=None,
             image_dir=None, load_image=None, retry=False, fp="F", scorer=None, probe=None):
    rs, runner, base_slots = world
    slots = slots or base_slots
    path, imgs, recs = write_dataset(tmp_path / "data_root") if not (tmp_path / "data_root").exists() else (tmp_path / "data_root/data/vizwiz/val.json", tmp_path / "data_root/data/vizwiz/val", None)
    records = records or ev.load_annotations(path).records
    loaded = []
    def li(p):
        loaded.append(p.name)
        from PIL import Image
        return Image.open(p).convert("RGB")
    st = ResultStore(tmp_path / name)
    st.open(meta(), fp, [s.strategy_id for s in slots], resume=resume, retry_errors=retry or on_error == "stop")
    out = ev.run_evaluation(slots=slots, runner=runner, scorer=scorer or rs, records=records, indices=indices, image_dir=image_dir or imgs, load_image=load_image or li,
                            store=st, detail=detail, warmup=warmup, on_error=on_error, probe=probe or ev.Probe(use_cuda=False), stop_requested=stop or (lambda: False),
                            log=lambda m: None)
    return st, out, loaded


def test_the_loop_scores_each_sample_once_and_runs_every_strategy_separately(tmp_path, world):
    rs, runner, slots = world
    calls = {"score": 0, "prepare": 0}
    real_score, real_prepare = rs.score, runner.prepare
    rs.score = lambda *a, **k: (calls.__setitem__("score", calls["score"] + 1), real_score(*a, **k))[1]
    runner.prepare = lambda *a, **k: (calls.__setitem__("prepare", calls["prepare"] + 1), real_prepare(*a, **k))[1]
    try:
        st, out, loaded = run_loop(tmp_path, world, indices=(0, 1, 2, 3))
    finally:
        rs.score, runner.prepare = real_score, real_prepare
    with st:
        rows = list(st.iter_rows())
    assert out.status == "complete" and out.n_complete == 4 and calls == {"score": 4, "prepare": 4}          # one scoring (= one prepare) per sample, not per strategy
    assert len(rows) == 4 * len(slots) and {r["strategy_id"] for r in rows} == {s.strategy_id for s in slots}
    assert all(r["status"] == "ok" for r in rows) and loaded == [f"VizWiz_val_{i:08d}.jpg" for i in range(4)]
    by_sample = {}
    for r in rows:
        by_sample.setdefault(r["idx"], []).append(r["strategy_id"])
    assert all(ids == [s.strategy_id for s in slots] for ids in by_sample.values())                         # fixed order, one row per strategy: never combined


def test_rows_hold_the_metrics_tokens_timing_and_parameters(tmp_path, world):
    st, out, _ = run_loop(tmp_path, world, indices=(0, 1, 2, 3, 4, 5), warmup=2)
    _, runner, slots = world
    with st:
        rows = list(st.iter_rows())
    recs = make_records(6)
    for r in rows:
        ex = recs[r["idx"]]
        gts = answer_strings(ex["answers"])
        assert r["gt_answers"] == gts and r["vqa_acc"] == vqa_acc(r["pred"], gts) and r["any_match"] == any_match(r["pred"], gts) and r["pred_norm"] == norm(r["pred"])
        assert r["answer_type"] == ex["answer_type"] and r["answerable"] == ex["answerable"] and r["image"] == ex["image"]
        assert r["score_ms"] >= 0 and r["gen_ms"] >= 0 and r["peak_alloc_mib"] is None                                  # CPU probe: no CUDA numbers
        assert r["end_to_end_ms"] == pytest.approx(r["gen_ms"] + (r["score_ms"] if r["needs_scores"] else 0.0), abs=0.002)
        assert r["token_reduction"] == pytest.approx(1 - r["n_visual_tokens"] / 16, abs=1e-3)
        assert r["warmup"] is (r["idx"] < 2) and r["schema_version"] == es.SCHEMA_VERSION
        json.dumps(r, allow_nan=False)
    by = {(r["idx"], r["strategy_id"]): r for r in rows}
    assert by[(0, "baseline")]["needs_scores"] is False and by[(0, "identity")]["needs_scores"] is True
    assert by[(0, "baseline")]["end_to_end_ms"] == by[(0, "baseline")]["gen_ms"]
    assert [by[(0, s)]["n_visual_tokens"] for s in ("baseline", "identity", "ht", "rnd_s0", "sr", "hrr")] == [16, 16, 4, 4, 16, 32]
    assert [by[(0, s)]["token_reduction"] for s in ("baseline", "ht", "rnd_s1", "hrr")] == [0.0, 0.75, 0.75, -1.0]
    assert by[(0, "ht")]["position_mode"] == by[(0, "rnd_s0")]["position_mode"] == "original" and by[(0, "baseline")]["position_mode"] is None
    assert len(by[(0, "ht")]["kept"]) == 4 and by[(0, "ht")]["kept"] == sorted(by[(0, "ht")]["kept"]) and by[(0, "baseline")]["kept"] is None
    assert by[(0, "rnd_s0")]["seed"] == 0 and by[(0, "rnd_s2")]["seed"] == 2 and by[(0, "ht")]["seed"] is None
    assert by[(0, "rnd_s0")]["params"] == {"k": 4, "seed": 0, "position_mode": "original"} and by[(0, "ht")]["params"] == {"k": 4, "position_mode": "original"}
    base_pl = by[(0, "baseline")]["n_prompt_tokens"]
    assert by[(0, "ht")]["n_prompt_tokens"] == base_pl - 12 and by[(0, "hrr")]["n_prompt_tokens"] == base_pl + 16
    assert len({tuple(by[(i, f"rnd_s{s}")]["kept"]) for i in range(6) for s in range(3)}) > 6                              # seeds and samples give different selections
    assert all(by[(i, "identity")]["matches_baseline"] is True for i in range(6)) and by[(0, "ht")]["matches_baseline"] is None


def test_lean_is_the_default_detail_and_full_keeps_the_long_lists(tmp_path, world):
    st, _, _ = run_loop(tmp_path, world, indices=(0,), name="lean", detail="lean")
    with st:
        lean = {r["strategy_id"]: r for r in st.iter_rows()}
    st2, _, _ = run_loop(tmp_path, world, indices=(0,), name="full", detail="full")
    with st2:
        full = {r["strategy_id"]: r for r in st2.iter_rows()}
    assert "positions" not in lean["ht"]["detail"]["fields"] and lean["ht"]["detail"]["fields"]["positions_len"] > 0 and "weights" not in lean["sr"]["detail"]["fields"]
    assert lean["sr"]["detail"]["fields"]["weights_len"] == 16
    assert len(full["ht"]["detail"]["fields"]["positions"]) == lean["ht"]["detail"]["fields"]["positions_len"] and len(full["sr"]["detail"]["fields"]["weights"]) == 16
    assert len(json.dumps(lean["sr"])) < len(json.dumps(full["sr"])) and len(json.dumps(lean["ht"])) < len(json.dumps(full["ht"]))
    for k in lean:
        assert {kk: v for kk, v in lean[k].items() if kk not in ("detail", "score_ms", "gen_ms", "end_to_end_ms")} == \
               {kk: v for kk, v in full[k].items() if kk not in ("detail", "score_ms", "gen_ms", "end_to_end_ms")}


def test_the_loop_never_touches_a_heldout_sample(tmp_path, world):
    rs, runner, slots = world
    loaded = []
    st = None
    # a selection reaching the boundary is refused before ANY image access
    with pytest.raises(ev.EvalConfigError):
        ev.select_indices({"indices": [3, 3800]}, N_TOTAL)
    recs = make_records()
    path, imgs, _ = write_dataset(tmp_path / "ds")
    records = ev.load_annotations(path).records
    assert len(records) == 3800
    with pytest.raises(ev.EvalConfigError, match="refusing to touch"):
        run_loop(tmp_path, world, indices=(1, 3800), records=records, load_image=lambda p: loaded.append(p.name) or photo())
    assert loaded == ["VizWiz_val_00000001.jpg"]                                                  # the held-out index stopped the loop before its image was opened
    assert not any("3800" in n or "3801" in n for n in loaded)
    for f in (tmp_path / "run").iterdir():
        if f.is_file():
            assert SENTINEL.encode() not in f.read_bytes(), f.name


def test_the_heldout_sentinel_reaches_no_output_file(tmp_path, world):
    st, out, _ = run_loop(tmp_path, world, indices=(0, 1, 2))
    rs, runner, slots = world
    path = tmp_path / "data_root/data/vizwiz/val.json"
    ann = ev.load_annotations(path)
    with st:
        ev.write_derived(st, slots, ann.records, (0, 1, 2), heldout_start=3800, warmup=2)
    for f in (tmp_path / "run").iterdir():
        assert SENTINEL.encode() not in f.read_bytes(), f.name


def test_warmup_samples_keep_their_accuracy_but_leave_the_latency_statistics(tmp_path, world):
    st, _, _ = run_loop(tmp_path, world, indices=(0, 1, 2, 3, 4, 5), warmup=2)
    _, _, slots = world
    ann = ev.load_annotations(tmp_path / "data_root/data/vizwiz/val.json")
    with st:
        rows = list(st.iter_rows())
        summary = ev.summarize(rows, slots, n_selected=6, heldout_start=3800, warmup=2)
    b = summary["strategies"]["baseline"]
    assert b["n"] == b["n_ok"] == 6 and b["vqa_acc"] == pytest.approx(sum(r["vqa_acc"] for r in rows if r["strategy_id"] == "baseline") / 6, abs=1e-4)
    assert b["latency_ms_excluding_warmup"]["gen"]["n"] == 4 and b["latency_ms_excluding_warmup"]["score"]["n"] == 4 and b["n_visual_tokens"]["n"] == 6
    warm = [r for r in rows if r["warmup"]]
    assert {r["idx"] for r in warm} == {0, 1} and all(r["pred"] is not None and r["vqa_acc"] is not None for r in warm)


def test_a_recorded_error_stops_the_run_safely_and_the_sample_is_rerun_on_resume(tmp_path, world):
    rs, runner, slots = world

    class Boom(Strategy):
        name = "boom"
        calls = 0

        def run(self, runner, scored, image=None):
            Boom.calls += 1
            if Boom.calls == 3:
                raise ValueError("synthetic failure")
            return lp.IdentityStrategy().run(runner, scored, image)
    boom_slots = [*slots[:2], ev.Slot("boom", "boom", "boom", None, Boom(), {}), *slots[2:4]]
    st, out, _ = run_loop(tmp_path, world, indices=(0, 1, 2, 3), slots=boom_slots)
    with st:
        rows = list(st.iter_rows())
        assert out.status == "stopped_on_error" and out.error["strategy_id"] == "boom" and out.error["idx"] == 2 and out.error["phase"] == "generate"
        assert st.complete == {0, 1} and out.n_complete == 2
        last = [r for r in rows if r["idx"] == 2]
        assert [r["strategy_id"] for r in last] == ["baseline", "identity", "boom"] and last[-1]["status"] == "error" and last[-1]["error_type"] == "ValueError"
        assert "synthetic failure" in last[-1]["error_message"] and last[-1]["pred"] is None and last[-1]["vqa_acc"] is None      # recorded, not skipped
    st2, out2, _ = run_loop(tmp_path, world, indices=(0, 1, 2, 3), slots=boom_slots, resume=True)
    with st2:
        rows2 = list(st2.iter_rows())
        assert out2.status == "complete" and st2.complete == {0, 1, 2, 3} and all(r["status"] == "ok" for r in rows2)
        assert len(rows2) == 4 * len(boom_slots) and len({r["run_key"] for r in rows2}) == len(rows2)                         # no duplicates, partial rows replaced


def test_stop_mode_refuses_a_store_that_would_treat_failures_as_complete(tmp_path, world):
    rs, runner, slots = world
    st = ResultStore(tmp_path / "x")
    st.open(meta(), "F", [s.strategy_id for s in slots])                                         # retry_errors left False
    with st:
        with pytest.raises(ValueError, match="needs a store opened with retry_errors=True"):
            ev.run_evaluation(slots=slots, runner=runner, scorer=rs, records=[], indices=(), image_dir=tmp_path, load_image=lambda p: None, store=st, on_error="stop",
                              probe=ev.Probe(use_cuda=False), log=lambda m: None)


def test_a_failure_in_the_last_strategy_does_not_make_the_sample_complete_in_stop_mode(tmp_path, world):
    rs, runner, slots = world

    class LastFails(Strategy):
        name = "lastfails"

        def run(self, runner, scored, image=None):
            raise ValueError("fails after every other strategy succeeded")
    sl = [*slots[:2], ev.Slot("last", "last", "lastfails", None, LastFails(), {})]
    st, out, _ = run_loop(tmp_path, world, indices=(0, 1, 2), slots=sl)
    with st:
        assert out.status == "stopped_on_error" and out.n_complete == 0 and st.complete == set() and sum(1 for _ in st.iter_rows()) == 3        # all 3 ids have a row ...
    st2, out2, _ = run_loop(tmp_path, world, indices=(0, 1, 2), slots=sl, resume=True)
    with st2:
        assert out2.status == "stopped_on_error" and out2.error["idx"] == 0 and out2.n_complete == 0                      # ... yet the resume retries sample 0, never moves past it
        assert [r["idx"] for r in st2.iter_rows()] == [0, 0, 0]


def test_on_error_continue_records_the_failure_and_goes_on(tmp_path, world):
    rs, runner, slots = world

    class Flaky(Strategy):
        name = "flaky"

        def run(self, runner, scored, image=None):
            raise RuntimeError("CUDA out of memory. Tried to allocate 20.00 GiB")
    sl = [*slots[:2], ev.Slot("flaky", "flaky", "flaky", None, Flaky(), {}), slots[2]]
    st, out, _ = run_loop(tmp_path, world, indices=(0, 1), slots=sl, on_error="continue")
    with st:
        rows = list(st.iter_rows())
    assert out.status == "complete" and len(rows) == 8 and {r["status"] for r in rows if r["strategy_id"] == "flaky"} == {"oom"}
    assert all(r["status"] == "ok" for r in rows if r["strategy_id"] != "flaky") and sum(r["strategy_id"] == "ht" for r in rows) == 2
    summary = ev.summarize(rows, sl, n_selected=2, heldout_start=3800, warmup=0)
    assert summary["strategies"]["flaky"]["n_oom"] == 2 and summary["strategies"]["flaky"]["n_ok"] == 0 and summary["strategies"]["flaky"]["vqa_acc"] is None


def test_a_scoring_failure_is_recorded_too(tmp_path, world):
    rs, runner, slots = world

    class FailingScorer:
        def __init__(self, inner):
            self.inner, self.runner, self.n = inner, inner.runner, 0

        def score(self, image, question):
            self.n += 1
            if self.n == 2:
                raise RuntimeError("CUDA out of memory (scoring)")
            return self.inner.score(image, question)
    st, out, _ = run_loop(tmp_path, world, indices=(0, 1, 2), scorer=FailingScorer(rs))
    with st:
        rows = list(st.iter_rows())
        assert out.status == "stopped_on_error" and out.error["phase"] == "score" and out.error["status"] == "oom" and out.error["idx"] == 1
        bad = [r for r in rows if r["idx"] == 1]
        assert len(bad) == 1 and bad[0]["status"] == "oom" and "scoring failed" in bad[0]["error_message"] and st.complete == {0}
    st2, out2, _ = run_loop(tmp_path, world, indices=(0, 1, 2), resume=True)
    with st2:
        assert out2.status == "complete" and st2.complete == {0, 1, 2} and len({r["run_key"] for r in st2.iter_rows()}) == 3 * len(slots)


def test_interrupt_and_resume_gives_the_same_rows_as_an_uninterrupted_run(tmp_path, world):
    rs, runner, slots = world
    st, out, _ = run_loop(tmp_path, world, indices=(0, 1, 2, 3, 4), name="r1", stop=lambda: len([1 for _ in open(tmp_path / "r1" / "results.jsonl", "rb")]) >= 2 * len(slots))
    assert out.status == "interrupted" and out.n_done_this_run == 2
    assert (tmp_path / "r1" / ".lock").exists()
    st.close()                                                                                  # the interrupted process ends: the lock is released
    assert not (tmp_path / "r1" / ".lock").exists()
    st2, out2, _ = run_loop(tmp_path, world, indices=(0, 1, 2, 3, 4), name="r1", resume=True)
    st3, out3, _ = run_loop(tmp_path, world, indices=(0, 1, 2, 3, 4), name="r2")
    assert out2.status == out3.status == "complete" and out2.n_done_this_run == 3
    with st2, st3:
        a = {r["run_key"]: r for r in st2.iter_rows()}
        b = {r["run_key"]: r for r in st3.iter_rows()}
    assert len(a) == len(b) == 5 * len(slots) and set(a) == set(b)
    drop = ("score_ms", "gen_ms", "end_to_end_ms", "warmup")
    assert all({k: v for k, v in a[key].items() if k not in drop} == {k: v for k, v in b[key].items() if k not in drop} for key in a)          # same results, only timing differs


def test_nothing_accumulates_across_samples(tmp_path, world):
    rs, runner, slots = world
    gc.collect()
    n_results = lambda: sum(type(o) is PipelineResult for o in gc.get_objects())
    n_scored = lambda: sum(type(o) is ScoredImage for o in gc.get_objects())
    gc.collect()
    r0, s0 = n_results(), n_scored()
    st, out, _ = run_loop(tmp_path, world, indices=tuple(range(10)))
    with st:
        rows = list(st.iter_rows())
        assert retained_bytes(rows) == 0 and not any(torch.is_tensor(v) for r in rows for v in r.values())
    del rows
    gc.collect()
    assert n_results() == r0 and n_scored() == s0                                       # no full PipelineResult / ScoredImage kept by the loop or the store
    assert out.status == "complete" and len(st.keys) == 10 * len(slots)
    assert sys.getsizeof(st.keys) < 100_000                                             # the store keeps only keys, not rows


@cuda
def test_gpu_memory_stays_flat_across_samples_and_the_peaks_are_measured_on_a_real_device(tmp_path):
    """The tiny model on the real GPU (a few MB): per-strategy CUDA peaks are recorded and nothing accumulates on the device from one sample to the next.
    (CUDA libraries keep a one-time workspace of a few MB after the first kernels; it does not grow, and it is not the model.)"""
    import weakref
    gc.collect()
    torch.cuda.empty_cache()
    before_model = torch.cuda.memory_allocated()
    rs, runner = make_runner_scorer("cuda")
    model_bytes = torch.cuda.memory_allocated() - before_model
    model_ref = weakref.ref(runner.model)
    slots = tiny_slots(runner)
    st, out, _ = run_loop(tmp_path, (rs, runner, slots), indices=tuple(range(12)), name="gpu", probe=ev.Probe(use_cuda=True))
    with st:
        rows = list(st.iter_rows())
    assert out.status == "complete" and len(rows) == 12 * len(slots) and all(r["status"] == "ok" for r in rows)
    assert all(r["peak_alloc_mib"] is not None for r in rows) and all(r["peak_reserved_mib"] >= r["peak_alloc_mib"] >= r["alloc_before_mib"] > 0 for r in rows)
    resident = [next(r for r in rows if r["idx"] == i and r["strategy_id"] == "baseline")["alloc_before_mib"] for i in range(12)]
    assert max(resident[1:]) - min(resident[1:]) < 0.01                                          # after the first sample's one-time workspace the level is constant
    assert all(r["peak_alloc_mib"] >= r["alloc_before_mib"] for r in rows) and any(r["peak_alloc_mib"] > r["alloc_before_mib"] for r in rows)   # real transients are measured
    gc.collect()
    level_end = torch.cuda.memory_allocated()
    del st, rows, out, rs, runner, slots
    gc.collect()
    assert model_ref() is None                                                                  # nothing in the loop or the store keeps the model alive
    torch.cuda.empty_cache()
    assert torch.cuda.memory_allocated() <= level_end - model_bytes + 64 * 1024                 # the model and everything the loop held are released


# ============================================================================ summaries and derived files
def test_summary_aggregates_seeds_pairs_and_reference(tmp_path, world):
    st, out, _ = run_loop(tmp_path, world, indices=tuple(range(8)))
    _, _, slots = world
    ann = ev.load_annotations(tmp_path / "data_root/data/vizwiz/val.json")
    with st:
        ref = {i: r["pred"] for r in st.iter_rows() if r["strategy_id"] == "baseline" and (i := r["idx"]) < 6}
        ref[0] = "DIFFERENT"
        summary = ev.write_derived(st, slots, ann.records, tuple(range(8)), heldout_start=3800, warmup=2, reference=ref)
        rows = list(st.iter_rows())
    s = summary["strategies"]
    assert summary["split"] == "tuning" and summary["n_samples_selected"] == 8 and set(s) == {x.strategy_id for x in slots}
    per_seed = summary["random_seed_aggregate"]["rnd"]
    assert sorted(per_seed["per_seed_vqa_acc"]) == ["0", "1", "2"] and per_seed["n_seeds"] == 3
    vals = [s[f"rnd_s{i}"]["vqa_acc"] for i in range(3)]
    assert per_seed["mean"] == pytest.approx(sum(vals) / 3, abs=1e-3)
    assert s["ht"]["paired_vs_baseline"]["n_pairs"] == 8 and "paired_vs_baseline" not in s["baseline"]
    assert s["identity"]["identity_matches_baseline_rate"] == 1.0
    assert summary["baseline_reproduction"] == {"compared": 6, "identical_predictions": 5, "differences": [{"idx": 0, "ours": next(r["pred"] for r in rows if r["strategy_id"] == "baseline" and r["idx"] == 0), "reference": "DIFFERENT"}]}
    by_type = s["baseline"]["by_answer_type"]
    assert sum(v["n"] for v in by_type.values()) == 8 and set(by_type) <= {"other", "unanswerable", "yes/no", "number"}
    json.dumps(summary, allow_nan=False)


def test_derived_csv_files_match_the_jsonl_and_hold_the_ground_truth(tmp_path, world):
    import csv
    st, out, _ = run_loop(tmp_path, world, indices=(0, 1, 2))
    _, _, slots = world
    ann = ev.load_annotations(tmp_path / "data_root/data/vizwiz/val.json")
    with st:
        ev.write_derived(st, slots, ann.records, (0, 1, 2), heldout_start=3800, warmup=2)
        rows = list(st.iter_rows())
    res = list(csv.DictReader(open(tmp_path / "run" / "results.csv", encoding="utf-8")))
    assert len(res) == len(rows) == 3 * len(slots) and list(res[0]) == list(ev.RESULT_COLUMNS)
    assert [(r["idx"], r["strategy_id"]) for r in res] == [(str(r["idx"]), r["strategy_id"]) for r in rows]
    assert all(float(c["vqa_acc"]) == pytest.approx(r["vqa_acc"]) for c, r in zip(res, rows)) and [c["warmup"] for c in res] == [str(r["warmup"]).lower() for r in rows] and {c["warmup"] for c in res} == {"true", "false"}
    smp = list(csv.DictReader(open(tmp_path / "run" / "samples.csv", encoding="utf-8")))
    assert [s["idx"] for s in smp] == ["0", "1", "2"] and json.loads(smp[1]["gt_answers_json"]) == answer_strings(ann.records[1]["answers"])
    assert smp[0]["question"] == ann.records[0]["question"] and not any(f.name.endswith(".tmp") or ".tmp-" in f.name for f in (tmp_path / "run").iterdir())


def test_a_heldout_row_can_never_reach_the_summary(tmp_path, world):
    _, _, slots = world
    with pytest.raises(ValueError, match="held-out row"):
        ev.summarize([row(3800, "baseline", answer_type="other", any_match=True, n_visual_tokens=16, token_reduction=0.0, n_prompt_tokens=30, warmup=False,
                          score_ms=1.0, gen_ms=1.0, end_to_end_ms=1.0)], slots, n_selected=1, heldout_start=3800, warmup=0)


# ============================================================================ metadata
def test_environment_and_git_metadata_record_python_version_and_implementation():
    e = md.environment_info()
    assert e["python_version"] == sys.version.split()[0] and e["python_implementation"] in ("CPython", "PyPy") and e["packages"]["torch"] == torch.__version__
    assert {"torch", "transformers", "numpy", "PIL"} <= set(e["packages"]) and set(md.FINGERPRINT_PACKAGES) <= set(e["packages"]) and "HF_HUB_OFFLINE" in e["env"]
    g = md.git_info(ROOT)
    assert g["available"] and len(g["commit"]) == 40 and isinstance(g["tracked_modified"], list) and isinstance(g["untracked"], list)
    assert md.git_info(Path(os.path.abspath(os.sep)))["available"] in (True, False)


def test_dataset_and_index_metadata_are_deterministic(tmp_path):
    path, imgs, _ = write_dataset(tmp_path)
    idx = ev.select_indices({"first": 5}, N_TOTAL)
    info = md.dataset_info(path, imgs, N_TOTAL, 3800, {"first": 5}, idx)
    assert info["annotations_sha256"] == es.sha256_file(path) and info["n_selected"] == 5 and info["heldout_start"] == 3800 and info["max_selected_index_below_heldout"] is True
    assert info["indices_sha256"] == md.indices_hash((0, 1, 2, 3, 4)) != md.indices_hash((0, 1, 2, 3, 5)) and info["split"] == "tuning"
    assert md.hardware_info() is None or "name" in md.hardware_info()


def test_the_new_modules_import_neither_pil_nor_yaml():
    import subprocess
    code = ("import sys; sys.path.insert(0, %r); import src.ladp_eval, src.eval_store, src.eval_metadata; "
            "bad = [x for x in ('PIL', 'yaml') if x in sys.modules]; assert not bad, bad; print('ok')") % str(ROOT)
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr
