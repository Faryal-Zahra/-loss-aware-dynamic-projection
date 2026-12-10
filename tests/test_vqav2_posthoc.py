"""CPU tests: the S_clearclip score map for the existing SR and HRR strategies (post-hoc VQAv2 evaluation).  Synthetic tensors; no data, no model."""
import dataclasses
import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import ladp_eval as ev  # noqa: E402
from src import ladp_pipeline as lp  # noqa: E402
from src.hrr_reencoding import HighResReencoder  # noqa: E402
from src.score_engine import PatchScores  # noqa: E402
from src.score_integration import ScoredImage  # noqa: E402
from src.sr_reweighting import SoftReweighter  # noqa: E402
from vqav2 import posthoc  # noqa: E402

_spec = importlib.util.spec_from_file_location("run_vqav2_eval", ROOT / "scripts" / "run_vqav2_eval.py")
cli = importlib.util.module_from_spec(_spec)
sys.modules["run_vqav2_eval"] = cli
_spec.loader.exec_module(cli)

N = 576


def scored(S, Sx):
    z = torch.zeros(N)
    sc = PatchScores(L=z, R=z, L_bar=z, R_bar=z, S=S, meta={}, extra={"S_clearclip": Sx})
    return ScoredImage(E=torch.zeros(N, 2), T=torch.arange(N * 3, dtype=torch.float32).reshape(N, 3), X=torch.zeros(N, 2), scores=sc, prepared_ref=lambda: "prompt")


class Recorder(lp.Strategy):
    name = lp.SR

    def run(self, runner, scored, image=None):
        self.seen = scored
        return "ran"

    def describe(self):
        return {"gamma": 0.5}


def test_the_wrapper_hands_the_inner_strategy_the_chosen_map_and_nothing_else_changes():
    S, Sx = torch.rand(N), torch.rand(N)
    s = scored(S, Sx)
    inner = Recorder()
    w = posthoc.ScoreMapStrategy(inner, "S_clearclip")
    assert w.run(None, s, "img") == "ran" and w.name == lp.SR and w.describe() == {"gamma": 0.5, "score_map": "S_clearclip"}
    assert torch.equal(inner.seen.scores.S, Sx) and torch.equal(s.scores.S, S)            # a copy: the original is untouched
    assert inner.seen.T is s.T and inner.seen.prepared_ref is s.prepared_ref and torch.equal(inner.seen.scores.L, s.scores.L)


def test_the_wrapper_refuses_what_it_cannot_do():
    s = scored(torch.rand(N), torch.rand(N))
    with pytest.raises(KeyError):
        posthoc.swap_scores(dataclasses.replace(s, scores=dataclasses.replace(s.scores, extra={})), "S_clearclip")
    with pytest.raises(ValueError):
        posthoc.swap_scores(dataclasses.replace(s, scores=dataclasses.replace(s.scores, extra={"S_clearclip": torch.rand(5)})), "S_clearclip")
    ht = lp.HTStrategy()
    with pytest.raises(ValueError):
        posthoc.ScoreMapStrategy(ht, "S_clearclip")                                      # HT has its own ht_map entries
    with pytest.raises(ValueError):
        posthoc.ScoreMapStrategy(Recorder(), "L")                                        # only S_<variant>


def test_existing_sr_and_hrr_react_to_the_swapped_map_only():
    S = torch.rand(N)
    Sx = torch.zeros(N)
    Sx.view(24, 24)[3:15, 5:17] = 1.0                                                    # one clear 12x12 window of high score
    swapped = posthoc.swap_scores(scored(S, Sx), "S_clearclip")
    sr = SoftReweighter.from_config({"strategy": {"name": "soft_reweight", "sr": {"form": "amplify", "gamma": 0.5}}})
    _, w, _ = sr.reweight(swapped.T, swapped.scores.S)
    assert torch.allclose(w[Sx == 1], torch.tensor(1.5)) and torch.allclose(w[Sx == 0], torch.tensor(1.0))      # w = 1 + gamma * S_clearclip
    hrr = HighResReencoder()
    win = hrr.select(swapped.scores)[0]
    assert (win.row, win.col) == (3, 5)
    own = hrr.select(scored(S, Sx).scores)[0]                                            # the unswapped scores choose by S: the window differs
    assert (own.row, own.col) != (3, 5)


def test_apply_score_map_wraps_only_sr_and_hrr_and_needs_one():
    shim = types.SimpleNamespace(model=types.SimpleNamespace(config=types.SimpleNamespace(vision_config=types.SimpleNamespace(image_size=336, patch_size=14))))
    v, cfg = cli.parse_config(ROOT / "configs" / "vqav2" / "posthoc_sr_hrr.yaml")
    slots = cli._slots(cfg, shim, v)
    assert [s.kind for s in slots] == [lp.SR, lp.HRR] and all(isinstance(s.strategy, posthoc.ScoreMapStrategy) for s in slots)
    assert all(s.spec["score_map"] == "S_clearclip" for s in slots)
    assert slots[0].spec["gamma"] == 0.5 and slots[0].spec["form"] == "amplify"
    assert (slots[1].spec["n_crops"], slots[1].spec["side"], slots[1].spec["region"], slots[1].spec["margin"]) == (1, 12, "densest", 0)
    only_baseline = ev.build_slots(ev.parse_eval_config({"evaluation": {"name": "x", "samples": {"first": 1}, "strategies": [{"id": "b", "name": "baseline"}]}}).entries, shim)
    with pytest.raises(ValueError):
        posthoc.apply_score_map(only_baseline, "S_clearclip")


@pytest.mark.parametrize("name, split, select", [("posthoc_sr_hrr", "final", "all"), ("posthoc_sr_hrr_dev20", "dev", {"images": 20})])
def test_the_posthoc_configs_parse_and_the_existing_configs_still_do(name, split, select):
    v, _ = cli.parse_config(ROOT / "configs" / "vqav2" / f"{name}.yaml")
    assert (v["split"], v["select"], v["score_map"]) == (split, select, "S_clearclip")
    for old in ("smoke20", "dev", "final"):
        assert "score_map" not in cli.parse_config(ROOT / "configs" / "vqav2" / f"{old}.yaml")[0]


def test_a_misspelt_vqav2_key_is_still_refused(tmp_path):
    raw = yaml.safe_load((ROOT / "configs" / "vqav2" / "posthoc_sr_hrr.yaml").read_text(encoding="utf-8"))
    raw["vqav2"]["scoremap"] = "S_clearclip"
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ev.EvalConfigError):
        cli.parse_config(p)
