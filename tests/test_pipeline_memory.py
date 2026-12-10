"""
Tests for src/pipeline_results.py (Stage 2A): memory management and serialisation of ``PipelineResult``.

Everything runs on the CPU with the REAL LlavaRunner, RunnerScorer and the merged strategies on the tiny random LLaVA (16 patches
per image).  Verified here:

* ``slim_result`` keeps no large tensor for any strategy (SR / HRR ``tokens``, ``features`` and ``logits`` are dropped and named in
  ``DetailSummary.dropped``) and keeps everything an evaluation or a debugging session needs;
* the slim result owns its storage (no view of a larger buffer), the input is never modified, slimming is idempotent;
* the dropped tensors really are freed (weak references) and a loop of slimmed results stays small;
* ``result_to_record`` is JSON-safe (also for +-inf / nan) and identical for a full and a slim result;
* an unsupported ``detail`` type, or a tensor / object inside ``info`` or ``params``, is refused with a clear ``TypeError``;
* ``LadpPipeline`` and ``PipelineResult`` are unchanged.

No GPU, no data, no checkpoint and no held-out split is used; nothing is trained or downloaded.
"""

import copy
import dataclasses
import gc
import json
import sys
import weakref
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import BatchFeature, CLIPImageProcessor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import src.ladp_pipeline as lp  # noqa: E402
from src.hrr_reencoding import HighResReencoder, HRRResult  # noqa: E402
from src.ht_selection import HardTokenSelector  # noqa: E402
from src.ladp_pipeline import (BaselineStrategy, HRRStrategy, HTStrategy, IdentityStrategy, LadpPipeline,  # noqa: E402
                               PipelineResult, SRStrategy)
from src.llava_runner import GenerationResult, LlavaRunner  # noqa: E402
from src.loss_estimator import LossEstimator, NormStats, ReconstructionNet  # noqa: E402
from src.pipeline_results import DetailSummary, result_to_record, retained_bytes, slim_detail, slim_result  # noqa: E402
from src.positioned_generation import PositionedResult  # noqa: E402
from src.relevance_scorer import CLIPRelevanceScorer  # noqa: E402
from src.score_engine import ScoreEngine  # noqa: E402
from src.score_integration import RunnerScorer  # noqa: E402
from src.sr_reweighting import SoftReweighter, SRResult  # noqa: E402
from _tiny_llava import N_PATCHES, tiny_inputs, tiny_llava  # noqa: E402

DV, DT, D = 32, 48, 16
GEN = {"max_new_tokens": 6, "do_sample": False}
SIZE_PX = 56
TINY_BUDGETS = (4, 6, 8, 10, 12)
NAMES = ["baseline", "identity", "ht", "ht-compact", "sr-amplify", "sr-attenuate", "hrr-1", "hrr-2"]


# ============================================================================ fixtures
class TinyProcessor:
    def __init__(self):
        self.image_processor = CLIPImageProcessor(size={"shortest_edge": SIZE_PX}, crop_size={"height": SIZE_PX, "width": SIZE_PX}, resample=3)

    def __call__(self, images, text, return_tensors):
        pv = self.image_processor(images=images, return_tensors="pt")["pixel_values"]
        ids, _ = tiny_inputs(seed=1 + sum(map(ord, text)) % 97)
        return BatchFeature({"input_ids": ids, "attention_mask": torch.ones_like(ids), "pixel_values": pv})

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(int(i)) for i in ids)


class _Text:
    def __call__(self, q):
        return torch.randn(D, generator=torch.Generator().manual_seed(sum(map(ord, q))))


def make():
    torch.manual_seed(0)
    net = ReconstructionNet(d_in=DT, d_out=DV, hidden_dim=8, depth="mlp2", dropout=0.1).eval()
    g = torch.Generator().manual_seed(5)
    ns = NormStats(E_mean=torch.randn(DV, generator=g), E_std=torch.rand(DV, generator=g) + 0.5,
                   T_mean=torch.randn(DT, generator=g), T_std=torch.rand(DT, generator=g) + 0.5, L_p5=0.4, L_p95=2.5)
    torch.manual_seed(1)
    clip = CLIPRelevanceScorer.from_components(torch.nn.LayerNorm(DV), torch.randn(DV, D), encode_text=_Text())
    runner = LlavaRunner(tiny_llava(), TinyProcessor(), generation=dict(GEN))
    return RunnerScorer(runner, ScoreEngine(LossEstimator(net, ns), clip)), runner


def photo(seed=0, w=120, h=90):
    return Image.fromarray(np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8))


def strategy(name, runner):
    return {"baseline": lambda: BaselineStrategy(), "identity": lambda: IdentityStrategy(),
            "ht": lambda: HTStrategy(HardTokenSelector(4, budgets=TINY_BUDGETS)),
            "ht-compact": lambda: HTStrategy(HardTokenSelector(4, budgets=TINY_BUDGETS), "compact"),
            "sr-amplify": lambda: SRStrategy(SoftReweighter(form="amplify", gamma=0.6)),
            "sr-attenuate": lambda: SRStrategy(SoftReweighter(form="attenuate", w_min=0.7, renorm_mean_norm=True)),
            "hrr-1": lambda: HRRStrategy(HighResReencoder.for_runner(runner, side=2)),
            "hrr-2": lambda: HRRStrategy(HighResReencoder.for_runner(runner, side=2, n_crops=2))}[name]()


@pytest.fixture(scope="module")
def world():
    rs, runner = make()
    img = photo(41)
    scored = rs.score(img, "q")
    results = {n: LadpPipeline(runner, rs, strategy(n, runner)).run_scored(scored, img) for n in NAMES}
    return rs, runner, img, scored, results


def tensors_of(obj):
    """Every tensor reachable from ``obj``: a list of (path, tensor)."""
    out, seen = [], set()

    def walk(o, path):
        if id(o) in seen:
            return
        seen.add(id(o))
        if torch.is_tensor(o):
            out.append((path, o))
        elif dataclasses.is_dataclass(o) and not isinstance(o, type):
            for f in dataclasses.fields(o):
                walk(getattr(o, f.name), f"{path}.{f.name}")
        elif isinstance(o, dict):
            for k, v in o.items():
                walk(v, f"{path}[{k!r}]")
        elif isinstance(o, (list, tuple)):
            for i, v in enumerate(o):
                walk(v, f"{path}[{i}]")
    walk(obj, "result")
    return out


def tensor_bytes(t):
    return t.numel() * t.element_size()


# ============================================================================ slimming drops the large tensors
@pytest.mark.parametrize("name", NAMES)
def test_a_slim_result_holds_no_large_tensor(world, name):
    _, _, _, _, results = world
    full, slim = results[name], slim_result(results[name])
    ts = tensors_of(slim)
    assert ts and all(t.dim() == 1 and t.device.type == "cpu" for _, t in ts), [(p, tuple(t.shape)) for p, t in ts]   # ids / indices / weights only: no (N, d) tensor
    assert retained_bytes(slim) <= retained_bytes(full)
    if name.startswith(("sr", "hrr")):
        big = tensor_bytes(full.detail.tokens)
        assert big >= 3072 and retained_bytes(full) - retained_bytes(slim) >= big          # the whole token tensor is gone
        assert "tokens" in slim.detail.dropped
    assert retained_bytes(slim) < 1024                                                     # a few hundred bytes on the tiny model


def test_features_and_logits_are_dropped_but_named(world):
    _, runner, _, _, results = world
    gen = runner.generate_baseline(capture_features=True)
    assert gen.features is not None
    base = dataclasses.replace(results["baseline"], detail=gen)
    s = slim_result(base)
    assert s.detail.dropped == ("features",) and retained_bytes(s) < 1024 < retained_bytes(base)
    ht = results["ht"]
    with_logits = dataclasses.replace(ht, detail=dataclasses.replace(ht.detail, logits=[torch.zeros(64) for _ in range(3)]))
    s2 = slim_result(with_logits)
    assert s2.detail.dropped == ("logits",) and retained_bytes(s2) < retained_bytes(with_logits)
    assert slim_result(ht).detail.dropped == ()                                            # nothing was dropped, nothing is claimed


# ============================================================================ everything relevant is kept
@pytest.mark.parametrize("name", NAMES)
def test_the_pipeline_result_fields_are_preserved(world, name):
    _, _, _, _, results = world
    full, s = results[name], slim_result(results[name])
    assert (s.strategy, s.answer, s.n_visual_tokens, s.position_mode) == (full.strategy, full.answer, full.n_visual_tokens, full.position_mode)
    assert s.params == full.params and torch.equal(s.token_ids, full.token_ids) and s.token_ids.dtype == full.token_ids.dtype
    assert (s.kept is None) == (full.kept is None) and (full.kept is None or torch.equal(s.kept, full.kept))


def test_positioned_details_are_preserved(world):
    _, _, _, _, results = world
    for name in ("ht", "ht-compact"):
        d, f = slim_result(results[name]).detail, results[name].detail
        assert d.kind == "PositionedResult"
        assert {k: d.fields[k] for k in ("first_new_position", "position_mode", "n_prompt_tokens", "n_kept", "stop_reason")} == \
               {"first_new_position": f.first_new_position, "position_mode": f.position_mode, "n_prompt_tokens": f.n_prompt_tokens,
                "n_kept": f.n_kept, "stop_reason": f.stop_reason}
        assert d.fields["positions"].dtype == torch.int32 and d.fields["positions"].tolist() == f.positions.tolist()


def test_sr_details_are_preserved(world):
    _, _, _, _, results = world
    for name in ("sr-amplify", "sr-attenuate"):
        d, f = slim_result(results[name]).detail, results[name].detail
        assert d.kind == "SRResult" and d.dropped == ("tokens",)
        assert {k: d.fields[k] for k in ("form", "gamma", "w_min", "renorm_mean_norm", "n_tokens", "n_patches")} == \
               {"form": f.form, "gamma": f.gamma, "w_min": f.w_min, "renorm_mean_norm": f.renorm_mean_norm, "n_tokens": f.n_tokens, "n_patches": f.n_patches}
        assert d.fields["info"] == f.info and torch.equal(d.fields["weights"], f.weights) and d.fields["weights"].dtype == f.weights.dtype


def test_hrr_details_are_preserved(world):
    _, _, _, _, results = world
    for name, n in (("hrr-1", 1), ("hrr-2", 2)):
        d, f = slim_result(results[name]).detail, results[name].detail
        assert d.kind == "HRRResult" and d.dropped == ("tokens",) and d.fields["n_crops"] == f.n_crops == n == len(d.fields["crops"])
        assert (d.fields["n_base"], d.fields["n_extra"], d.fields["region"]) == (f.n_base, f.n_extra, f.region)
        assert d.fields["info"] == {k: (list(v) if isinstance(v, tuple) else v) for k, v in f.info.items()}
        for sc, c in zip(d.fields["crops"], f.crops):
            assert sc["window"] == dataclasses.asdict(c.window) and sc["box"] == list(c.box) and sc["zoom"] == c.zoom and sc["source_gain"] == c.source_gain


def test_baseline_and_identity_keep_their_plain_details(world):
    _, _, _, _, results = world
    for name in ("baseline", "identity"):
        d = slim_result(results[name]).detail
        assert d == DetailSummary("GenerationResult", {}, ())


# ============================================================================ the slim result owns its storage; the input is untouched
@pytest.mark.parametrize("name", NAMES)
def test_slim_tensors_have_a_storage_of_their_own_and_share_nothing_with_the_original(world, name):
    _, _, _, _, results = world
    full = results[name]
    full_ptrs = {t.untyped_storage().data_ptr() for _, t in tensors_of(full)}
    for path, t in tensors_of(slim_result(full)):
        assert t.untyped_storage().nbytes() == tensor_bytes(t), path                      # a tight copy, not a view of a bigger buffer
        assert t.untyped_storage().data_ptr() not in full_ptrs, path


def test_a_token_id_view_into_a_larger_buffer_is_copied_out():
    buf = torch.arange(100)
    r = PipelineResult("baseline", {}, "x", buf[90:], 16, None, None, GenerationResult(buf[90:], "x"))
    assert r.token_ids.untyped_storage().nbytes() == 800
    s = slim_result(r)
    assert s.token_ids.untyped_storage().nbytes() == 80 and retained_bytes(s) == 80 and retained_bytes(r) == 800
    buf[95] = -1
    assert s.token_ids.tolist() == list(range(90, 100))                                   # later writes to the big buffer do not reach it


def test_mutating_the_original_does_not_change_the_slim_result_and_vice_versa(world):
    rs, runner, img, scored, _ = world
    full = LadpPipeline(runner, rs, strategy("sr-amplify", runner)).run_scored(scored, img)
    s = slim_result(full)
    ids0, w0, params0 = s.token_ids.clone(), s.detail.fields["weights"].clone(), copy.deepcopy(s.params)
    full.token_ids.add_(1)
    full.detail.weights.mul_(0)
    full.params["gamma"] = -1.0
    full.detail.info["weight_max"] = -1.0
    assert torch.equal(s.token_ids, ids0) and torch.equal(s.detail.fields["weights"], w0) and s.params == params0
    assert s.detail.fields["info"]["weight_max"] != -1.0
    s.params["gamma"] = 99.0
    s.detail.fields["info"]["weight_max"] = 99.0
    assert full.params["gamma"] == -1.0 and full.detail.info["weight_max"] == -1.0       # the original was not aliased either way


@pytest.mark.parametrize("name", NAMES)
def test_the_original_result_is_not_modified_by_slimming(world, name):
    _, _, _, _, results = world
    full = results[name]
    before = {f.name: getattr(full, f.name) for f in dataclasses.fields(full)}
    snap = copy.deepcopy(full)
    slim_result(full)
    result_to_record(full)
    for f in dataclasses.fields(full):
        assert getattr(full, f.name) is before[f.name], f.name                             # the very same objects
    assert result_to_record(full) == result_to_record(snap)
    assert all(torch.equal(a, b) for (_, a), (_, b) in zip(tensors_of(full), tensors_of(snap)))
    if name.startswith(("sr", "hrr")):
        assert full.detail.tokens.dim() == 2                                               # the big tensor is still there in the original


@pytest.mark.parametrize("name", NAMES)
def test_slimming_a_slim_result_gives_an_equal_independent_copy(world, name):
    _, _, _, _, results = world
    s1 = slim_result(results[name])
    s2 = slim_result(s1)
    assert s2 is not s1 and result_to_record(s2) == result_to_record(s1) and s2.detail == s1.detail
    assert s2.detail.dropped == s1.detail.dropped and torch.equal(s2.token_ids, s1.token_ids)
    ptrs = {t.untyped_storage().data_ptr() for _, t in tensors_of(s1)}
    assert all(t.untyped_storage().data_ptr() not in ptrs for _, t in tensors_of(s2))


# ============================================================================ the big tensors are really freed
@pytest.mark.parametrize("name", ["sr-amplify", "sr-attenuate", "hrr-1", "hrr-2"])
def test_the_dropped_tokens_are_freed_once_only_the_slim_result_is_kept(world, name):
    rs, runner, img, scored, _ = world
    full = LadpPipeline(runner, rs, strategy(name, runner)).run_scored(scored, img)
    tokens_ref, detail_ref = weakref.ref(full.detail.tokens), weakref.ref(full.detail)
    slim = slim_result(full)
    del full
    gc.collect()
    assert tokens_ref() is None and detail_ref() is None
    assert slim.detail.dropped == ("tokens",) and retained_bytes(slim) < 1024


@pytest.mark.parametrize("name", ["sr-amplify", "hrr-1", "hrr-2"])
def test_a_loop_of_slim_results_stays_small_while_full_results_would_not(world, name):
    rs, runner, img, scored, _ = world
    pipe = LadpPipeline(runner, rs, strategy(name, runner))
    slims, fulls, refs = [], [], []
    for _ in range(12):
        r = pipe.run_scored(scored, img)
        refs.append(weakref.ref(r.detail.tokens))
        fulls.append(copy.copy(r))                                                         # what a loop that kept everything would hold
        slims.append(slim_result(r))
        del r
    full_total, slim_total = retained_bytes(fulls), retained_bytes(slims)
    assert slim_total * 10 < full_total
    assert slim_total == 12 * retained_bytes(slims[0])                                     # flat: the same small amount per sample
    del fulls
    gc.collect()
    assert all(w() is None for w in refs)                                                  # nothing else kept a token tensor alive


# ============================================================================ records
@pytest.mark.parametrize("name", NAMES)
def test_the_record_is_json_safe_and_identical_for_full_and_slim_results(world, name):
    _, _, _, _, results = world
    full = results[name]
    rec_full, rec_slim = result_to_record(full), result_to_record(slim_result(full))
    assert rec_full == rec_slim
    text = json.dumps(rec_full, allow_nan=False)
    assert json.loads(text) == rec_full
    assert set(rec_full) == {"strategy", "params", "answer", "token_ids", "n_visual_tokens", "position_mode", "kept", "detail"}
    assert rec_full["token_ids"] == full.token_ids.tolist() and rec_full["detail"]["kind"] == type(full.detail).__name__


def test_the_record_names_what_was_dropped(world):
    _, runner, _, _, results = world
    expect = {"baseline": [], "identity": [], "ht": [], "ht-compact": [], "sr-amplify": ["tokens"], "sr-attenuate": ["tokens"],
              "hrr-1": ["tokens"], "hrr-2": ["tokens"]}
    for name, dropped in expect.items():
        assert result_to_record(results[name])["detail"]["dropped"] == dropped, name
    with_features = dataclasses.replace(results["baseline"], detail=runner.generate_baseline(capture_features=True))
    assert result_to_record(with_features)["detail"]["dropped"] == ["features"]
    ht = results["ht"]
    with_logits = dataclasses.replace(ht, detail=dataclasses.replace(ht.detail, logits=[torch.zeros(64)]))
    assert result_to_record(with_logits)["detail"]["dropped"] == ["logits"]


def test_non_finite_floats_are_written_as_strings(world):
    _, _, _, _, results = world
    full = results["hrr-1"]
    crop = full.detail.crops[0]
    win = dataclasses.replace(crop.window, mass=float("inf"))
    detail = dataclasses.replace(full.detail, crops=[dataclasses.replace(crop, window=win)],
                                 info={**full.detail.info, "x": float("nan"), "y": float("-inf")})
    rec = result_to_record(dataclasses.replace(full, detail=detail))
    assert rec["detail"]["fields"]["crops"][0]["window"]["mass"] == "inf"
    assert rec["detail"]["fields"]["info"]["x"] == "nan" and rec["detail"]["fields"]["info"]["y"] == "-inf"
    json.dumps(rec, allow_nan=False)
    slim = slim_result(dataclasses.replace(full, detail=detail))
    assert slim.detail.fields["crops"][0]["window"]["mass"] == float("inf")                # the slim result keeps the real float


def test_record_values_are_plain_python_types(world):
    _, _, _, _, results = world

    def check(v):
        assert not torch.is_tensor(v) and not isinstance(v, (np.generic, tuple))
        if isinstance(v, dict):
            assert all(isinstance(k, str) for k in v)
            [check(x) for x in v.values()]
        elif isinstance(v, list):
            [check(x) for x in v]
        else:
            assert v is None or isinstance(v, (bool, int, float, str))
    for r in results.values():
        check(result_to_record(r))


# ============================================================================ unsupported types are refused explicitly
class Custom:
    def __init__(self):
        self.big = torch.zeros(1000, 1000)


@dataclasses.dataclass
class CustomResult:
    tokens: torch.Tensor


@pytest.mark.parametrize("bad", [Custom(), CustomResult(torch.zeros(4, 4)), {"tokens": torch.zeros(3)}, torch.zeros(5), "text", 7, [torch.zeros(2)],
                                 object()], ids=["object-with-tensor", "dataclass", "dict", "tensor", "str", "int", "list", "object"])
def test_an_unsupported_detail_type_raises_a_type_error_naming_the_type(world, bad):
    _, _, _, _, results = world
    r = dataclasses.replace(results["identity"], detail=bad)
    name = type(bad).__qualname__
    for call in (slim_result, result_to_record, lambda x: slim_detail(x.detail)):
        with pytest.raises(TypeError, match=rf"cannot slim a PipelineResult\.detail of type .*{name}"):
            call(r)
    with pytest.raises(TypeError, match="Supported: GenerationResult, PositionedResult, SRResult, HRRResult"):
        slim_result(r)


def test_a_custom_pipeline_result_detail_is_never_passed_through_silently(world):
    rs, runner, img, scored, _ = world

    class Odd(lp.Strategy):
        name = "odd"

        def run(self, runner, scored, image=None):
            return PipelineResult("odd", {}, "a", torch.tensor([1]), 16, None, None, Custom())
    res = LadpPipeline(runner, rs, Odd()).run_scored(scored)
    with pytest.raises(TypeError, match="Custom"):
        slim_result(res)
    assert isinstance(res.detail, Custom)                                                  # and the original is untouched


def test_none_detail_and_an_existing_summary_are_accepted(world):
    _, _, _, _, results = world
    r = dataclasses.replace(results["identity"], detail=None)
    assert slim_result(r).detail == DetailSummary("None", {}, ())
    assert result_to_record(r)["detail"] == {"kind": "None", "dropped": [], "fields": {}}
    s = slim_result(results["sr-amplify"])
    again = slim_detail(s.detail)
    assert again == s.detail
    assert again is not s.detail and again.fields["weights"].untyped_storage().data_ptr() != s.detail.fields["weights"].untyped_storage().data_ptr()


@pytest.mark.parametrize("where,mutate", [
    ("info", lambda d: dataclasses.replace(d, info={**d.info, "t": torch.zeros(576, 4096)})),
    ("info", lambda d: dataclasses.replace(d, info={**d.info, "o": Custom()})),
    ("info", lambda d: dataclasses.replace(d, info={**d.info, "a": np.zeros(3)})),
    ("info", lambda d: dataclasses.replace(d, info={**d.info, 5: 1.0})),
])
def test_a_tensor_or_object_inside_info_is_refused_not_kept(world, where, mutate):
    _, _, _, _, results = world
    full = results["sr-amplify"]
    with pytest.raises(TypeError, match="SRResult.info"):
        slim_result(dataclasses.replace(full, detail=mutate(full.detail)))


@pytest.mark.parametrize("key", [5, 1.5, None, (1, 2), b"k", True], ids=["int", "float", "None", "tuple", "bytes", "bool"])
def test_a_non_string_key_in_a_detail_summary_is_refused(world, key):
    _, _, _, _, results = world
    summary = DetailSummary("SRResult", {"form": "amplify", key: 1.0}, ("tokens",))
    pattern = rf"DetailSummary\.fields: dict keys must be strings; got {type(key).__name__}"
    with pytest.raises(TypeError, match=pattern):
        slim_detail(summary)
    r = dataclasses.replace(results["sr-amplify"], detail=summary)
    for call in (slim_result, result_to_record):
        with pytest.raises(TypeError, match=pattern):
            call(r)
    assert r.detail is summary and summary.fields[key] == 1.0                              # nothing was modified


def test_a_non_string_key_is_refused_wherever_the_bad_key_sits_in_the_summary(world):
    _, _, _, _, results = world
    r = dataclasses.replace(results["identity"], detail=DetailSummary("X", {7: "a", "ok": 1}))
    with pytest.raises(TypeError, match="DetailSummary.fields: dict keys must be strings; got int 7"):
        slim_result(r)
    nested = dataclasses.replace(results["identity"], detail=DetailSummary("X", {"info": {3: 1.0}}))          # nested keys: refused by _plain
    with pytest.raises(TypeError, match=r"DetailSummary\.fields\['info'\]: dict keys must be strings; got int 3"):
        slim_result(nested)


def test_a_detail_summary_with_string_keys_still_slims_normally(world):
    _, _, _, _, results = world
    fields = {"form": "amplify", "gamma": 0.5, "info": {"a": 1, "b": [1.0, 2.0]}, "weights": torch.tensor([1.0, 2.0, 3.0])}
    summary = DetailSummary("SRResult", fields, ("tokens",))
    again = slim_detail(summary)
    assert again == summary and again is not summary and again.dropped == ("tokens",)
    assert again.fields["weights"].untyped_storage().data_ptr() != fields["weights"].untyped_storage().data_ptr()
    assert again.fields["info"] is not fields["info"] and again.fields["info"] == {"a": 1, "b": [1.0, 2.0]}
    assert slim_detail(DetailSummary("None")) == DetailSummary("None", {}, ())                  # an empty summary
    for name in NAMES:                                                                          # and every real summary slims again
        s1 = slim_result(results[name])
        assert slim_result(s1).detail == s1.detail and result_to_record(slim_result(s1)) == result_to_record(results[name])


def test_a_tensor_inside_params_is_refused(world):
    _, _, _, _, results = world
    r = dataclasses.replace(results["ht"], params={"k": 4, "big": torch.zeros(100, 100)})
    with pytest.raises(TypeError, match="PipelineResult.params"):
        slim_result(r)


@pytest.mark.parametrize("bad", [None, {}, "result", 3, [1], object()])
def test_slim_result_and_record_need_a_pipeline_result(bad):
    with pytest.raises(TypeError, match="needs a PipelineResult"):
        slim_result(bad)
    with pytest.raises(TypeError, match="needs a PipelineResult"):
        result_to_record(bad)


def test_detail_summary_equality_compares_recorded_content_and_is_not_hashable():
    a = DetailSummary("SRResult", {"w": torch.tensor([1.0, 2.0]), "x": 1}, ("tokens",))
    b = DetailSummary("SRResult", {"w": torch.tensor([1.0, 2.0]), "x": 1}, ("tokens",))
    assert a == b and a != DetailSummary("SRResult", {"w": torch.tensor([1.0, 3.0]), "x": 1}, ("tokens",))
    assert a != DetailSummary("SRResult", {"w": torch.tensor([1.0, 2.0]), "x": 1}, ()) and a != DetailSummary("HRRResult", a.fields, a.dropped)
    assert a != "SRResult" and DetailSummary("None") == DetailSummary("None", {}, ())
    assert DetailSummary("X", {"m": float("nan")}) == DetailSummary("X", {"m": float("nan")})            # nan compares as recorded
    with pytest.raises(TypeError):
        hash(a)
    with pytest.raises(dataclasses.FrozenInstanceError):
        a.kind = "other"


# ============================================================================ retained_bytes
def test_retained_bytes_counts_each_storage_once_and_views_by_their_storage():
    big = torch.zeros(1000, dtype=torch.float32)                   # 4000 bytes
    assert retained_bytes(big) == 4000 and retained_bytes(big[:10]) == 4000          # a view keeps its whole storage alive
    assert retained_bytes([big, big[5:], big.view(10, 100)]) == 4000                 # shared storage counted once
    assert retained_bytes([big, torch.zeros(10)]) == 4040
    assert retained_bytes({"a": big, "b": (torch.zeros(4), [torch.zeros(4)])}) == 4000 + 16 + 16
    assert retained_bytes(torch.zeros(0)) == 0 and retained_bytes(None) == 0 and retained_bytes(5) == 0 and retained_bytes("x") == 0


def test_retained_bytes_walks_dataclasses_and_survives_cycles():
    @dataclasses.dataclass
    class Box:
        t: torch.Tensor
        other: object = None

    a = Box(torch.zeros(100))                                      # 400 bytes
    b = Box(torch.zeros(50), a)                                    # 200 bytes
    a.other = b                                                    # a cycle
    assert retained_bytes(a) == 600 and retained_bytes([a, b]) == 600
    lst = []
    lst.append(lst)
    assert retained_bytes(lst) == 0


def test_retained_bytes_matches_the_expected_sizes_of_a_real_result(world):
    _, _, _, _, results = world
    r = results["sr-amplify"]
    expect = tensor_bytes(r.detail.tokens) + tensor_bytes(r.detail.weights) + tensor_bytes(r.token_ids)
    assert retained_bytes(r) == expect


# ============================================================================ nothing else changes
def test_pipeline_result_and_the_pipeline_are_unchanged(world):
    rs, runner, img, scored, results = world
    assert [f.name for f in dataclasses.fields(PipelineResult)] == ["strategy", "params", "answer", "token_ids", "n_visual_tokens",
                                                                    "position_mode", "kept", "detail"]
    assert not hasattr(PipelineResult, "slim") and not hasattr(LadpPipeline, "keep_detail")
    import inspect
    assert "pipeline_results" not in inspect.getsource(lp)                                  # Stage 1 does not know this module
    assert "keep_detail" not in inspect.signature(LadpPipeline.__init__).parameters
    assert isinstance(results["sr-amplify"].detail, SRResult) and isinstance(results["hrr-1"].detail, HRRResult)
    assert isinstance(results["ht"].detail, PositionedResult) and isinstance(results["baseline"].detail, GenerationResult)
    assert results["sr-amplify"].detail.tokens.shape == (N_PATCHES, DT)                    # the default result still carries its full tokens


def test_the_module_imports_neither_pil_nor_yaml():
    import subprocess
    code = ("import sys; sys.path.insert(0, %r); import src.pipeline_results as m; "
            "bad = [x for x in ('PIL', 'yaml') if x in sys.modules]; assert not bad, bad; print('ok')") % str(ROOT)
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr
