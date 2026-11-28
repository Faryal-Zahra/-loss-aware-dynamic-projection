"""
Tests for src/sr_reweighting.py (Soft Re-Weighting, report §5.3.4.2 eq. 5.9).

* Pure logic on synthetic tensors: both weight functions against hand-computed values and bounds,
  validation, shapes / dtypes, numerical stability (fp16 overflow, NaN), determinism, row-wise
  behaviour, mean-norm renormalisation, and the relation to HT.
* Integration on the tiny random LLaVA with the real LlavaRunner and RunnerScorer: all N tokens are
  passed in order, generation equals the runner's own for the weighted tokens, gamma = 0 reproduces the
  baseline exactly, the baseline is untouched, the strict prompt-state safeguard, and the scaled-vs-
  unscaled effect check.

Nothing is trained and nothing is written.
"""

import sys
from pathlib import Path

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.ht_selection import HardTokenSelector  # noqa: E402
from src.llava_runner import LlavaRunner  # noqa: E402
from src.loss_estimator import LossEstimator, NormStats, ReconstructionNet  # noqa: E402
from src.relevance_scorer import CLIPRelevanceScorer  # noqa: E402
from src.score_engine import ScoreEngine  # noqa: E402
from src.score_integration import RunnerScorer  # noqa: E402
from src.sr_reweighting import (FORMS, GAMMA_MAX, W_MIN_LOWER, SoftReweighter, SRResult,  # noqa: E402
                                check_scores)
from _tiny_llava import N_PATCHES, tiny_inputs, tiny_llava  # noqa: E402

DV, DT, D = 32, 48, 16
GEN = {"max_new_tokens": 6, "do_sample": False}


def amp(g, **kw):
    return SoftReweighter("amplify", gamma=g, **kw)


def att(w, **kw):
    return SoftReweighter("attenuate", w_min=w, **kw)


# ====================================================================== the weight functions
def test_report_constants():
    assert FORMS == ("amplify", "attenuate") and GAMMA_MAX == 1.0 and W_MIN_LOWER == 0.5


def test_amplify_matches_hand_values_eq_5_9():
    S = torch.tensor([0.0, 0.25, 0.5, 1.0])
    assert torch.allclose(amp(1.0).weights(S), torch.tensor([1.0, 1.25, 1.5, 2.0]))
    assert torch.allclose(amp(0.4).weights(S), torch.tensor([1.0, 1.1, 1.2, 1.4]))


def test_attenuate_matches_hand_values_eq_5_9():
    S = torch.tensor([0.0, 0.25, 0.5, 1.0])
    assert torch.allclose(att(0.5).weights(S), torch.tensor([0.5, 0.625, 0.75, 1.0]))
    assert torch.allclose(att(0.8).weights(S), torch.tensor([0.8, 0.85, 0.9, 1.0]))


@pytest.mark.parametrize("g", [0.0, 0.1, 0.5, 1.0])
def test_amplify_is_bounded_monotone_and_identity_at_zero_priority(g):
    S = torch.linspace(0, 1, 101)
    w = amp(g).weights(S)
    assert w.min() >= 1.0 and w.max() <= 1.0 + g + 1e-6 and w[0] == 1.0
    assert bool((w[1:] >= w[:-1]).all())


@pytest.mark.parametrize("m", [0.5, 0.6, 0.9, 1.0])
def test_attenuate_is_bounded_monotone_and_identity_at_full_priority(m):
    S = torch.linspace(0, 1, 101)
    w = att(m).weights(S)
    assert w.min() >= m - 1e-6 and w.max() <= 1.0 + 1e-6 and abs(float(w[0]) - m) < 1e-7 and abs(float(w[-1]) - 1) < 1e-7
    assert bool((w[1:] >= w[:-1]).all())


def test_identity_settings_give_unit_weights():
    S = torch.rand(50)
    assert torch.equal(amp(0.0).weights(S), torch.ones(50))
    assert torch.allclose(att(1.0).weights(S), torch.ones(50))


def test_weights_dtype_float32_pipeline_and_float64_precision():
    assert amp(1.0).weights(torch.rand(8)).dtype == torch.float32
    S64 = torch.tensor([0.5, 0.5 + 1e-12], dtype=torch.float64)
    w = amp(1.0).weights(S64)
    assert w.dtype == torch.float64 and float(w[1]) != float(w[0])            # not collapsed to float32
    for dt in (torch.float16, torch.bfloat16):
        assert amp(1.0).weights(torch.tensor([0.0, 1.0], dtype=dt)).tolist() == [1.0, 2.0]


# ====================================================================== parameter validation
@pytest.mark.parametrize("bad", [-0.1, 1.01, 2.0, 4.0])
def test_gamma_outside_the_report_range_is_refused(bad):
    with pytest.raises(ValueError, match="gamma must be in"):
        amp(bad)


@pytest.mark.parametrize("bad", [0.0, 0.49, 1.01, -1.0])
def test_w_min_outside_the_report_range_is_refused(bad):
    with pytest.raises(ValueError, match="w_min must be in"):
        att(bad)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_parameters_are_refused(bad):
    with pytest.raises(ValueError, match="finite"):
        amp(bad)
    with pytest.raises(ValueError, match="finite"):
        att(bad)


@pytest.mark.parametrize("bad", [True, "0.5", None, [0.5]])
def test_non_numeric_parameters_are_refused(bad):
    with pytest.raises((TypeError, ValueError)):
        SoftReweighter("amplify", gamma=bad)


def test_forms_are_mutually_exclusive_and_complete():
    with pytest.raises(ValueError, match="mutually exclusive"):
        SoftReweighter("amplify", gamma=0.5, w_min=0.6)
    with pytest.raises(ValueError, match="mutually exclusive"):
        SoftReweighter("attenuate", gamma=0.5, w_min=0.6)
    with pytest.raises(ValueError, match="needs gamma"):
        SoftReweighter("amplify")
    with pytest.raises(ValueError, match="needs w_min"):
        SoftReweighter("attenuate")
    with pytest.raises(ValueError, match="form must be one of"):
        SoftReweighter("sigmoid", gamma=1.0)
    with pytest.raises(TypeError):
        SoftReweighter("amplify", gamma=0.5, renorm_mean_norm=1)


def test_ranges_can_be_widened_only_explicitly():
    assert amp(2.0, gamma_max=2.0).gamma == 2.0
    assert att(0.2, w_min_lower=0.2).w_min == 0.2
    with pytest.raises(ValueError):
        amp(1.0, gamma_max=-1.0)


# ====================================================================== score validation
@pytest.mark.parametrize("S,exc,match", [
    (torch.tensor([0.1, 1.5]), ValueError, "in \\[0, 1\\]"),
    (torch.tensor([-0.2, 0.5]), ValueError, "in \\[0, 1\\]"),
    (torch.tensor([0.1, float("nan")]), ValueError, "NaN or Inf"),
    (torch.tensor([0.1, float("inf")]), ValueError, "NaN or Inf"),
    (torch.rand(3, 2), ValueError, "1-D"),
    (torch.empty(0), ValueError, "zero patches"),
    (torch.arange(3), TypeError, "floating-point"),
    ([0.1, 0.2], TypeError, "floating-point"),
])
def test_invalid_scores_are_refused_not_clipped(S, exc, match):
    with pytest.raises(exc, match=match):
        amp(1.0).weights(S)


def test_float_rounding_noise_around_zero_and_one_is_tolerated_but_real_violations_are_not():
    assert float(check_scores(torch.tensor([1.0 + 1e-6, -1e-6])).max()) == 1.0
    with pytest.raises(ValueError):
        check_scores(torch.tensor([1.001]))


# ====================================================================== re-weighting tokens
@pytest.mark.parametrize("n", [1, 2, 16, 144, 288, 384, 432, 504, 576])
def test_all_n_tokens_are_kept_with_shape_dtype_and_rows_scaled_for_any_n(n):
    g = torch.Generator().manual_seed(n)
    T, S = torch.randn(n, 24, generator=g), torch.rand(n, generator=g)
    for sr in (amp(1.0), att(0.5)):
        out, w, info = sr.reweight(T, S)
        assert out.shape == T.shape and out.dtype == T.dtype and w.shape == (n,)
        assert torch.equal(out, T * w[:, None])                                # every row i is w_i * T_i
        assert torch.isfinite(out).all() and info["weight_min"] >= 0.5 and info["weight_max"] <= 2.0 + 1e-6


@pytest.mark.parametrize("dt", [torch.float32, torch.float16, torch.bfloat16, torch.float64])
def test_dtype_is_preserved(dt):
    T = torch.randn(6, 8).to(dt)
    out, _, _ = amp(0.5).reweight(T, torch.rand(6))
    assert out.dtype == dt and torch.isfinite(out.float()).all()


def test_float64_tokens_keep_their_precision():
    T = torch.full((2, 3), 1.0, dtype=torch.float64)
    S = torch.tensor([1e-12, 0.0], dtype=torch.float64)
    out, _, _ = amp(1.0).reweight(T, S)
    assert out[0, 0] != out[1, 0] and out.dtype == torch.float64


def test_reweighting_is_row_wise_independent():
    T, S = torch.randn(10, 5), torch.rand(10)
    base, _, _ = amp(1.0).reweight(T, S)
    S2 = S.clone(); S2[3] = 1.0 - S2[3]
    other, _, _ = amp(1.0).reweight(T, S2)
    changed = [i for i in range(10) if not torch.equal(base[i], other[i])]
    assert changed == [3]


def test_deterministic_and_does_not_modify_inputs():
    T, S = torch.randn(30, 7), torch.rand(30)
    T0, S0 = T.clone(), S.clone()
    a = amp(0.7).reweight(T, S)
    b = amp(0.7).reweight(T, S)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert torch.equal(T, T0) and torch.equal(S, S0)


def test_edge_scores_all_zero_all_one_and_constant():
    T = torch.randn(6, 4)
    out0, _, _ = amp(1.0).reweight(T, torch.zeros(6))
    assert torch.equal(out0, T)                                               # S = 0 -> weight 1 (amplify)
    out1, _, _ = amp(1.0).reweight(T, torch.ones(6))
    assert torch.equal(out1, 2.0 * T)
    outa, _, _ = att(0.5).reweight(T, torch.zeros(6))
    assert torch.equal(outa, 0.5 * T) and torch.equal(att(0.5).reweight(T, torch.ones(6))[0], T)


def test_changed_flag_and_info_statistics():
    T = torch.randn(8, 4) + 3
    _, w, info = amp(1.0).reweight(T, torch.rand(8))
    assert info["changed"] is True and info["form"] == "amplify" and info["gamma"] == 1.0 and info["w_min"] is None and info["weight_min"] >= 1.0
    assert info["mean_norm_after"] > info["mean_norm_before"] and info["max_abs_after"] >= float(T.abs().max())
    _, _, same = amp(0.0).reweight(T, torch.rand(8))
    assert same["changed"] is False


@pytest.mark.parametrize("T,S,exc,match", [
    (torch.randn(4, 3), torch.rand(5), ValueError, "patches"),
    (torch.randn(2, 4, 3), torch.rand(2), ValueError, "2-D"),
    (torch.randn(0, 3), torch.empty(0), ValueError, "zero patches"),
    (torch.randint(0, 3, (4, 3)), torch.rand(4), TypeError, "floating-point"),
    ([[1.0]], torch.rand(1), TypeError, "floating-point"),
])
def test_invalid_token_inputs_are_refused(T, S, exc, match):
    with pytest.raises(exc, match=match):
        amp(1.0).reweight(T, S)


def test_non_finite_tokens_are_refused():
    T = torch.randn(4, 3); T[1, 1] = float("nan")
    with pytest.raises(ValueError, match="NaN or Inf"):
        amp(1.0).reweight(T, torch.rand(4))


def test_fp16_overflow_is_an_error_not_silent_infinity():
    T = torch.full((3, 4), 40000.0, dtype=torch.float16)
    with pytest.raises(RuntimeError, match="overflow"):
        amp(1.0).reweight(T, torch.ones(3))                                  # 80000 > fp16 max
    out, _, _ = amp(1.0).reweight(T, torch.zeros(3))                         # weight 1: still fine
    assert torch.isfinite(out).all()


# ====================================================================== mean-norm renormalisation
def test_renorm_mean_norm_restores_the_original_mean_norm():
    g = torch.Generator().manual_seed(2)
    T, S = torch.randn(50, 16, generator=g) * 3, torch.rand(50, generator=g)
    plain, w1, i1 = amp(1.0).reweight(T, S)
    renorm, w2, i2 = amp(1.0, renorm_mean_norm=True).reweight(T, S)
    assert torch.equal(w1, w2)                                               # weights themselves are unchanged
    assert abs(float(renorm.norm(dim=-1).mean()) - float(T.norm(dim=-1).mean())) < 1e-4
    assert float(plain.norm(dim=-1).mean()) > float(T.norm(dim=-1).mean()) * 1.1
    assert torch.allclose(renorm, plain * i2["renorm_scale"], atol=1e-5) and i1["renorm_scale"] == 1.0
    ratio = renorm.norm(dim=-1) / T.norm(dim=-1)
    assert torch.allclose(ratio / ratio.mean(), w2 / w2.mean(), atol=1e-4)    # relative emphasis between tokens kept


def test_renorm_with_zero_tokens_does_not_divide_by_zero():
    out, _, info = amp(1.0, renorm_mean_norm=True).reweight(torch.zeros(4, 3), torch.rand(4))
    assert torch.equal(out, torch.zeros(4, 3)) and info["renorm_scale"] == 1.0


# ====================================================================== relation to HT
def test_sr_is_row_wise_so_it_commutes_with_ht_row_selection():
    g = torch.Generator().manual_seed(4)
    T, S = torch.randn(576, 12, generator=g), torch.rand(576, generator=g)
    L = torch.rand(576, generator=g)
    idx = HardTokenSelector(144).select_from(S, L)
    sr = amp(1.0)
    full, _, _ = sr.reweight(T, S)
    on_subset, _, _ = sr.reweight(T[idx], S[idx])
    assert torch.equal(full[idx], on_subset)                                 # weight HT's rows == pick rows of SR's output


# ====================================================================== config
def test_from_config_reads_the_sr_strategy():
    cfg = {"strategy": {"name": "soft_reweight", "sr": {"form": "attenuate", "w_min": 0.7, "renorm_mean_norm": True}}}
    sr = SoftReweighter.from_config(cfg)
    assert sr.describe() == {"form": "attenuate", "gamma": None, "w_min": 0.7, "renorm_mean_norm": True}
    cfg = {"strategy": {"name": "sr", "sr": {"form": "amplify", "gamma": 0.5}}}
    assert SoftReweighter.from_config(cfg).describe()["gamma"] == 0.5
    cfg = {"strategy": {"name": "soft_reweighting"}, "sr": {"gamma": 1.0}}
    assert SoftReweighter.from_config(cfg).gamma == 1.0
    ht_cfg = yaml.safe_load((ROOT / "configs" / "paper_10k_mlp3_paper.yaml").read_text(encoding="utf8"))
    with pytest.raises(ValueError, match="not SR"):                           # the shipped configs name HT
        SoftReweighter.from_config(ht_cfg)
    with pytest.raises(ValueError, match="needs gamma"):
        SoftReweighter.from_config({"strategy": {"name": "sr", "sr": {"form": "amplify"}}})


@pytest.mark.parametrize("bad", ["false", "true", "False", "TRUE", "yes", "", 0, 1, 2.0, [], {}])
def test_from_config_refuses_non_boolean_renorm_values(bad):
    cfg = {"strategy": {"name": "sr", "sr": {"form": "amplify", "gamma": 0.5, "renorm_mean_norm": bad}}}
    with pytest.raises(TypeError, match="renorm_mean_norm must be a bool"):
        SoftReweighter.from_config(cfg)


def test_from_config_accepts_real_booleans_and_defaults():
    def make(**extra):
        return SoftReweighter.from_config({"strategy": {"name": "sr", "sr": {"form": "amplify", "gamma": 0.5, **extra}}})

    assert make(renorm_mean_norm=True).renorm_mean_norm is True
    assert make(renorm_mean_norm=False).renorm_mean_norm is False
    assert make().renorm_mean_norm is False                                   # key absent
    assert make(renorm_mean_norm=None).renorm_mean_norm is False              # explicit null = default


@pytest.mark.parametrize("text,expected", [("false", False), ("true", True), ("False", False), ("True", True), ("no", False)])
def test_yaml_booleans_are_parsed_by_yaml_and_accepted(text, expected):
    cfg = yaml.safe_load(f"strategy:\n  name: sr\n  sr:\n    form: amplify\n    gamma: 0.5\n    renorm_mean_norm: {text}\n")
    assert cfg["strategy"]["sr"]["renorm_mean_norm"] is expected              # YAML itself yields a real bool
    assert SoftReweighter.from_config(cfg).renorm_mean_norm is expected


@pytest.mark.parametrize("text", ['"false"', '"true"', "'false'", "'true'", '"0"'])
def test_quoted_yaml_strings_are_refused(text):
    cfg = yaml.safe_load(f"strategy:\n  name: sr\n  sr:\n    form: amplify\n    gamma: 0.5\n    renorm_mean_norm: {text}\n")
    assert isinstance(cfg["strategy"]["sr"]["renorm_mean_norm"], str)         # a quoted value stays a string
    with pytest.raises(TypeError, match="renorm_mean_norm must be a bool") as exc:
        SoftReweighter.from_config(cfg)
    assert "quoted strings" in str(exc.value) and "str" in str(exc.value)     # the message says what was wrong


def test_constructor_also_refuses_non_booleans_and_names_the_value():
    for bad in ("false", 1, 0.0, None):
        with pytest.raises(TypeError, match="renorm_mean_norm must be a bool") as exc:
            SoftReweighter("amplify", gamma=0.5, renorm_mean_norm=bad)
        assert repr(bad) in str(exc.value)


# ====================================================================== integration (tiny LLaVA)
class _Text:
    def __call__(self, q):
        g = torch.Generator().manual_seed(sum(map(ord, q)))
        return torch.randn(D, generator=g)


class _Proc:
    def __call__(self, images, text, return_tensors):
        from transformers import BatchFeature
        ids, px = tiny_inputs(seed=1 + sum(map(ord, text)) % 97)
        return BatchFeature({"input_ids": ids, "attention_mask": torch.ones_like(ids), "pixel_values": px})

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(int(i)) for i in ids)


def _rs(model=None):
    torch.manual_seed(0)
    net = ReconstructionNet(d_in=DT, d_out=DV, hidden_dim=8, depth="mlp2", dropout=0.1).eval()
    g = torch.Generator().manual_seed(5)
    ns = NormStats(E_mean=torch.randn(DV, generator=g), E_std=torch.rand(DV, generator=g) + 0.5,
                   T_mean=torch.randn(DT, generator=g), T_std=torch.rand(DT, generator=g) + 0.5, L_p5=0.4, L_p95=2.5)
    torch.manual_seed(1)
    clip = CLIPRelevanceScorer.from_components(torch.nn.LayerNorm(DV), torch.randn(DV, D), encode_text=_Text())
    runner = LlavaRunner(model if model is not None else tiny_llava(), _Proc(), generation=GEN)
    return RunnerScorer(runner, ScoreEngine(LossEstimator(net, ns), clip)), runner


@pytest.mark.parametrize("sr", [amp(1.0), amp(0.3), att(0.5), att(0.9), amp(1.0, renorm_mean_norm=True)])
def test_apply_passes_all_tokens_and_generates_what_the_runner_does(sr):
    rs, runner = _rs()
    scored = rs.score(object(), "What is it?")
    res = sr.apply(runner, scored)
    assert isinstance(res, SRResult)
    assert res.n_tokens == res.n_patches == N_PATCHES == res.tokens.shape[0]   # nothing dropped
    want, _, _ = sr.reweight(scored.T, scored.scores.S)
    assert torch.equal(res.tokens, want) and torch.equal(res.weights, sr.weights(scored.scores.S))
    direct = runner.generate_from_tokens(want)
    assert res.answer == direct.text and torch.equal(res.token_ids, direct.token_ids) and res.token_ids.numel() > 0
    embeds, mask = runner.build_inputs_embeds(res.tokens)
    assert embeds.shape[1] == runner.current_prompt.prompt_len               # same sequence length as the baseline
    assert res.form == sr.form and res.info["changed"] is True


def test_identity_settings_reproduce_the_baseline_exactly():
    rs, runner = _rs()
    scored = rs.score(object(), "What is it?")
    base = runner.generate_baseline()
    for sr in (amp(0.0), att(1.0)):
        res = sr.apply(runner, scored)
        assert torch.equal(res.token_ids, base.token_ids) and res.info["changed"] is False
        e0, m = runner.build_inputs_embeds(scored.T)
        e1, _ = runner.build_inputs_embeds(res.tokens)
        with torch.no_grad():
            assert torch.equal(runner.language_model(inputs_embeds=e0, attention_mask=m).logits,
                               runner.language_model(inputs_embeds=e1, attention_mask=m).logits)


def test_call_path_equals_score_then_apply():
    rs, runner = _rs()
    sr = amp(1.0)
    via_call = sr(rs, object(), "What is it?")
    via_apply = sr.apply(runner, rs.score(object(), "What is it?"))
    assert torch.equal(via_call.tokens, via_apply.tokens) and torch.equal(via_call.token_ids, via_apply.token_ids)


def test_baseline_generation_is_unchanged_by_sr():
    rs, runner = _rs()
    rs.score(object(), "q")
    before = runner.generate_baseline()
    gen_before, sd = dict(runner.generation), {k: v.clone() for k, v in runner.model.state_dict().items()}
    amp(1.0).apply(runner, rs.score(object(), "q"))
    after = runner.generate_baseline()
    assert torch.equal(before.token_ids, after.token_ids) and runner.generation == gen_before
    assert all(torch.equal(v, runner.model.state_dict()[k]) for k, v in sd.items())


def test_scored_tokens_are_not_modified_in_place():
    rs, runner = _rs()
    scored = rs.score(object(), "q")
    T0 = scored.T.clone()
    amp(1.0).apply(runner, scored)
    assert torch.equal(scored.T, T0)


def test_stale_prompt_state_is_refused_before_generation():
    import gc
    rs, runner = _rs()
    sr = amp(1.0)
    s1 = rs.score(object(), "What is it?")
    s2 = rs.score(object(), "Is the light on?")                              # the runner moved on
    calls = []
    real = runner.generate_from_tokens
    runner.generate_from_tokens = lambda *a, **k: (calls.append(1), real(*a, **k))[1]
    with pytest.raises(RuntimeError, match="Stale scored result"):
        sr.apply(runner, s1)
    with pytest.raises(RuntimeError, match="Stale scored result"):
        sr.effect_check(runner, s1)
    assert calls == []
    s3 = rs.score(object(), "Is the light on?")                              # the same question prepared again
    gc.collect()
    with pytest.raises(RuntimeError, match="Stale scored result"):
        sr.apply(runner, s2)
    assert calls == []
    assert sr.apply(runner, s3).n_tokens == N_PATCHES and calls == [1]


def test_stale_prompt_errors_do_not_mention_ht_and_come_from_the_shared_identity_check():
    import dataclasses
    from src.ht_selection import check_prompt_state
    rs, runner = _rs()
    sr = amp(1.0)
    s1 = rs.score(object(), "What is it?")
    rs.score(object(), "Is the light on?")                                    # the runner moved on
    for call in (lambda: sr.apply(runner, s1), lambda: sr.effect_check(runner, s1),
                 lambda: check_prompt_state(runner, s1)):                     # SR goes through the very same function
        with pytest.raises(RuntimeError, match="Stale scored result") as exc:
            call()
        msg = str(exc.value)
        assert "HT" not in msg and "RunnerScorer.score" in msg and "use the new result" in msg
    with pytest.raises(RuntimeError, match="carries no prepared prompt") as exc:
        sr.apply(runner, dataclasses.replace(s1, prepared_ref=None))
    assert "HT" not in str(exc.value)
    runner._current = None                                                    # test-only: a runner holding no prompt
    with pytest.raises(RuntimeError, match="holds no prepared prompt") as exc:
        sr.apply(runner, s1)
    assert "HT" not in str(exc.value)


def test_shape_mismatch_between_t_and_s_is_refused():
    import dataclasses
    rs, runner = _rs()
    scored = rs.score(object(), "q")
    with pytest.raises(ValueError, match="patches"):
        amp(1.0).apply(runner, dataclasses.replace(scored, T=scored.T[:10]))
    with pytest.raises(ValueError, match="2-D"):
        amp(1.0).apply(runner, dataclasses.replace(scored, T=scored.T[0]))


def test_effect_check_detects_whether_scaling_changes_the_output():
    rs, runner = _rs()
    scored = rs.score(object(), "What is it?")
    cur = runner.current_prompt
    eff = amp(1.0).effect_check(runner, scored)
    assert eff["scaled_differs"] is True and eff["embeds_max_abs_diff"] > 0 and eff["logits_max_abs_diff"] > 0
    zero = amp(0.0).effect_check(runner, scored)
    assert zero["scaled_differs"] is False and zero["logits_max_abs_diff"] == 0.0
    assert runner.current_prompt is cur                                       # runner state untouched


def test_bf16_model_keeps_token_dtype():
    rs, runner = _rs(tiny_llava().to(torch.bfloat16))
    res = amp(1.0).apply(runner, rs.score(object(), "q"))
    assert res.tokens.dtype == torch.bfloat16 and isinstance(res.answer, str) and res.n_tokens == N_PATCHES


def test_sr_and_ht_share_the_scored_image_and_runner_interface():
    rs, runner = _rs()
    scored = rs.score(object(), "What is it?")
    ht_res = HardTokenSelector(6, budgets=(6,)).apply(runner, scored)
    sr_res = amp(1.0).apply(runner, scored)                                   # the same scored result serves both
    assert ht_res.n_selected == 6 and sr_res.n_tokens == N_PATCHES
    assert torch.equal(sr_res.tokens[ht_res.indices], amp(1.0).reweight(scored.T[ht_res.indices], scored.scores.S[ht_res.indices])[0])
