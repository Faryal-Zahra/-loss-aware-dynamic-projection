"""
Tests for src/ht_selection.py (Hard Token selection).

* Pure selection logic on synthetic scores: budgets, deterministic S -> L -> index tie-break
  (checked against a plain-Python reference), original spatial order, validation.
* Integration on the tiny random LLaVA with the real LlavaRunner and RunnerScorer: the kept rows of T
  are what reaches ``generate_from_tokens``, unselected tokens are removed (not zeroed), the answer
  is the runner's, and the baseline path is unchanged.

Nothing is trained and nothing is written.
"""

import random
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.ht_selection import (PRIMARY_BUDGET, SUPPORTED_BUDGETS, HardTokenSelector,  # noqa: E402
                              HTResult, rank_patches)
from src.llava_runner import LlavaRunner  # noqa: E402
from src.loss_estimator import LossEstimator, NormStats, ReconstructionNet  # noqa: E402
from src.relevance_scorer import CLIPRelevanceScorer  # noqa: E402
from src.score_engine import PatchScores, ScoreEngine  # noqa: E402
from src.score_integration import RunnerScorer, ScoredImage  # noqa: E402
from _tiny_llava import N_PATCHES, tiny_inputs, tiny_llava  # noqa: E402

DV, DT, D = 32, 48, 16
TINY_BUDGETS = (4, 6, 8, 10, 12)                       # stand-ins for 144 / 288 / 384 / 432 / 504 on 16 patches
GEN = {"max_new_tokens": 6, "do_sample": False}


def reference_order(S, L):
    return sorted(range(len(S)), key=lambda i: (-float(S[i]), -float(L[i]), i))


# ====================================================================== budgets
def test_budget_constants():
    assert PRIMARY_BUDGET == 144 and SUPPORTED_BUDGETS == (144, 288, 384, 432, 504)
    assert HardTokenSelector().k == 144


@pytest.mark.parametrize("k", SUPPORTED_BUDGETS)
def test_every_supported_budget_selects_exactly_k_top_patches_in_spatial_order(k):
    g = torch.Generator().manual_seed(k)
    S, L = torch.rand(576, generator=g), torch.rand(576, generator=g)
    idx = HardTokenSelector(k).select_from(S, L)
    assert idx.dtype == torch.long and idx.shape == (k,)
    assert torch.equal(idx, torch.sort(idx).values) and idx.unique().numel() == k       # ascending, no repeats
    assert idx.min() >= 0 and idx.max() < 576
    top = set(reference_order(S, L)[:k])
    assert set(idx.tolist()) == top                                                    # the true top-k
    kept = torch.zeros(576, dtype=torch.bool); kept[idx] = True
    assert S[kept].min() >= S[~kept].max()


@pytest.mark.parametrize("bad", [0, -1, 100, 145, 576, 1000])
def test_unsupported_budget_values_are_refused(bad):
    with pytest.raises(ValueError, match="not a supported budget"):
        HardTokenSelector(bad)


@pytest.mark.parametrize("bad", [144.0, "144", None, True])
def test_non_integer_budget_types_are_refused(bad):
    with pytest.raises(TypeError, match="must be an int"):
        HardTokenSelector(bad)


def test_budget_larger_than_the_number_of_patches_is_refused():
    with pytest.raises(ValueError, match="exceeds the number of patches"):
        HardTokenSelector(144).select_from(torch.rand(100), torch.rand(100))


# ====================================================================== ranking / ties
def test_tie_break_is_s_then_l_then_index():
    S = torch.tensor([.5, .9, .5, .9, .5, .1, .9])
    L = torch.tensor([1., 2., 3., 2., 3., 9., 5.])
    assert rank_patches(S, L).tolist() == [6, 1, 3, 2, 4, 0, 5]
    # S ties -> larger L first (6 before 1/3); L ties -> lower index first (1 before 3, 2 before 4)
    assert HardTokenSelector(4, budgets=(4,)).select_from(S, L).tolist() == [1, 2, 3, 6]


def test_all_scores_equal_picks_the_lowest_indices():
    S, L = torch.full((20,), 0.3), torch.full((20,), 0.7)
    assert HardTokenSelector(5, budgets=(5,)).select_from(S, L).tolist() == [0, 1, 2, 3, 4]


def test_ranking_matches_plain_python_reference_with_many_ties():
    rng = random.Random(0)
    for _ in range(200):
        n = rng.randint(1, 60)
        S = torch.tensor([rng.choice([0.0, 0.25, 0.5, 1.0]) for _ in range(n)])
        L = torch.tensor([rng.choice([0.1, 0.2, 0.3]) for _ in range(n)])
        assert rank_patches(S, L).tolist() == reference_order(S, L)


def test_selection_is_deterministic_and_input_order_independent_of_call_count():
    g = torch.Generator().manual_seed(1)
    S = torch.randint(0, 5, (576,), generator=g).float(); L = torch.randint(0, 3, (576,), generator=g).float()
    a = HardTokenSelector(144).select_from(S, L)
    for _ in range(5):
        assert torch.equal(HardTokenSelector(144).select_from(S.clone(), L.clone()), a)


def test_selection_uses_patch_scores_s_and_l_only():
    n = 12
    S = torch.arange(n, dtype=torch.float32)                 # patch 11 best ... 0 worst
    L = torch.zeros(n)
    ps = PatchScores(L=L, R=torch.rand(n), L_bar=torch.rand(n), R_bar=torch.rand(n), S=S)
    assert HardTokenSelector(4, budgets=(4,)).select(ps).tolist() == [8, 9, 10, 11]


# ====================================================================== input validation
@pytest.mark.parametrize("S,L,exc,match", [
    (torch.rand(4, 2), torch.rand(4, 2), ValueError, "1-D"),
    (torch.rand(5), torch.rand(6), ValueError, "same shape"),
    (torch.tensor([1., float("nan"), 2., 3.]), torch.rand(4), ValueError, "NaN or Inf"),
    (torch.rand(4), torch.tensor([1., float("inf"), 2., 3.]), ValueError, "NaN or Inf"),
    (torch.empty(0), torch.empty(0), ValueError, "zero patches"),
    (torch.arange(4), torch.rand(4), TypeError, "floating-point"),
    ([0.1, 0.2], torch.rand(2), TypeError, "floating-point"),
])
def test_invalid_scores_are_refused(S, L, exc, match):
    with pytest.raises(exc, match=match):
        HardTokenSelector(4, budgets=(4,)).select_from(S, L)


def test_from_config_reads_the_ht_strategy():
    import yaml
    cfg = yaml.safe_load((ROOT / "configs" / "paper_10k_mlp3_paper.yaml").read_text(encoding="utf8"))
    assert HardTokenSelector.from_config(cfg).k == 144
    cfg["strategy"]["top_k"] = 288
    assert HardTokenSelector.from_config(cfg).k == 288
    cfg["strategy"]["top_k"] = 150
    with pytest.raises(ValueError, match="not a supported budget"):
        HardTokenSelector.from_config(cfg)
    with pytest.raises(ValueError, match="not HT"):
        HardTokenSelector.from_config({"strategy": {"name": "soft_reweight", "top_k": 144}})


# ====================================================================== integration (tiny LLaVA)
class _Text:
    def __call__(self, q):
        g = torch.Generator().manual_seed(sum(map(ord, q)))
        return torch.randn(D, generator=g)


class _Proc:
    """Stand-in processor: the prompt text decides the inputs (same text -> same inputs)."""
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


@pytest.mark.parametrize("k", TINY_BUDGETS)
def test_ht_end_to_end_answer_indices_and_budget(k):
    rs, runner = _rs()
    ht = HardTokenSelector(k, budgets=TINY_BUDGETS)
    res = ht(rs, object(), "What is it?")
    assert isinstance(res, HTResult)
    # recompute the expected selection from the same scores, independently
    scored = rs.score(object(), "What is it?")
    S, L = scored.scores.S, scored.scores.L
    want = sorted(reference_order(S, L)[:k])
    assert res.indices.tolist() == want and res.budget == k == res.n_selected and res.n_patches == N_PATCHES
    assert torch.equal(res.tokens, scored.T[res.indices])
    direct = runner.generate_from_tokens(scored.T[res.indices])          # the runner's own answer for those tokens
    assert res.answer == direct.text and torch.equal(res.token_ids, direct.token_ids)
    assert res.token_ids.numel() > 0 and isinstance(res.answer, str)


def test_t_rows_follow_their_patch_indices():
    rs, _ = _rs()
    scored = rs.score(object(), "q")
    ht = HardTokenSelector(6, budgets=TINY_BUDGETS)
    res = ht.apply(rs.runner, scored)
    for pos, patch in enumerate(res.indices.tolist()):
        assert torch.equal(res.tokens[pos], scored.T[patch])                # token pos came from patch `patch`
    assert (res.indices[1:] > res.indices[:-1]).all()                       # original spatial order


def test_selected_tokens_are_what_reaches_generate_from_tokens_and_others_are_removed():
    rs, runner = _rs()
    scored = rs.score(object(), "q")
    seen = []
    real = runner.generate_from_tokens
    runner.generate_from_tokens = lambda T_prime, *a, **kw: (seen.append(T_prime.clone()), real(T_prime, *a, **kw))[1]
    res = HardTokenSelector(6, budgets=TINY_BUDGETS).apply(runner, scored)
    assert len(seen) == 1 and seen[0].shape == (6, DT)                      # 6 rows, not 16 with zeros
    assert torch.equal(seen[0], scored.T[res.indices])
    assert not any(bool((row == 0).all()) for row in seen[0])               # no zero vector stands in for a dropped token
    embeds, mask = runner.build_inputs_embeds(seen[0])                      # the LLM sequence really is shorter
    prompt_len = runner.current_prompt.prompt_len
    assert embeds.shape[1] == prompt_len - N_PATCHES + 6 and mask.shape[1] == embeds.shape[1]


def test_budget_equal_to_all_patches_reproduces_the_baseline_answer():
    rs, runner = _rs()
    scored = rs.score(object(), "q")
    base = runner.generate_baseline()
    res = HardTokenSelector(N_PATCHES, budgets=(N_PATCHES,)).apply(runner, scored)
    assert res.indices.tolist() == list(range(N_PATCHES))
    assert torch.equal(res.token_ids, base.token_ids)


def test_baseline_generation_is_unchanged_by_ht():
    rs, runner = _rs()
    rs.score(object(), "q")
    before = runner.generate_baseline()
    gen_before, sd = dict(runner.generation), {k: v.clone() for k, v in runner.model.state_dict().items()}
    HardTokenSelector(4, budgets=TINY_BUDGETS)(rs, object(), "q")
    after = runner.generate_baseline()
    assert torch.equal(before.token_ids, after.token_ids)
    assert runner.generation == gen_before
    assert all(torch.equal(v, runner.model.state_dict()[k]) for k, v in sd.items())    # model weights untouched


def test_t_and_scores_must_agree_on_the_patch_count():
    rs, runner = _rs()
    scored = rs.score(object(), "q")
    bad = ScoredImage(E=scored.E, T=scored.T[:10], X=scored.X, scores=scored.scores)
    with pytest.raises(ValueError, match="patches"):
        HardTokenSelector(4, budgets=TINY_BUDGETS).apply(runner, bad)
    bad = ScoredImage(E=scored.E, T=scored.T[0], X=scored.X, scores=scored.scores)
    with pytest.raises(ValueError, match="2-D"):
        HardTokenSelector(4, budgets=TINY_BUDGETS).apply(runner, bad)


def test_bf16_model_tokens_keep_their_dtype_and_answer_is_returned():
    rs, runner = _rs(tiny_llava().to(torch.bfloat16))
    res = HardTokenSelector(8, budgets=TINY_BUDGETS)(rs, object(), "q")
    assert res.tokens.dtype == torch.bfloat16 and res.tokens.shape == (8, DT) and res.indices.device.type == "cpu"
    assert isinstance(res.answer, str)


# ====================================================================== prompt-state safety
def _two_queries(rs):
    s1 = rs.score(object(), "What is it?")
    h1 = rs.runner.current_prompt
    s2 = rs.score(object(), "Is the light on?")
    return s1, h1, s2


def test_scored_result_carries_the_exact_prepared_prompt():
    rs, runner = _rs()
    s = rs.score(object(), "What is it?")
    assert s.prepared is runner.current_prompt                                   # the very object the runner holds
    explicit = runner.prepare(object(), "Is the light on?")
    s2 = rs.score_prepared(explicit, "Is the light on?")
    assert s2.prepared is explicit


def test_normal_score_then_apply_flow():
    rs, runner = _rs()
    ht = HardTokenSelector(6, budgets=TINY_BUDGETS)
    scored = rs.score(object(), "What is it?")
    res = ht.apply(runner, scored)
    assert res.n_selected == 6 and isinstance(res.answer, str)
    assert ht(rs, object(), "What is it?").answer == res.answer             # the one-call path agrees


def test_apply_after_preparing_another_query_raises_and_generates_nothing():
    rs, runner = _rs()
    ht = HardTokenSelector(6, budgets=TINY_BUDGETS)
    s1, _, s2 = _two_queries(rs)                                            # the runner now holds query 2
    calls = []
    real = runner.generate_from_tokens
    runner.generate_from_tokens = lambda *a, **k: (calls.append(1), real(*a, **k))[1]
    with pytest.raises(RuntimeError, match="Stale scored result"):
        ht.apply(runner, s1)
    assert calls == []                                                      # refused before generating
    assert ht.apply(runner, s2).answer is not None and calls == [1]         # the matching result still works


def test_stale_error_message_is_neutral_and_the_identity_logic_is_unchanged():
    rs, runner = _rs()
    ht = HardTokenSelector(6, budgets=TINY_BUDGETS)
    s1, _, s2 = _two_queries(rs)
    with pytest.raises(RuntimeError, match="Stale scored result") as exc:
        ht.apply(runner, s1)
    msg = str(exc.value)
    assert "HT" not in msg and "RunnerScorer.score" in msg and "use the new result" in msg
    assert ht.apply(runner, s2).n_selected == 6                              # the matching state still passes


def test_preparing_another_image_with_the_same_question_is_also_detected():
    rs, runner = _rs()
    ht = HardTokenSelector(6, budgets=TINY_BUDGETS)
    s1 = rs.score(object(), "What is it?")
    ids, px = tiny_inputs(seed=99)                                          # a different image and prompt
    runner.prepare_tensors(ids, torch.ones_like(ids), px)
    with pytest.raises(RuntimeError, match="Stale scored result"):
        ht.apply(runner, s1)


def test_stale_result_stays_refused_and_repeated_use_of_a_current_result_is_stable():
    rs, runner = _rs()
    ht = HardTokenSelector(6, budgets=TINY_BUDGETS)
    s1, _, s2 = _two_queries(rs)
    for _ in range(3):                                                      # stale: refused every time
        with pytest.raises(RuntimeError, match="Stale scored result"):
            ht.apply(runner, s1)
    a, b = ht.apply(runner, s2), ht.apply(runner, s2)                       # current: repeatable, identical
    assert torch.equal(a.indices, b.indices) and torch.equal(a.token_ids, b.token_ids)


def test_matching_state_preserved_across_other_runner_calls():
    rs, runner = _rs()
    ht = HardTokenSelector(6, budgets=TINY_BUDGETS)
    scored = rs.score(object(), "What is it?")
    runner.extract_features(); runner.generate_baseline(); runner.generate_from_tokens(scored.T[:3])
    before = ht.apply(runner, scored)                                       # none of these changed the prompt
    expect = runner.generate_from_tokens(scored.T[before.indices])
    assert before.answer == expect.text and torch.equal(before.token_ids, expect.token_ids)


def test_preparing_the_same_image_and_question_again_makes_the_old_result_stale():
    rs, runner = _rs()
    ht = HardTokenSelector(6, budgets=TINY_BUDGETS)
    old = rs.score(object(), "What is it?")
    old_state = runner.current_prompt
    new = rs.score(object(), "What is it?")                                 # identical image and question, prepared again
    assert runner.current_prompt is not old_state and torch.equal(old_state.input_ids, runner.current_prompt.input_ids)
    calls = []
    real = runner.generate_from_tokens
    runner.generate_from_tokens = lambda *a, **k: (calls.append(1), real(*a, **k))[1]
    with pytest.raises(RuntimeError, match="Stale scored result"):
        ht.apply(runner, old)                                               # a new prepare call is a new state
    assert calls == []                                                      # never reached generate_from_tokens
    assert ht.apply(runner, new).n_selected == 6 and calls == [1]


def test_only_the_exact_prepared_state_validates_a_result():
    rs, runner = _rs()
    ht = HardTokenSelector(6, budgets=TINY_BUDGETS)
    s1, h1, s2 = _two_queries(rs)
    with pytest.raises(RuntimeError, match="Stale scored result"):
        ht.apply(runner, s1)
    runner._current = h1                       # test-only: put the exact old state object back (no public setter)
    assert ht.apply(runner, s1).n_selected == 6
    ids, px = tiny_inputs(seed=1 + sum(map(ord, "USER: <image>")) % 97)
    runner.prepare_tensors(ids, torch.ones_like(ids), px)                   # a fresh state, whatever its content
    with pytest.raises(RuntimeError, match="Stale scored result"):
        ht.apply(runner, s1)


def test_missing_prompt_state_is_refused():
    rs, runner = _rs()
    ht = HardTokenSelector(6, budgets=TINY_BUDGETS)
    scored = rs.score(object(), "What is it?")
    import dataclasses
    with pytest.raises(RuntimeError, match="carries no prepared prompt"):
        ht.apply(runner, dataclasses.replace(scored, prepared_ref=None))
    runner._current = None                                                  # test-only: a runner with no prompt
    with pytest.raises(RuntimeError, match="holds no prepared prompt"):
        ht.apply(runner, scored)


def test_stale_check_does_not_change_selection_or_budgets():
    rs, runner = _rs()
    scored = rs.score(object(), "What is it?")
    ht = HardTokenSelector(6, budgets=TINY_BUDGETS)
    assert ht.apply(runner, scored).indices.tolist() == sorted(reference_order(scored.scores.S, scored.scores.L)[:6])


# ====================================================================== review follow-up 1: float64 precision
def test_float64_scores_closer_than_float32_resolution_are_not_ties():
    S = torch.tensor([0.5, 0.5 + 1e-12, 0.5 + 2e-12, 0.5 - 1e-12], dtype=torch.float64)
    L = torch.tensor([9.0, 0.0, 0.0, 9.0], dtype=torch.float64)
    assert float(S[1]) != float(S[0]) and torch.tensor(S.tolist(), dtype=torch.float32).unique().numel() == 1   # float32 would tie all
    assert rank_patches(S, L).tolist() == [2, 1, 0, 3]                       # strictly by S, no L / index tie-break involved
    assert HardTokenSelector(1, budgets=(1,)).select_from(S, L).tolist() == [2]


def test_float64_l_values_closer_than_float32_resolution_break_s_ties():
    S = torch.full((4,), 0.25, dtype=torch.float64)
    L = torch.tensor([1.0, 1.0 + 1e-13, 1.0 - 1e-13, 1.0 + 2e-13], dtype=torch.float64)
    assert rank_patches(S, L).tolist() == [3, 1, 0, 2]                       # L descending, exactly
    assert HardTokenSelector(2, budgets=(2,)).select_from(S, L).tolist() == [1, 3]


def test_float64_ranking_matches_exact_reference_with_near_ties():
    rng = random.Random(3)
    for _ in range(200):
        n = rng.randint(1, 50)
        S = torch.tensor([0.5 + rng.choice([0, 1, 2, 3]) * 1e-13 for _ in range(n)], dtype=torch.float64)
        L = torch.tensor([2.0 + rng.choice([0, 1, 2]) * 1e-14 for _ in range(n)], dtype=torch.float64)
        assert rank_patches(S, L).tolist() == reference_order(S, L)


def test_exactly_equal_float64_values_are_still_ties_broken_by_l_then_index():
    S = torch.tensor([0.3, 0.3, 0.3, 0.3], dtype=torch.float64)
    L = torch.tensor([1.0, 2.0, 2.0, 0.5], dtype=torch.float64)
    assert rank_patches(S, L).tolist() == [1, 2, 0, 3]


def test_mixed_dtypes_and_low_precision_inputs():
    S64 = torch.tensor([0.5 + 1e-12, 0.5, 0.5], dtype=torch.float64)
    L32 = torch.tensor([0.0, 5.0, 7.0], dtype=torch.float32)
    assert rank_patches(S64, L32).tolist() == [0, 2, 1]
    for dt in (torch.float16, torch.bfloat16):
        S = torch.tensor([0.5, 0.75, 0.5, 0.25], dtype=dt)
        L = torch.tensor([1.0, 0.0, 3.0, 9.0], dtype=dt)
        assert rank_patches(S, L).tolist() == reference_order(S.float(), L.float()) == [1, 2, 0, 3]


def test_float32_pipeline_ranking_is_unchanged():
    g = torch.Generator().manual_seed(7)
    S = torch.randint(0, 6, (576,), generator=g).float() / 5
    L = torch.randint(0, 4, (576,), generator=g).float()
    assert S.dtype == torch.float32
    assert rank_patches(S, L).tolist() == reference_order(S, L)
    assert HardTokenSelector(144).select_from(S, L).tolist() == sorted(reference_order(S, L)[:144])


# ====================================================================== review follow-up 2: weak reference to the prompt state
def test_scored_image_does_not_keep_the_prepared_state_alive():
    import dataclasses
    import gc
    import weakref
    from src.llava_runner import PreparedInput
    rs, runner = _rs()
    scored = rs.score(object(), "What is it?")
    state_ref = weakref.ref(runner.current_prompt)
    assert scored.prepared is runner.current_prompt                         # live while the runner holds it
    for f in dataclasses.fields(scored):
        assert not isinstance(getattr(scored, f.name), PreparedInput), f.name   # no strong reference in any field
    runner.prepare(object(), "Is the light on?")                            # the runner moves on
    gc.collect()
    assert state_ref() is None                                              # the old PreparedInput was freed
    assert scored.prepared is None and scored.prepared_ref() is None


def test_many_retained_results_keep_only_the_current_prompt_alive():
    import gc
    import weakref
    rs, runner = _rs()
    kept, refs = [], []
    for i in range(6):
        kept.append(rs.score(object(), f"question {i}"))
        refs.append(weakref.ref(runner.current_prompt))
    gc.collect()
    assert [r() is not None for r in refs] == [False] * 5 + [True]          # 5 released, only the runner's current one lives
    assert len(kept) == 6


def test_released_state_is_stale_and_never_reaches_generation():
    import gc
    rs, runner = _rs()
    ht = HardTokenSelector(6, budgets=TINY_BUDGETS)
    old = rs.score(object(), "What is it?")
    new = rs.score(object(), "What is it?")                                 # same image + question prepared again
    gc.collect()
    assert old.prepared is None                                             # the old state object is gone ...
    calls = []
    real = runner.generate_from_tokens
    runner.generate_from_tokens = lambda *a, **k: (calls.append(1), real(*a, **k))[1]
    with pytest.raises(RuntimeError, match="Stale scored result"):          # ... and a dead reference is stale, not "missing"
        ht.apply(runner, old)
    assert calls == []
    assert ht.apply(runner, new).n_selected == 6 and calls == [1]


def test_state_ref_helper():
    import gc
    from src.score_integration import _state_ref

    class Slotted:
        __slots__ = ("x",)                                                  # cannot be weakly referenced

    obj = Slotted()
    assert _state_ref(None) is None
    assert _state_ref(obj)() is obj                                         # kept strongly rather than dropped

    class Plain:
        pass

    p = Plain()
    r = _state_ref(p)
    assert r() is p
    del p
    gc.collect()
    assert r() is None


# ====================================================================== review follow-up 3: public prompt property
def test_ht_uses_only_the_public_current_prompt_property():
    import inspect
    import src.ht_selection as m
    assert "_current" not in inspect.getsource(m)
    rs, runner = _rs()
    scored = rs.score(object(), "What is it?")

    class PublicOnly:                                                       # exposes current_prompt and generate_from_tokens only
        def __init__(self, r):
            self._r = r

        current_prompt = property(lambda self: self._r.current_prompt)

        def generate_from_tokens(self, T):
            return self._r.generate_from_tokens(T)

    assert not hasattr(PublicOnly(runner), "_current")
    res = HardTokenSelector(6, budgets=TINY_BUDGETS).apply(PublicOnly(runner), scored)
    assert res.n_selected == 6

    class NoProperty:
        def generate_from_tokens(self, T):
            return None

    with pytest.raises(RuntimeError, match="holds no prepared prompt"):
        HardTokenSelector(6, budgets=TINY_BUDGETS).apply(NoProperty(), scored)
