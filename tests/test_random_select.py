"""
Tests for src/random_select.py (Stage 2B): the RandomSelect control.

Pure selection tests (no model) check the count, validity, ordering, reproducibility, independence from global random state and the
statistics of the draw.  Pipeline tests run the REAL LlavaRunner / RunnerScorer / LadpPipeline on the tiny random LLaVA (16 patches) and check
the same things HT is checked for: exactly K tokens, original positions by default (compact only when asked), tokens and indices of the same
scored result, the prompt-state check before every positioned generation, and refusal of stale results.

No GPU, no data, no checkpoint and no held-out split is used; nothing is trained or downloaded.
"""

import dataclasses
import json
import random
import sys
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
import src.random_select as rsel  # noqa: E402
from src.ht_selection import PRIMARY_BUDGET, SUPPORTED_BUDGETS, HardTokenSelector  # noqa: E402
from src.ladp_pipeline import HTStrategy, LadpPipeline, PipelineResult  # noqa: E402
from src.llava_runner import LlavaRunner  # noqa: E402
from src.loss_estimator import LossEstimator, NormStats, ReconstructionNet  # noqa: E402
from src.pipeline_results import result_to_record, retained_bytes, slim_result  # noqa: E402
from src.positioned_generation import PositionedResult, build_positions, generate_with_positions  # noqa: E402
from src.random_select import (RandomSelectStrategy, RandomSelector, prompt_key, random_strategy_from_config)  # noqa: E402
from src.relevance_scorer import CLIPRelevanceScorer  # noqa: E402
from src.score_engine import ScoreEngine  # noqa: E402
from src.score_integration import RunnerScorer  # noqa: E402
from _tiny_llava import N_PATCHES, tiny_inputs, tiny_llava  # noqa: E402

DV, DT, D = 32, 48, 16
GEN = {"max_new_tokens": 6, "do_sample": False}
SIZE_PX = 56
TINY_BUDGETS = (4, 6, 8, 10, 12)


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


def rnd(k=4, seed=0, mode="original"):
    return RandomSelectStrategy(RandomSelector(k, seed=seed, budgets=TINY_BUDGETS), mode)


def ht(k=4, mode="original"):
    return HTStrategy(HardTokenSelector(k, budgets=TINY_BUDGETS), mode)


class Recorder:
    """Records every check_prompt_state (pipeline + random_select) and generate_with_positions call, in order."""

    def __init__(self, monkeypatch):
        self.events = []
        real_gen = lp.generate_with_positions
        for mod, tag in ((lp, "check:pipeline"), (rsel, "check:random")):
            real = mod.check_prompt_state

            def check(runner, scored, _real=real, _tag=tag):
                self.events.append((_tag, scored))
                return _real(runner, scored)
            monkeypatch.setattr(mod, "check_prompt_state", check)

        def gen(runner, tokens, kept, mode="original", prepared=None, **kw):
            self.events.append(("generate", tokens.clone(), kept.clone(), mode, prepared))
            return real_gen(runner, tokens, kept, mode, prepared=prepared, **kw)
        monkeypatch.setattr(lp, "generate_with_positions", gen)

    def kinds(self):
        return [e[0] for e in self.events]


# ============================================================================ selection: count, validity, order
@pytest.mark.parametrize("k", SUPPORTED_BUDGETS)
def test_exactly_k_distinct_valid_ascending_indices_for_every_supported_budget(k):
    idx = RandomSelector(k, seed=3).select(576)
    assert idx.dtype == torch.long and idx.device.type == "cpu" and idx.dim() == 1 and idx.shape == (k,)
    assert idx.unique().numel() == k and int(idx.min()) >= 0 and int(idx.max()) < 576
    assert bool((idx[1:] > idx[:-1]).all())                                                # strictly ascending = sorted spatially


def test_the_default_budget_and_the_supported_budgets_are_the_ones_of_ht():
    assert RandomSelector(seed=1).k == PRIMARY_BUDGET == 144
    assert RandomSelector(seed=1).budgets == HardTokenSelector().budgets == SUPPORTED_BUDGETS == (144, 288, 384, 432, 504)
    for k in SUPPORTED_BUDGETS:
        assert RandomSelector(k, seed=1).k == HardTokenSelector(k).k == k


@pytest.mark.parametrize("bad", [0, -1, 100, 145, 576, 1000])
def test_unsupported_budgets_are_refused_exactly_like_ht(bad):
    with pytest.raises(ValueError, match="not a supported budget"):
        RandomSelector(bad, seed=0)
    with pytest.raises(ValueError, match="not a supported budget"):
        HardTokenSelector(bad)


@pytest.mark.parametrize("bad", [144.0, "144", None, True, [144]])
def test_non_integer_budget_types_are_refused_exactly_like_ht(bad):
    with pytest.raises(TypeError, match="must be an int"):
        RandomSelector(bad, seed=0)
    with pytest.raises(TypeError, match="must be an int"):
        HardTokenSelector(bad)


def test_a_budget_larger_than_the_number_of_patches_is_refused_like_ht():
    with pytest.raises(ValueError, match="exceeds the number of patches"):
        RandomSelector(144, seed=0).select(100)
    with pytest.raises(ValueError, match="exceeds the number of patches"):
        HardTokenSelector(144).select_from(torch.rand(100), torch.rand(100))
    assert RandomSelector(144, seed=0).select(144).tolist() == list(range(144))             # k == N keeps every patch


@pytest.mark.parametrize("n,exc,match", [(0, ValueError, "must be positive"), (-3, ValueError, "must be positive"),
                                         (1.5, TypeError, "must be an integer"), ("16", TypeError, "must be an integer"),
                                         (None, TypeError, "must be an integer"), (True, TypeError, "must be an integer"),
                                         ([16], TypeError, "must be an integer")])
def test_an_invalid_number_of_patches_is_refused(n, exc, match):
    with pytest.raises(exc, match=match):
        RandomSelector(1, seed=0, budgets=(1,)).select(n)                                   # k = 1 so that only the n check can refuse


def test_the_selection_is_a_subset_selection_k_of_n_for_edge_sizes():
    for n in (4, 5, 16, 17, 100):
        s = RandomSelector(4, seed=9, budgets=(4,)).select(n)
        assert s.numel() == 4 and set(s.tolist()) <= set(range(n)) and s.tolist() == sorted(set(s.tolist()))
    assert RandomSelector(4, seed=9, budgets=(4,)).select(4).tolist() == [0, 1, 2, 3]


# ============================================================================ the seed
@pytest.mark.parametrize("bad", [None, 1.5, "7", True, False, [1], 2 ** 64, -1])
def test_a_missing_or_invalid_seed_is_refused(bad):
    with pytest.raises((TypeError, ValueError)):
        RandomSelector(144, seed=bad)


def test_the_seed_is_required_explicit_no_default():
    with pytest.raises(TypeError):
        RandomSelector(144)                                                                 # no seed at all
    with pytest.raises(TypeError):
        RandomSelector(144, 5)                                                              # the seed is keyword-only


def test_the_same_seed_gives_the_same_selection_and_other_seeds_give_others():
    a, b = RandomSelector(144, seed=11), RandomSelector(144, seed=11)
    assert torch.equal(a.select(576), b.select(576)) and torch.equal(a.select(576), a.select(576))
    sels = {s: RandomSelector(144, seed=s).select(576).tolist() for s in range(8)}
    assert len({tuple(v) for v in sels.values()}) == 8
    assert RandomSelector(144, seed=2 ** 64 - 1).select(576).numel() == 144 and RandomSelector(144, seed=0).select(576).numel() == 144


def test_the_selection_is_pinned_to_known_values_in_this_environment():
    """Golden values for the Python this suite runs on (``random.Random.sample`` is deterministic per seed within one Python version; Python does
    not promise the same algorithm across versions).  A failure after a Python upgrade means the same seed now selects different patches: do not
    mix results across such environments, record ``sys.version`` with every run and re-run under the original one to reproduce."""
    s = RandomSelector(4, seed=0, budgets=(4,))
    assert s.select(16).tolist() == [1, 3, 9, 11]
    assert RandomSelector(4, seed=1, budgets=(4,)).select(16).tolist() == [0, 4, 12, 13]
    assert s.select(16, "a").tolist() == [1, 4, 6, 10] and s.select(16, 7).tolist() == [0, 2, 4, 12]
    big = RandomSelector(144, seed=42).select(576)
    assert big[:5].tolist() == [1, 2, 5, 10, 21] and big[-5:].tolist() == [536, 539, 541, 564, 570] and int(big.sum()) == 41667
    big0 = RandomSelector(144, seed=0).select(576)
    assert big0[:5].tolist() == [2, 5, 7, 8, 9] and int(big0.sum()) == 38201


def test_global_random_state_is_neither_used_nor_advanced():
    s = RandomSelector(144, seed=5)
    first = s.select(576, "q")
    random.seed(123), torch.manual_seed(456), np.random.seed(789)
    py, th, npy = random.getstate(), torch.get_rng_state(), np.random.get_state()[1].copy()
    for _ in range(3):
        again = s.select(576, "q")
    assert torch.equal(again, first)                                                       # unaffected by whatever the global state is
    random.seed(999), torch.manual_seed(111), np.random.seed(222)
    assert torch.equal(s.select(576, "q"), first)
    random.seed(123), torch.manual_seed(456), np.random.seed(789)
    s.select(576, "q")
    assert random.getstate() == py and torch.equal(torch.get_rng_state(), th) and (np.random.get_state()[1] == npy).all()   # not advanced


def test_the_key_changes_the_draw_and_the_same_key_repeats_it():
    s = RandomSelector(144, seed=1)
    draws = {k: s.select(576, k).tolist() for k in (b"", "a", "b", 0, 1, b"a")}
    assert draws["a"] == draws[b"a"]                                                       # str and bytes keys agree on the same text
    assert len({tuple(v) for k, v in draws.items() if k != b"a"}) == 5
    with pytest.raises(TypeError, match="key must be"):
        s.select(576, 1.5)
    with pytest.raises(TypeError, match="key must be"):
        s.select(576, True)
    with pytest.raises(TypeError, match="key must be"):
        s.select(576, None)


# ============================================================================ the draw is uniform
def test_every_patch_is_selected_with_probability_k_over_n():
    k, n, trials = 144, 576, 1500
    counts = torch.zeros(n)
    s = RandomSelector(k, seed=77)
    for i in range(trials):
        counts[s.select(n, i)] += 1
    freq = counts / trials
    assert abs(float(freq.mean()) - k / n) < 1e-9                                          # exactly k per draw
    assert float(freq.min()) > 0.17 and float(freq.max()) < 0.33                          # 0.25 +- ~4.5 sigma over 576 patches
    first_half, second_half = float(freq[:n // 2].mean()), float(freq[n // 2:].mean())
    assert abs(first_half - second_half) < 0.02                                            # no spatial bias between image halves


def test_it_does_not_always_choose_the_same_patches_as_ht_would():
    g = torch.Generator().manual_seed(0)
    S, L = torch.rand(576, generator=g), torch.rand(576, generator=g)
    top = HardTokenSelector(144).select_from(S, L)
    overlaps = [len(set(RandomSelector(144, seed=s).select(576).tolist()) & set(top.tolist())) / 144 for s in range(10)]
    assert 0.1 < sum(overlaps) / 10 < 0.4                                                  # chance level is 0.25, far from HT's own selection


# ============================================================================ prompt key
def test_prompt_key_depends_on_the_content_of_the_prompt_only():
    rs, runner = make()
    img = photo(5)
    p1 = runner.prepare(img, "q")
    k1 = prompt_key(p1)
    assert prompt_key(runner.prepare(img, "q")) == k1 and prompt_key(p1) == k1               # same image + question, even re-prepared
    assert isinstance(k1, bytes) and len(k1) == 32
    assert prompt_key(runner.prepare(img, "another question")) != k1
    assert prompt_key(runner.prepare(photo(6), "q")) != k1
    assert prompt_key(dataclasses.replace(p1, pixel_values=p1.pixel_values.to(torch.float32))) == k1
    half = p1.pixel_values.to(torch.float16)                                               # an fp16 prompt and the same values held as float32 agree
    assert prompt_key(dataclasses.replace(p1, pixel_values=half)) == prompt_key(dataclasses.replace(p1, pixel_values=half.to(torch.float32)))
    bumped = p1.pixel_values.clone()
    bumped[0, 0, 0, 0] += 1.0
    assert prompt_key(dataclasses.replace(p1, pixel_values=bumped)) != k1
    ids = p1.input_ids.clone()
    ids[0, 1] = (ids[0, 1] + 1) % 60
    assert prompt_key(dataclasses.replace(p1, input_ids=ids)) != k1


# ============================================================================ the strategy in the pipeline
def test_the_strategy_selects_exactly_k_tokens_like_ht_with_original_positions(monkeypatch):
    rs, runner = make()
    img = photo()
    for k in TINY_BUDGETS:
        res_r = LadpPipeline(runner, rs, rnd(k)).run(img, "q")
        res_h = LadpPipeline(runner, rs, ht(k)).run(img, "q")
        p = runner.current_prompt
        assert res_r.strategy == "random" and res_r.n_visual_tokens == res_h.n_visual_tokens == int(res_r.kept.numel()) == k
        assert res_r.position_mode == res_h.position_mode == "original"
        assert isinstance(res_r.detail, PositionedResult) and res_r.detail.n_prompt_tokens == res_h.detail.n_prompt_tokens == p.prompt_len - N_PATCHES + k
        assert res_r.detail.first_new_position == res_h.detail.first_new_position == p.prompt_len
        assert res_r.kept.unique().numel() == k and bool((res_r.kept[1:] > res_r.kept[:-1]).all()) and int(res_r.kept.max()) < N_PATCHES
        pos, first = build_positions(p, res_r.kept, "original")
        assert torch.equal(res_r.detail.positions, pos[0]) and res_r.detail.first_new_position == first
        assert [int(x) for x in res_r.detail.positions[p.image_start:p.image_start + k]] == [p.image_start + int(i) for i in res_r.kept]
        assert int(res_r.detail.positions[-1]) == p.prompt_len - 1                         # the text after the image keeps its positions


def test_the_answer_equals_a_direct_positioned_generation_from_the_same_indices():
    rs, runner = make()
    img = photo(2)
    res = LadpPipeline(runner, rs, rnd(6, seed=3)).run(img, "q")
    scored = rs.score(img, "q")
    expected = RandomSelector(6, seed=3, budgets=TINY_BUDGETS).select_for_prompt(runner.current_prompt, N_PATCHES)
    direct = generate_with_positions(runner, scored.T[expected], expected, "original")
    assert torch.equal(res.kept, expected) and torch.equal(res.token_ids, direct.token_ids) and res.answer == direct.text


def test_compact_positions_only_when_asked_and_the_default_is_original():
    assert RandomSelectStrategy(RandomSelector(144, seed=1)).position_mode == "original"
    rs, runner = make()
    img = photo(4)
    res = LadpPipeline(runner, rs, rnd(6, mode="compact")).run(img, "q")
    assert res.position_mode == "compact" and res.detail.first_new_position == runner.current_prompt.prompt_len - N_PATCHES + 6
    for bad in ("shifted", "", None, 1, "Original"):
        with pytest.raises(ValueError, match="position_mode"):
            RandomSelectStrategy(RandomSelector(144, seed=1), bad)
    with pytest.raises(TypeError, match="RandomSelector"):
        RandomSelectStrategy(HardTokenSelector())
    with pytest.raises(TypeError, match="RandomSelector"):
        RandomSelectStrategy(None)


def test_all_tokens_kept_equals_the_baseline_in_both_modes():
    rs, runner = make()
    img = photo(5)
    base = LadpPipeline(runner, None, lp.BaselineStrategy()).run(img, "q")
    for mode in ("original", "compact"):
        s = RandomSelectStrategy(RandomSelector(16, seed=2, budgets=(16,)), mode)
        res = LadpPipeline(runner, rs, s).run(img, "q")
        assert res.kept.tolist() == list(range(16)) and torch.equal(res.token_ids, base.token_ids), mode


# ============================================================================ reproducibility through the pipeline
def test_the_same_image_question_and_seed_always_give_the_same_selection_whatever_ran_before():
    rs, runner = make()
    img_a, img_b = photo(10), photo(11)
    pipe = LadpPipeline(runner, rs, rnd(6, seed=7))
    first = pipe.run(img_a, "qa")
    for other in range(5):                                                                 # other samples in between (a resume, a different order)
        pipe.run(photo(20 + other), "other")
    again = pipe.run(img_a, "qa")
    fresh = LadpPipeline(runner, rs, rnd(6, seed=7)).run(img_a, "qa")                      # another pipeline object, same seed
    assert torch.equal(first.kept, again.kept) and torch.equal(first.kept, fresh.kept)
    assert torch.equal(first.token_ids, again.token_ids) and first.answer == fresh.answer
    reversed_order = LadpPipeline(runner, rs, rnd(6, seed=7))
    r_b = reversed_order.run(img_b, "qb")
    r_a = reversed_order.run(img_a, "qa")
    assert torch.equal(r_a.kept, first.kept) and not torch.equal(r_b.kept, first.kept)


def test_different_seeds_images_and_questions_give_different_selections():
    rs, runner = make()
    img = photo(10)
    base = LadpPipeline(runner, rs, rnd(6, seed=7)).run(img, "q").kept
    other_seed = {tuple(LadpPipeline(runner, rs, rnd(6, seed=s)).run(img, "q").kept.tolist()) for s in range(8, 16)}
    assert len(other_seed | {tuple(base.tolist())}) > 4
    by_question = {tuple(LadpPipeline(runner, rs, rnd(6, seed=7)).run(img, f"question {i}").kept.tolist()) for i in range(10)}
    by_image = {tuple(LadpPipeline(runner, rs, rnd(6, seed=7)).run(photo(30 + i), "q").kept.tolist()) for i in range(10)}
    assert len(by_question) > 3 and len(by_image) > 3


def test_the_selection_ignores_the_priority_scores_and_reads_only_the_number_of_patches():
    rs, runner = make()
    img = photo(12)
    scored = rs.score(img, "q")
    g = torch.Generator().manual_seed(1)
    changed = dataclasses.replace(scored, scores=dataclasses.replace(scored.scores, S=torch.rand(N_PATCHES, generator=g), L=torch.rand(N_PATCHES, generator=g)))
    pipe = LadpPipeline(runner, rs, rnd(6, seed=4))
    assert torch.equal(pipe.run_scored(scored).kept, pipe.run_scored(changed).kept)
    ht_a, ht_b = LadpPipeline(runner, rs, ht(6)).run_scored(scored).kept, LadpPipeline(runner, rs, ht(6)).run_scored(changed).kept
    assert not torch.equal(ht_a, ht_b)                                                     # while HT does follow the scores


def test_it_does_not_change_the_global_random_state_during_a_run():
    rs, runner = make()
    img = photo(13)
    scored = rs.score(img, "q")
    random.seed(5), torch.manual_seed(6), np.random.seed(7)
    py, th = random.getstate(), torch.get_rng_state()
    LadpPipeline(runner, rs, rnd(6)).run_scored(scored)
    assert random.getstate() == py and torch.equal(torch.get_rng_state(), th)


# ============================================================================ the safeguard (as for HT)
def test_check_prompt_state_runs_before_every_positioned_generation_and_all_come_from_the_same_scored_object(monkeypatch):
    rs, runner = make()
    img = photo(14)
    scored = rs.score(img, "q")
    rec = Recorder(monkeypatch)
    res = LadpPipeline(runner, rs, rnd(6, seed=2)).run_scored(scored)
    assert rec.kinds() == ["check:pipeline", "check:random", "check:pipeline", "generate"]      # central, strategy, HT's own, then generation
    *checks, gen = rec.events
    assert all(c[1] is scored for c in checks)
    _, tokens, kept, mode, prepared = gen
    expected = RandomSelector(6, seed=2, budgets=TINY_BUDGETS).select_for_prompt(runner.current_prompt, N_PATCHES)
    assert torch.equal(kept, expected) and torch.equal(res.kept, expected) and torch.equal(tokens, scored.T[expected])
    assert prepared is runner.current_prompt and mode == "original"
    rec.events.clear()
    LadpPipeline(runner, rs, rnd(6, seed=2)).run(img, "q2")
    LadpPipeline(runner, rs, rnd(6, seed=2)).run(photo(15), "q3")
    assert rec.kinds() == ["check:pipeline", "check:random", "check:pipeline", "generate"] * 2


def test_a_modified_copy_of_a_scored_result_uses_its_own_tokens(monkeypatch):
    rs, runner = make()
    img = photo(16)
    a = rs.score(img, "q")
    g = torch.Generator().manual_seed(3)
    b = dataclasses.replace(a, T=torch.randn(a.T.shape, generator=g) * a.T.std())
    rec = Recorder(monkeypatch)
    pipe = LadpPipeline(runner, rs, rnd(6, seed=1))
    for scored in (a, b, a):
        rec.events.clear()
        pipe.run_scored(scored)
        gen = rec.events[-1]
        assert torch.equal(gen[1], scored.T[gen[2]])                                       # tokens are rows of THIS scored.T at THESE indices


def test_a_stale_result_is_refused_before_anything_is_selected_or_generated(monkeypatch):
    rs, runner = make()
    stale = rs.score(photo(), "q1")
    rs.score(photo(1), "q2")
    rec = Recorder(monkeypatch)
    calls = []
    real = RandomSelector.select
    monkeypatch.setattr(RandomSelector, "select", lambda self, *a, **k: (calls.append(1), real(self, *a, **k))[1])
    for mode in ("original", "compact"):
        with pytest.raises(RuntimeError, match="Stale scored result"):
            LadpPipeline(runner, rs, rnd(6, mode=mode)).run_scored(stale)
    assert "generate" not in rec.kinds() and calls == []
    with pytest.raises(RuntimeError, match="Stale scored result"):
        rnd(6).run(runner, stale)                                                         # even without the pipeline's central check
    assert "generate" not in rec.kinds() and calls == []


def test_a_scored_result_without_a_prompt_reference_cannot_be_used():
    rs, runner = make()
    orphan = dataclasses.replace(rs.score(photo(), "q"), prepared_ref=None)
    with pytest.raises(RuntimeError, match="no prepared prompt"):
        LadpPipeline(runner, rs, rnd(6)).run_scored(orphan)
    with pytest.raises(RuntimeError, match="no prepared prompt"):
        rnd(6).run(runner, orphan)


def test_a_budget_larger_than_the_scored_patches_fails_after_the_check_and_before_generation(monkeypatch):
    rs, runner = make()
    scored = rs.score(photo(), "q")
    pipe = LadpPipeline(runner, rs, RandomSelectStrategy(RandomSelector(144, seed=0)))
    rec = Recorder(monkeypatch)
    with pytest.raises(ValueError, match="exceeds the number of patches"):
        pipe.run_scored(scored)
    assert "generate" not in rec.kinds()


def test_it_uses_the_same_guarded_call_as_ht_and_adds_no_second_positioned_call():
    import inspect
    assert "generate_with_positions(" not in inspect.getsource(rsel).replace("``generate_with_positions``", "")       # only HT's guarded call is used
    assert rsel._lp._generate_ht is lp._generate_ht
    assert inspect.getsource(lp).count("generate_with_positions(") == 1


# ============================================================================ Stage 2A integration (slimming and records)
def test_random_results_slim_and_serialise_like_any_other_result():
    rs, runner = make()
    img = photo(17)
    res = LadpPipeline(runner, rs, rnd(6, seed=5)).run(img, "q")
    slim = slim_result(res)
    assert slim.strategy == "random" and torch.equal(slim.kept, res.kept) and slim.detail.kind == "PositionedResult"
    assert retained_bytes(slim) < 1024 and slim.params == {"k": 6, "seed": 5, "position_mode": "original"}
    rec = result_to_record(res)
    assert rec == result_to_record(slim) and rec["kept"] == res.kept.tolist() and rec["params"]["seed"] == 5
    json.dumps(rec, allow_nan=False)


# ============================================================================ configuration
def cfg(**strategy):
    return {"strategy": {"name": "random_select", "seed": 3, **strategy}}


@pytest.mark.parametrize("name", ["random_select", "random_k", "random", "RANDOM_SELECT"])
def test_config_names(name):
    s = random_strategy_from_config({"strategy": {"name": name, "seed": 1}})
    assert isinstance(s, RandomSelectStrategy) and s.selector.k == 144 and s.selector.seed == 1 and s.position_mode == "original"


@pytest.mark.parametrize("k", SUPPORTED_BUDGETS)
def test_config_budgets_follow_ht(k):
    assert random_strategy_from_config(cfg(top_k=k)).selector.k == k


def test_config_position_mode_and_explicit_values():
    assert random_strategy_from_config(cfg(position_mode="compact")).position_mode == "compact"
    assert random_strategy_from_config(cfg(position_mode=None)).position_mode == "original"
    with pytest.raises(ValueError, match="position_mode"):
        random_strategy_from_config(cfg(position_mode="oops"))
    assert random_strategy_from_config(cfg(seed=2 ** 40)).selector.seed == 2 ** 40
    assert random_strategy_from_config({"strategy": {"name": "random", "seed": np.int64(9)}}).selector.seed == 9


@pytest.mark.parametrize("c,exc,match", [
    (None, TypeError, "mapping"), ([], TypeError, "mapping"), ({}, ValueError, "strategy"), ({"strategy": "random"}, ValueError, "strategy"),
    ({"strategy": {"seed": 1}}, ValueError, "RandomSelect"), ({"strategy": {"name": "ht", "seed": 1}}, ValueError, "RandomSelect"),
    ({"strategy": {"name": "hard_threshold"}}, ValueError, "RandomSelect"), ({"strategy": {"name": None, "seed": 1}}, ValueError, "RandomSelect"),
    ({"strategy": {"name": ["random", "ht"], "seed": 1}}, ValueError, "RandomSelect"),
    ({"strategy": {"name": "random"}}, ValueError, "seed is required"), ({"strategy": {"name": "random", "seed": None}}, ValueError, "seed is required"),
    ({"strategy": {"name": "random", "seed": True}}, TypeError, "seed must be an integer"),
    ({"strategy": {"name": "random", "seed": 1.5}}, TypeError, "seed must be an integer"),
    ({"strategy": {"name": "random", "seed": "7"}}, TypeError, "seed must be an integer"),
    ({"strategy": {"name": "random", "seed": -1}}, ValueError, "seed must be in"),
])
def test_invalid_configurations_are_refused(c, exc, match):
    with pytest.raises(exc, match=match):
        random_strategy_from_config(c)


@pytest.mark.parametrize("bad", [144.9, 144.0, "144", True, False, None, [144], 2 ** 0.5])
def test_top_k_must_be_a_real_integer(bad):
    with pytest.raises(TypeError, match="strategy.top_k must be an integer"):
        random_strategy_from_config({"strategy": {"name": "random", "seed": 1, "top_k": bad}})


@pytest.mark.parametrize("bad", [0, -144, 100, 575, 576])
def test_unsupported_integer_budgets_follow_ht(bad):
    with pytest.raises(ValueError, match="not a supported budget"):
        random_strategy_from_config(cfg(top_k=bad))


@pytest.mark.parametrize("c", [
    {"strategy": {"name": "random", "seed": 1, "sr": {"gamma": 0.5}}}, {"strategy": {"name": "random", "seed": 1, "hrr": {"side": 2}}},
    {"strategy": {"name": "random", "seed": 1, "extra": 1}},
    {"strategy": {"name": "random", "seed": 1}, "seed": 5}, {"strategy": {"name": "random", "seed": 1}, "top_k": 144},
    {"strategy": {"name": "random", "seed": 1}, "position_mode": "compact"},
    {"strategy": {"name": "random", "seed": 1}, "sr": {"gamma": 0.5}}, {"strategy": {"name": "random", "seed": 1}, "hrr": {"side": 2}},
    {"strategy": {"name": "random", "seed": 1}, "hard_threshold": {"top_k": 144}}, {"strategy": {"name": "random", "seed": 1}, "random_select": {"seed": 2}},
])
def test_a_configuration_that_would_combine_strategies_or_ignore_a_key_is_refused(c):
    with pytest.raises(ValueError, match="separate alternatives|one strategy per run|top-level key"):
        random_strategy_from_config(c)


def test_the_ignored_top_level_keys_cover_every_strategy_name_of_the_pipeline():
    assert (set(lp._NAME_TO_STRATEGY) - set(rsel._SECTIONS)) <= rsel._STRAY_TOP_LEVEL         # no drift against the pipeline's own list
    assert set(rsel.CONFIG_NAMES) <= rsel._STRAY_TOP_LEVEL


def test_unrelated_top_level_sections_of_the_project_configs_are_fine():
    c = {"model": {"name": "x"}, "clip": {}, "loss": {"reconstructor": "mlp3_paper"}, "priority": {"alpha": 0.5},
         "checkpoints_dir": "checkpoints", "output_dir": "results", "strategy": {"name": "random_select", "seed": 0, "top_k": 288}}
    assert random_strategy_from_config(c).selector.k == 288


# ============================================================================ Stage 1 and Stage 2A are untouched
def test_the_pipeline_still_does_not_know_random_and_nothing_merged_mentions_it():
    import inspect
    assert lp.STRATEGIES == ("baseline", "identity", "ht", "sr", "hrr")
    with pytest.raises(ValueError, match="unknown strategy"):
        lp.strategy_from_config(make()[1], {"strategy": {"name": "random_select"}})
    for name in ("ladp_pipeline", "pipeline_results", "ht_selection", "sr_reweighting", "hrr_reencoding", "positioned_generation"):
        assert "random_select" not in inspect.getsource(sys.modules[f"src.{name}"]), name
    assert isinstance(rnd(), lp.Strategy) and rnd().needs_scores and rnd().name == "random"
    assert [f.name for f in dataclasses.fields(PipelineResult)] == ["strategy", "params", "answer", "token_ids", "n_visual_tokens",
                                                                    "position_mode", "kept", "detail"]


def test_the_module_imports_neither_pil_nor_yaml():
    import subprocess
    code = ("import sys; sys.path.insert(0, %r); import src.random_select as m; "
            "bad = [x for x in ('PIL', 'yaml') if x in sys.modules]; assert not bad, bad; print('ok')") % str(ROOT)
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr
