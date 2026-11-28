"""
Tests for src/ladp_pipeline.py (Stage 1, the pipeline core): ONE strategy per run, dispatched to the merged modules.

Everything runs on the CPU with the REAL LlavaRunner, RunnerScorer and the merged strategies (HT, SR, HRR, positioned
generation) on the tiny random LLaVA (56 px, 14-px patches = a 4 x 4 grid, 16 tokens per image).  Verified here:

* dispatch: baseline / identity / HT / SR / HRR each reach exactly their own merged code path and no other one;
* baseline: the pipeline's answer is the runner's own ``generate_baseline`` and nothing is scored;
* HT: original positions by default, compact only when asked, tokens / indices of the same scored result;
* the safeguard: ``check_prompt_state(runner, scored)`` runs before EVERY positioned-generation call, the tokens and
  indices come from that very ``scored`` object, and a stale or failing check generates nothing;
* configuration: aliases, defaults, and the refusal of anything that would combine strategies.

No GPU, no data, no checkpoint and no held-out split is used; nothing is trained or downloaded.
"""

import dataclasses
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import BatchFeature, CLIPImageProcessor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import src.ht_selection as ht_module  # noqa: E402
import src.ladp_pipeline as lp  # noqa: E402
import src.sr_reweighting as sr_module  # noqa: E402
from src.hrr_reencoding import HighResReencoder, HRRResult  # noqa: E402
from src.ht_selection import HardTokenSelector  # noqa: E402
from src.ladp_pipeline import (BaselineStrategy, HRRStrategy, HTStrategy, IdentityStrategy, LadpPipeline,  # noqa: E402
                               PipelineResult, SRStrategy, Strategy, as_strategy, strategy_from_config)
from src.llava_runner import LlavaRunner  # noqa: E402
from src.loss_estimator import LossEstimator, NormStats, ReconstructionNet  # noqa: E402
from src.positioned_generation import PositionedResult, build_positions, generate_with_positions  # noqa: E402
from src.relevance_scorer import CLIPRelevanceScorer  # noqa: E402
from src.score_engine import ScoreEngine  # noqa: E402
from src.score_integration import RunnerScorer  # noqa: E402
from src.sr_reweighting import SoftReweighter, SRResult  # noqa: E402
from _tiny_llava import N_PATCHES, tiny_inputs, tiny_llava  # noqa: E402

DV, DT, D = 32, 48, 16
GEN = {"max_new_tokens": 6, "do_sample": False}
SIZE_PX = 56
TINY_BUDGETS = (4, 6, 8, 10, 12)                      # stand-ins for 144 / 288 / 384 / 432 / 504 on 16 patches


# ============================================================================ fixtures
class TinyProcessor:
    """Stands in for LlavaProcessor: a REAL CLIPImageProcessor at 56 px; the prompt text decides the input ids."""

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
    """``(RunnerScorer, LlavaRunner)`` on the tiny model."""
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


def ht(k=4, mode="original"):
    return HTStrategy(HardTokenSelector(k, budgets=TINY_BUDGETS), mode)


def hrr(runner, **kw):
    kw.setdefault("side", 2)                                    # 2 x 2 windows of the 4 x 4 grid
    return HRRStrategy(HighResReencoder.for_runner(runner, **kw))


class Counter:
    """Counts calls of the paths a strategy may reach, so 'exactly its own path' can be asserted."""

    def __init__(self, monkeypatch, runner):
        self.calls = []
        for obj, attr, label in ((runner, "generate_baseline", "generate_baseline"), (runner, "generate_from_tokens", "generate_from_tokens"),
                                 (lp, "generate_with_positions", "generate_with_positions"), (lp, "check_prompt_state", "check_prompt_state"),
                                 (sr_module, "check_prompt_state", "check_prompt_state"),       # SR and HRR check through their own imports
                                 (ht_module, "check_prompt_state", "check_prompt_state"),
                                 (HardTokenSelector, "apply", "HT.apply"), (HardTokenSelector, "select", "HT.select"),
                                 (SoftReweighter, "apply", "SR.apply"), (SoftReweighter, "reweight", "SR.reweight"),
                                 (HighResReencoder, "apply", "HRR.apply"), (HighResReencoder, "select", "HRR.select")):
            self._wrap(monkeypatch, obj, attr, label)

    def _wrap(self, monkeypatch, obj, attr, label):
        real = getattr(obj, attr)
        calls = self.calls

        def spy(*a, **k):
            calls.append(label)
            return real(*a, **k)
        monkeypatch.setattr(obj, attr, spy)

    def count(self, label):
        return self.calls.count(label)

    def only(self, *labels):
        """Every recorded call is one of ``labels`` (and each of them at least once)."""
        return set(self.calls) == set(labels)


class NoScore:
    """A RunnerScorer stand-in that fails if anything is scored."""

    def __init__(self, runner):
        self.runner = runner

    def score(self, image, question):
        raise AssertionError("the baseline must not score anything")


# ============================================================================ construction: exactly one strategy
def test_every_strategy_is_a_strategy_subclass_with_its_name():
    rs, runner = make()
    assert [type(s).__name__ for s in (BaselineStrategy(), IdentityStrategy(), ht(), SRStrategy(SoftReweighter(gamma=0.5)), hrr(runner))] == \
           ["BaselineStrategy", "IdentityStrategy", "HTStrategy", "SRStrategy", "HRRStrategy"]
    assert [s.name for s in (BaselineStrategy(), IdentityStrategy(), ht(), SRStrategy(SoftReweighter(gamma=0.5)), hrr(runner))] == list(lp.STRATEGIES)
    assert all(isinstance(s, Strategy) for s in (BaselineStrategy(), IdentityStrategy(), ht()))


def test_bare_merged_objects_are_wrapped_and_nothing_else_is_accepted():
    rs, runner = make()
    assert isinstance(as_strategy(HardTokenSelector(4, budgets=TINY_BUDGETS)), HTStrategy)
    assert as_strategy(HardTokenSelector(4, budgets=TINY_BUDGETS)).position_mode == "original"
    assert isinstance(as_strategy(SoftReweighter(gamma=0.3)), SRStrategy)
    assert isinstance(as_strategy(HighResReencoder.for_runner(runner, side=2)), HRRStrategy)
    s = ht()
    assert as_strategy(s) is s
    for bad in (None, 1, "ht", object()):
        with pytest.raises(TypeError, match="not a strategy"):
            as_strategy(bad)


@pytest.mark.parametrize("combo", [
    lambda r: [HardTokenSelector(), SoftReweighter(gamma=0.5)],                 # HT + SR
    lambda r: (HardTokenSelector(), HighResReencoder.for_runner(r, side=2)),    # HT + HRR
    lambda r: {SoftReweighter(gamma=0.5), HighResReencoder.for_runner(r, side=2)},   # SR + HRR
    lambda r: [ht()], lambda r: {"ht": ht()}, lambda r: frozenset()])
def test_a_collection_of_strategies_is_refused_exactly_one_strategy_per_pipeline(combo):
    rs, runner = make()
    with pytest.raises(TypeError, match="exactly ONE strategy"):
        as_strategy(combo(runner))
    with pytest.raises(TypeError, match="exactly ONE strategy"):
        LadpPipeline(runner, rs, combo(runner))


def test_the_strategy_wrappers_only_accept_their_own_merged_object():
    rs, runner = make()
    with pytest.raises(TypeError, match="HardTokenSelector"):
        HTStrategy(SoftReweighter(gamma=0.5))
    with pytest.raises(TypeError, match="SoftReweighter"):
        SRStrategy(HardTokenSelector())
    with pytest.raises(TypeError, match="HighResReencoder"):
        HRRStrategy(SoftReweighter(gamma=0.5))
    with pytest.raises(TypeError, match="SoftReweighter"):
        SRStrategy(None)


def test_scorer_rules_baseline_needs_none_everything_else_needs_one_over_the_same_runner():
    rs, runner = make()
    LadpPipeline(runner, None, BaselineStrategy())                              # fine: nothing is scored
    for s in (IdentityStrategy(), ht(), SRStrategy(SoftReweighter(gamma=0.5)), hrr(runner)):
        with pytest.raises(ValueError, match="needs a RunnerScorer"):
            LadpPipeline(runner, None, s)
    _, other_runner = make()
    with pytest.raises(ValueError, match="different runner"):
        LadpPipeline(other_runner, rs, ht())                                    # scores would belong to another runner's prompt
    with pytest.raises(TypeError, match="score"):
        LadpPipeline(runner, object(), ht())


# ============================================================================ baseline
def test_baseline_is_the_runners_own_generate_baseline_and_scores_nothing(monkeypatch):
    rs, runner = make()
    img = photo()
    prepared = runner.prepare(img, "what is this?")
    direct = runner.generate_baseline(prepared)
    pipe = LadpPipeline(runner, NoScore(runner), BaselineStrategy())            # the scorer would raise if it were used
    c = Counter(monkeypatch, runner)
    res = pipe.run(img, "what is this?")
    assert isinstance(res, PipelineResult) and res.strategy == "baseline" and res.params == {}
    assert torch.equal(res.token_ids, direct.token_ids) and res.answer == direct.text
    assert res.n_visual_tokens == N_PATCHES and res.position_mode is None and res.kept is None
    assert c.only("generate_baseline")                                         # no token path, no selection, no safeguard needed


def test_baseline_without_any_scorer_equals_the_baseline_of_a_plain_runner():
    rs, runner = make()
    img = photo(3)
    res = LadpPipeline(runner, None, BaselineStrategy()).run(img, "q")
    plain = runner.generate_baseline(runner.prepare(img, "q"))
    assert torch.equal(res.token_ids, plain.token_ids) and res.answer == plain.text


def test_baseline_on_a_scored_result_is_checked_for_staleness_first(monkeypatch):
    rs, runner = make()
    scored = rs.score(photo(), "q1")
    pipe = LadpPipeline(runner, rs, BaselineStrategy())
    assert torch.equal(pipe.run_scored(scored).token_ids, runner.generate_baseline().token_ids)
    rs.score(photo(1), "q2")                                                    # another query is now the runner's prompt
    c = Counter(monkeypatch, runner)
    with pytest.raises(RuntimeError, match="Stale"):
        pipe.run_scored(scored)
    assert c.count("generate_baseline") == 0


def test_identity_equals_the_baseline_and_uses_the_token_path(monkeypatch):
    rs, runner = make()
    img = photo()
    pipe = LadpPipeline(runner, rs, IdentityStrategy())
    c = Counter(monkeypatch, runner)
    res = pipe.run(img, "q")
    calls = list(c.calls)                                                        # before the reference baseline below is generated
    base = runner.generate_baseline()
    assert res.strategy == "identity" and torch.equal(res.token_ids, base.token_ids) and res.n_visual_tokens == N_PATCHES
    assert set(calls) == {"check_prompt_state", "generate_from_tokens"} and calls.count("generate_from_tokens") == 1


# ============================================================================ HT
def test_ht_defaults_to_original_positions_and_compact_is_only_enabled_explicitly():
    assert HTStrategy().position_mode == "original" and lp.DEFAULT_POSITION_MODE == "original"
    assert HTStrategy(HardTokenSelector()).position_mode == "original"
    assert HTStrategy(position_mode="compact").position_mode == "compact"
    assert strategy_from_config(make()[1], {"strategy": {"name": "hard_threshold", "top_k": 144}}).position_mode == "original"
    assert strategy_from_config(make()[1], {"strategy": {"name": "hard_threshold", "top_k": 144, "position_mode": None}}).position_mode == "original"
    assert strategy_from_config(make()[1], {"strategy": {"name": "ht", "top_k": 144, "position_mode": "compact"}}).position_mode == "compact"


@pytest.mark.parametrize("bad", ["shifted", "", None, 1, "Original", ["original"]])
def test_an_unknown_position_mode_is_refused(bad):
    with pytest.raises(ValueError, match="position_mode"):
        HTStrategy(position_mode=bad)


def test_ht_original_positions_run_through_positioned_generation_only(monkeypatch):
    rs, runner = make()
    img = photo()
    pipe = LadpPipeline(runner, rs, ht(4))
    c = Counter(monkeypatch, runner)
    res = pipe.run(img, "q")
    p = runner.current_prompt
    assert res.strategy == "ht" and res.position_mode == "original" and res.params == {"k": 4, "position_mode": "original"}
    assert isinstance(res.detail, PositionedResult) and res.detail.position_mode == "original"
    assert res.n_visual_tokens == 4 == int(res.kept.numel()) and torch.equal(res.kept, torch.sort(res.kept).values)
    pos, first = build_positions(p, res.kept, "original")
    assert torch.equal(res.detail.positions, pos[0]) and res.detail.first_new_position == first == p.prompt_len
    assert [int(x) for x in res.detail.positions[p.image_start:p.image_start + 4]] == [p.image_start + int(i) for i in res.kept]
    assert int(res.detail.positions[-1]) == p.prompt_len - 1                       # the text after the image keeps its positions
    assert c.only("check_prompt_state", "HT.select", "generate_with_positions")   # not generate_from_tokens, not HardTokenSelector.apply
    assert c.count("generate_with_positions") == 1


def test_ht_selects_with_the_merged_selector_and_answers_like_a_direct_positioned_call():
    rs, runner = make()
    img = photo(2)
    res = LadpPipeline(runner, rs, ht(6)).run(img, "q")
    scored = rs.score(img, "q")
    kept = HardTokenSelector(6, budgets=TINY_BUDGETS).select(scored.scores)
    direct = generate_with_positions(runner, scored.T[kept], kept, "original")
    assert torch.equal(res.kept, kept) and torch.equal(res.token_ids, direct.token_ids) and res.answer == direct.text


def test_ht_compact_equals_the_existing_hard_token_selector_apply():
    rs, runner = make()
    img = photo(4)
    res = LadpPipeline(runner, rs, ht(6, "compact")).run(img, "q")
    scored = rs.score(img, "q")
    old = HardTokenSelector(6, budgets=TINY_BUDGETS).apply(runner, scored)         # the merged module's compact path
    assert res.position_mode == "compact" and torch.equal(res.kept, old.indices) and torch.equal(res.token_ids, old.token_ids)
    assert res.detail.first_new_position == runner.current_prompt.prompt_len - N_PATCHES + 6


def test_ht_with_every_token_equals_the_baseline_in_both_modes():
    rs, runner = make()
    img = photo(5)
    base = LadpPipeline(runner, None, BaselineStrategy()).run(img, "q")
    for mode in ("original", "compact"):
        s = HTStrategy(HardTokenSelector(16, budgets=(16,)), mode)
        assert torch.equal(LadpPipeline(runner, rs, s).run(img, "q").token_ids, base.token_ids), mode


def test_ht_original_and_compact_really_differ_in_the_logits_they_feed():
    rs, runner = make()
    img = photo(6)
    scored = rs.score(img, "q")
    a = lp._generate_ht(runner, scored, HardTokenSelector(4, budgets=TINY_BUDGETS), "original")[1]
    b = lp._generate_ht(runner, scored, HardTokenSelector(4, budgets=TINY_BUDGETS), "compact")[1]
    assert not torch.equal(a.positions, b.positions) and a.first_new_position != b.first_new_position


# ============================================================================ SR / HRR dispatch
def test_sr_runs_the_merged_soft_reweighter_only(monkeypatch):
    rs, runner = make()
    img = photo(7)
    sr = SoftReweighter(form="amplify", gamma=0.7)
    pipe = LadpPipeline(runner, rs, SRStrategy(sr))
    c = Counter(monkeypatch, runner)
    res = pipe.run(img, "q")
    assert res.strategy == "sr" and res.params == sr.describe() and isinstance(res.detail, SRResult)
    assert res.n_visual_tokens == N_PATCHES and res.position_mode is None and res.kept is None
    assert c.only("SR.apply", "SR.reweight", "check_prompt_state", "generate_from_tokens") and c.count("generate_from_tokens") == 1
    assert c.count("generate_with_positions") == 0 and c.count("HT.select") == 0 and c.count("HRR.select") == 0
    scored = rs.score(img, "q")
    direct = sr.apply(runner, scored)
    assert torch.equal(res.token_ids, direct.token_ids) and res.answer == direct.answer


def test_hrr_runs_the_merged_reencoder_only_and_keeps_its_defaults(monkeypatch):
    rs, runner = make()
    img = photo(8)
    h = HighResReencoder.for_runner(runner, side=2)
    assert h.n_crops == 1 and h.visual_tokens == 2 * N_PATCHES                  # one crop by default, a crop adds the full grid of tokens
    pipe = LadpPipeline(runner, rs, HRRStrategy(h))
    c = Counter(monkeypatch, runner)
    res = pipe.run(img, "q")
    assert res.strategy == "hrr" and res.params == h.describe() and isinstance(res.detail, HRRResult)
    assert res.n_visual_tokens == 2 * N_PATCHES and res.detail.n_extra == N_PATCHES
    assert c.only("HRR.apply", "HRR.select", "check_prompt_state", "generate_from_tokens")
    assert c.count("generate_with_positions") == 0 and c.count("SR.apply") == 0 and c.count("HT.select") == 0
    direct = HighResReencoder.for_runner(runner, side=2).apply(runner, rs.score(img, "q"), img)
    assert torch.equal(res.token_ids, direct.token_ids)


def test_hrr_two_crops_are_configurable_and_zero_crops_equal_the_baseline():
    rs, runner = make()
    img = photo(9)
    two = LadpPipeline(runner, rs, hrr(runner, n_crops=2)).run(img, "q")
    assert two.n_visual_tokens == 3 * N_PATCHES and two.detail.n_crops == 2
    zero = LadpPipeline(runner, rs, hrr(runner, n_crops=0)).run(img, "q")
    base = LadpPipeline(runner, None, BaselineStrategy()).run(img, "q")
    assert zero.n_visual_tokens == N_PATCHES and torch.equal(zero.token_ids, base.token_ids)


def test_hrr_needs_the_original_image_and_generates_nothing_without_it(monkeypatch):
    rs, runner = make()
    scored = rs.score(photo(), "q")
    pipe = LadpPipeline(runner, rs, hrr(runner))
    c = Counter(monkeypatch, runner)
    with pytest.raises(ValueError, match="needs the original image"):
        pipe.run_scored(scored)                                                  # image=None with one crop
    assert c.count("generate_from_tokens") == 0
    with pytest.raises(ValueError, match="does not match"):
        pipe.run_scored(scored, photo(99))                                      # another image
    assert c.count("generate_from_tokens") == 0


def test_exactly_one_strategy_reaches_its_own_path_per_run(monkeypatch):
    """Run all five strategies over ONE scored result: each touches only its own merged code, none touches another's."""
    rs, runner = make()
    img = photo(10)
    expect = {
        "baseline": {"generate_baseline", "check_prompt_state"},
        "identity": {"check_prompt_state", "generate_from_tokens"},
        "ht": {"check_prompt_state", "HT.select", "generate_with_positions"},
        "sr": {"SR.apply", "SR.reweight", "check_prompt_state", "generate_from_tokens"},
        "hrr": {"HRR.apply", "HRR.select", "check_prompt_state", "generate_from_tokens"},
    }
    strategies = [BaselineStrategy(), IdentityStrategy(), ht(), SRStrategy(SoftReweighter(gamma=0.5)), hrr(runner)]
    scored = rs.score(img, "q")
    for s in strategies:
        c = Counter(monkeypatch, runner)
        res = LadpPipeline(runner, rs, s).run_scored(scored, img)
        assert res.strategy == s.name and set(c.calls) == expect[s.name], (s.name, c.calls)
        monkeypatch.undo()


# ============================================================================ the positioned-generation safeguard
class Recorder:
    """Records check_prompt_state and generate_with_positions calls (in order) and forwards to the real ones."""

    def __init__(self, monkeypatch):
        self.events = []
        real_check, real_gen = lp.check_prompt_state, lp.generate_with_positions

        def check(runner, scored):
            self.events.append(("check", scored))
            return real_check(runner, scored)

        def gen(runner, tokens, kept, mode="original", prepared=None, **kw):
            self.events.append(("generate", tokens.clone(), kept.clone(), mode, prepared))
            return real_gen(runner, tokens, kept, mode, prepared=prepared, **kw)
        monkeypatch.setattr(lp, "check_prompt_state", check)
        monkeypatch.setattr(lp, "generate_with_positions", gen)

    def kinds(self):
        return [e[0] for e in self.events]


def test_check_prompt_state_runs_before_every_positioned_generation_call(monkeypatch):
    rs, runner = make()
    img = photo()
    rec = Recorder(monkeypatch)
    pipe = LadpPipeline(runner, rs, ht(4))
    pipe.run(img, "q1")
    pipe.run(img, "q2")
    pipe.run(photo(1), "q3")
    assert rec.kinds() == ["check", "check", "generate"] * 3                     # the central check, the local one, then the generation


def test_tokens_indices_and_prepared_prompt_come_from_the_same_scored_object(monkeypatch):
    rs, runner = make()
    img = photo(11)
    scored = rs.score(img, "q")
    rec = Recorder(monkeypatch)
    pipe = LadpPipeline(runner, rs, ht(6))
    res = pipe.run_scored(scored)
    assert rec.kinds() == ["check", "check", "generate"]
    (_, central), (_, checked), (_, tokens, kept, mode, prepared) = rec.events
    assert central is scored and checked is scored                               # both checks verified the object that was scored
    expected_kept = HardTokenSelector(6, budgets=TINY_BUDGETS).select(scored.scores)
    assert torch.equal(kept, expected_kept) and torch.equal(res.kept, expected_kept)
    assert torch.equal(tokens, scored.T[expected_kept])                          # rows of THIS scored.T at THESE indices
    assert prepared is scored.prepared is runner.current_prompt and mode == "original"


def test_a_modified_copy_of_a_scored_result_uses_its_own_tokens_and_scores_never_the_original_ones(monkeypatch):
    """Two scored objects of the SAME prompt state with different T and S: each run uses its own, nothing is mixed."""
    rs, runner = make()
    img = photo(12)
    a = rs.score(img, "q")
    g = torch.Generator().manual_seed(3)
    b = dataclasses.replace(a, T=torch.randn(a.T.shape, generator=g) * a.T.std(),
                            scores=dataclasses.replace(a.scores, S=torch.rand(N_PATCHES, generator=g), L=torch.rand(N_PATCHES, generator=g)))
    assert b.prepared_ref is a.prepared_ref and not torch.equal(a.T, b.T)
    rec = Recorder(monkeypatch)
    pipe = LadpPipeline(runner, rs, ht(6))
    for scored in (a, b, a):
        rec.events.clear()
        pipe.run_scored(scored)
        (_, central), (_, checked), (_, tokens, kept, _, _) = rec.events
        assert central is scored and checked is scored
        assert torch.equal(kept, HardTokenSelector(6, budgets=TINY_BUDGETS).select(scored.scores))
        assert torch.equal(tokens, scored.T[kept])


def test_a_stale_scored_result_is_refused_before_any_selection_or_generation(monkeypatch):
    rs, runner = make()
    stale = rs.score(photo(), "q1")
    rs.score(photo(1), "q2")                                                     # the runner now holds another prompt
    rec = Recorder(monkeypatch)
    c = Counter(monkeypatch, runner)
    for mode in ("original", "compact"):
        with pytest.raises(RuntimeError, match="Stale scored result"):
            LadpPipeline(runner, rs, ht(4, mode)).run_scored(stale)
    assert rec.kinds() == ["check", "check"]                                     # checked, never generated
    assert c.count("HT.select") == 0 and c.count("generate_with_positions") == 0 and c.count("generate_from_tokens") == 0


def test_preparing_the_same_image_and_question_again_also_makes_the_result_stale(monkeypatch):
    rs, runner = make()
    img = photo()
    scored = rs.score(img, "q")
    runner.prepare(img, "q")                                                     # a new state, even for the same query
    rec = Recorder(monkeypatch)
    with pytest.raises(RuntimeError, match="Stale"):
        LadpPipeline(runner, rs, ht(4)).run_scored(scored)
    assert "generate" not in rec.kinds()


def test_a_failing_check_stops_everything_even_if_the_scored_result_looks_fine(monkeypatch):
    rs, runner = make()
    scored = rs.score(photo(), "q")
    calls = []
    monkeypatch.setattr(lp, "check_prompt_state", lambda r, s: (_ for _ in ()).throw(RuntimeError("check failed")))
    monkeypatch.setattr(lp, "generate_with_positions", lambda *a, **k: calls.append(a))
    with pytest.raises(RuntimeError, match="check failed"):
        LadpPipeline(runner, rs, ht(4)).run_scored(scored)
    assert calls == []


def test_a_scored_result_without_a_prompt_reference_cannot_be_used():
    rs, runner = make()
    scored = rs.score(photo(), "q")
    orphan = dataclasses.replace(scored, prepared_ref=None)
    for s in (ht(4), IdentityStrategy(), BaselineStrategy(), SRStrategy(SoftReweighter(gamma=0.5)), hrr(runner)):
        with pytest.raises(RuntimeError, match="no prepared prompt"):
            LadpPipeline(runner, rs, s).run_scored(orphan, photo())


def test_inconsistent_scored_shapes_fail_after_the_check_and_before_generation(monkeypatch):
    rs, runner = make()
    scored = rs.score(photo(), "q")
    bad = dataclasses.replace(scored, T=scored.T[:8])                            # 8 token rows, 16 scores
    rec = Recorder(monkeypatch)
    with pytest.raises(ValueError, match="patches"):
        LadpPipeline(runner, rs, ht(4)).run_scored(bad)
    assert rec.kinds() == ["check", "check"]                                     # central + local check passed, then the shape error
    with pytest.raises(ValueError, match="2-D"):
        LadpPipeline(runner, rs, ht(4)).run_scored(dataclasses.replace(scored, T=scored.T[None]))
    assert "generate" not in rec.kinds()


def test_the_only_positioned_generation_call_in_the_module_is_the_guarded_one():
    import inspect
    src = inspect.getsource(lp)
    assert src.count("generate_with_positions(") == 1                            # exactly one call site in the whole module
    body = inspect.getsource(lp._generate_ht)
    assert body.index("check_prompt_state(runner, scored)") < body.index("selector.select(scores)") < body.index("generate_with_positions(")


# ============================================================================ the central prompt-state check (run_scored)
class Probe(Strategy):
    """A custom strategy that records when its ``run`` is entered and then answers from the baseline path."""

    name = "probe"

    def __init__(self, log=None):
        self.log = [] if log is None else log
        self.runs = []

    def run(self, runner, scored, image=None):
        self.log.append("run")
        self.runs.append(scored)
        gen = runner.generate_baseline()
        return PipelineResult("probe", {}, gen.text, gen.token_ids, N_PATCHES, None, None, gen)


def test_a_stale_result_is_rejected_for_a_custom_strategy_before_its_run_is_called(monkeypatch):
    rs, runner = make()
    stale = rs.score(photo(), "q1")
    rs.score(photo(1), "q2")                                                     # the runner now holds another prompt
    probe = Probe()
    c = Counter(monkeypatch, runner)
    with pytest.raises(RuntimeError, match="Stale scored result"):
        LadpPipeline(runner, rs, probe).run_scored(stale)
    assert probe.runs == [] and probe.log == []                                  # the strategy was never entered
    assert c.count("generate_baseline") == 0 and c.count("generate_from_tokens") == 0 and c.count("generate_with_positions") == 0


def test_a_fresh_result_reaches_a_custom_strategy_after_the_central_check_with_the_same_object(monkeypatch):
    rs, runner = make()
    scored = rs.score(photo(), "q")
    log = []
    real = lp.check_prompt_state
    monkeypatch.setattr(lp, "check_prompt_state", lambda r, s: (log.append(("check", s)), real(r, s))[1])
    probe = Probe(log)
    res = LadpPipeline(runner, rs, probe).run_scored(scored)
    assert log[0][0] == "check" and log[0][1] is scored and log[1] == "run" and len(log) == 2
    assert probe.runs == [scored] and res.strategy == "probe"


def test_run_goes_through_the_central_check_too_even_if_the_scorer_hands_back_a_stale_result(monkeypatch):
    rs, runner = make()
    stale = rs.score(photo(), "q1")
    rs.score(photo(1), "q2")

    class StaleScorer:
        def __init__(self, runner):
            self.runner = runner

        def score(self, image, question):
            return stale                                                         # a buggy / caching scorer returning an old result

    probe = Probe()
    with pytest.raises(RuntimeError, match="Stale scored result"):
        LadpPipeline(runner, StaleScorer(runner), probe).run(photo(2), "q3")
    assert probe.runs == []
    for s in (IdentityStrategy(), ht(4), SRStrategy(SoftReweighter(gamma=0.5)), hrr(runner)):
        c = Counter(monkeypatch, runner)
        with pytest.raises(RuntimeError, match="Stale scored result"):
            LadpPipeline(runner, StaleScorer(runner), s).run(photo(2), "q3")
        assert not {"generate_from_tokens", "generate_with_positions", "SR.apply", "HRR.apply", "HT.select"} & set(c.calls), (s.name, c.calls)
        monkeypatch.undo()


@pytest.mark.parametrize("which", ["baseline", "identity", "ht", "sr", "hrr", "custom"])
def test_the_central_check_runs_before_every_strategy_is_dispatched(monkeypatch, which):
    rs, runner = make()
    img = photo(15)
    strategy = {"baseline": BaselineStrategy, "identity": IdentityStrategy, "ht": ht, "custom": Probe,
                "sr": lambda: SRStrategy(SoftReweighter(gamma=0.5)), "hrr": lambda: hrr(runner)}[which]()
    scored = rs.score(img, "q")
    events = []
    real_check, real_run = lp.check_prompt_state, strategy.run
    monkeypatch.setattr(lp, "check_prompt_state", lambda r, s: (events.append("central_check"), real_check(r, s))[1])
    monkeypatch.setattr(strategy, "run", lambda *a, **k: (events.append("strategy.run"), real_run(*a, **k))[1])
    LadpPipeline(runner, rs, strategy).run_scored(scored, img)
    assert events[:2] == ["central_check", "strategy.run"]                       # nothing happens between the check and the dispatch
    stale = rs.score(photo(16), "other")                                         # now `scored` is stale
    events.clear()
    with pytest.raises(RuntimeError, match="Stale"):
        LadpPipeline(runner, rs, strategy).run_scored(scored, img)
    assert events == ["central_check"]                                           # refused before the strategy was entered
    assert stale is not scored


def test_a_result_with_no_prompt_reference_is_refused_centrally_for_a_custom_strategy():
    rs, runner = make()
    orphan = dataclasses.replace(rs.score(photo(), "q"), prepared_ref=None)
    probe = Probe()
    with pytest.raises(RuntimeError, match="no prepared prompt"):
        LadpPipeline(runner, rs, probe).run_scored(orphan)
    assert probe.runs == []


# ============================================================================ HT / baseline use the verified current prompt, not scored.prepared
def scored_like(scored):
    """Only the fields the check and the strategies need: NO ``prepared`` attribute."""
    return types.SimpleNamespace(T=scored.T, scores=scored.scores, prepared_ref=scored.prepared_ref)


def test_ht_works_on_a_scored_like_object_without_a_prepared_attribute_using_the_verified_current_prompt(monkeypatch):
    rs, runner = make()
    scored = rs.score(photo(17), "q")
    like = scored_like(scored)
    assert not hasattr(like, "prepared")
    rec = Recorder(monkeypatch)
    res = LadpPipeline(runner, rs, ht(6)).run_scored(like)
    (_, central), (_, checked), (_, tokens, kept, mode, prepared) = rec.events
    assert central is like and checked is like
    assert prepared is runner.current_prompt                                     # the verified current prompt, not an attribute of `like`
    assert torch.equal(kept, HardTokenSelector(6, budgets=TINY_BUDGETS).select(like.scores)) and torch.equal(tokens, like.T[kept])
    assert torch.equal(res.token_ids, LadpPipeline(runner, rs, ht(6)).run_scored(scored).token_ids)


def test_baseline_also_works_on_a_scored_like_object_without_a_prepared_attribute():
    rs, runner = make()
    scored = rs.score(photo(18), "q")
    res = LadpPipeline(runner, rs, BaselineStrategy()).run_scored(scored_like(scored))
    assert torch.equal(res.token_ids, runner.generate_baseline().token_ids)


def test_a_scored_like_object_is_still_refused_when_stale_or_without_a_reference(monkeypatch):
    rs, runner = make()
    scored = rs.score(photo(19), "q")
    like, orphan = scored_like(scored), types.SimpleNamespace(T=scored.T, scores=scored.scores, prepared_ref=None)
    with pytest.raises(RuntimeError, match="no prepared prompt"):
        LadpPipeline(runner, rs, ht(4)).run_scored(orphan)
    rs.score(photo(20), "q2")                                                    # `like` is now stale: check_prompt_state is not weakened
    rec = Recorder(monkeypatch)
    with pytest.raises(RuntimeError, match="Stale"):
        LadpPipeline(runner, rs, ht(4)).run_scored(like)
    assert "generate" not in rec.kinds()


# ============================================================================ the pipeline surface
def test_run_validates_the_question_and_leaves_the_runner_and_scored_result_untouched():
    rs, runner = make()
    with pytest.raises(TypeError, match="question"):
        LadpPipeline(runner, rs, ht()).run(photo(), 5)
    img = photo(13)
    scored = rs.score(img, "q")
    gen_before, prepared, T0 = dict(runner.generation), runner.current_prompt, scored.T.clone()
    pipe = LadpPipeline(runner, rs, ht(4))
    for _ in range(2):
        pipe.run_scored(scored)
    assert runner.generation == gen_before and runner.current_prompt is prepared and torch.equal(scored.T, T0)
    assert pipe.describe() == {"strategy": "ht", "k": 4, "position_mode": "original"}


def test_one_scoring_can_serve_several_strategies_in_turn():
    rs, runner = make()
    img = photo(14)
    scored = rs.score(img, "q")
    answers = {}
    for s in (IdentityStrategy(), ht(4), SRStrategy(SoftReweighter(gamma=0.5)), hrr(runner)):
        answers[s.name] = LadpPipeline(runner, rs, s).run_scored(scored, img)
    assert set(answers) == {"identity", "ht", "sr", "hrr"} and all(isinstance(r, PipelineResult) for r in answers.values())


# ============================================================================ configuration
@pytest.mark.parametrize("name,cls", [("baseline", BaselineStrategy), ("identity", IdentityStrategy), ("hard_threshold", HTStrategy),
                                      ("hard_token_selection", HTStrategy), ("ht", HTStrategy), ("HT", HTStrategy),
                                      ("soft_reweight", SRStrategy), ("soft_reweighting", SRStrategy), ("soft_re_weighting", SRStrategy),
                                      ("sr", SRStrategy), ("highres_reencode", HRRStrategy), ("high_res_reencode", HRRStrategy),
                                      ("hrr", HRRStrategy)])
def test_config_dispatch_by_name(name, cls):
    rs, runner = make()
    cfg = {"strategy": {"name": name}}
    if cls is SRStrategy:
        cfg["strategy"]["sr"] = {"form": "amplify", "gamma": 0.5}
    if cls is HRRStrategy:
        cfg["strategy"]["hrr"] = {"side": 2}
    s = strategy_from_config(runner, cfg)
    assert type(s) is cls
    assert isinstance(LadpPipeline.from_config(runner, rs, cfg).strategy, cls)


def test_every_accepted_name_is_also_accepted_by_the_merged_modules_own_from_config():
    """The aliases here are the merged modules' own: the two lists cannot drift apart."""
    for name in lp._NAMES["ht"]:
        HardTokenSelector.from_config({"strategy": {"name": name, "top_k": 144}})
    for name in lp._NAMES["sr"]:
        SoftReweighter.from_config({"strategy": {"name": name, "sr": {"form": "amplify", "gamma": 0.5}}})
    for name in lp._NAMES["hrr"]:
        HighResReencoder.from_config({"strategy": {"name": name, "hrr": {"side": 2}}}, grid=4, patch=14)


def test_config_values_reach_the_merged_modules_unchanged():
    rs, runner = make()
    h = strategy_from_config(runner, {"strategy": {"name": "hrr", "hrr": {"crops": 2, "side": 2, "region": "center", "margin": 0}}}).reencoder
    assert (h.n_crops, h.side, h.region, h.grid, h.patch) == (2, 2, "center", 4, 14)
    assert HighResReencoder.for_runner(runner, side=2).n_crops == 1                  # default stays one crop
    sr = strategy_from_config(runner, {"strategy": {"name": "sr", "sr": {"form": "attenuate", "w_min": 0.6, "renorm_mean_norm": True}}}).reweighter
    assert sr.describe() == {"form": "attenuate", "gamma": None, "w_min": 0.6, "renorm_mean_norm": True}
    assert strategy_from_config(runner, {"strategy": {"name": "hard_threshold", "top_k": 288}}).selector.k == 288


@pytest.mark.parametrize("cfg,exc,match", [
    (None, TypeError, "mapping"), ([], TypeError, "mapping"), ("ht", TypeError, "mapping"),
    ({}, ValueError, "strategy"), ({"strategy": None}, ValueError, "strategy"), ({"strategy": "ht"}, ValueError, "strategy"),
    ({"strategy": {}}, ValueError, "string naming ONE"), ({"strategy": {"name": None}}, ValueError, "string naming ONE"),
    ({"strategy": {"name": ["ht", "sr"]}}, ValueError, "string naming ONE"), ({"strategy": {"name": 7}}, ValueError, "string naming ONE"),
    ({"strategy": {"name": "ht+sr"}}, ValueError, "unknown strategy"), ({"strategy": {"name": "ht,hrr"}}, ValueError, "unknown strategy"),
    ({"strategy": {"name": "random_k"}}, ValueError, "unknown strategy"), ({"strategy": {"name": "magic"}}, ValueError, "unknown strategy"),
])
def test_invalid_strategy_configuration_is_refused(cfg, exc, match):
    with pytest.raises(exc, match=match):
        strategy_from_config(make()[1], cfg)


@pytest.mark.parametrize("cfg", [
    {"strategy": {"name": "hard_threshold", "top_k": 144, "sr": {"gamma": 0.5}}},          # HT + an SR section
    {"strategy": {"name": "hard_threshold", "top_k": 144, "hrr": {"side": 2}}},           # HT + an HRR section
    {"strategy": {"name": "sr", "sr": {"gamma": 0.5}, "hrr": {"side": 2}}},               # SR + an HRR section
    {"strategy": {"name": "sr", "sr": {"gamma": 0.5}, "top_k": 144}},                      # SR + HT's budget
    {"strategy": {"name": "hrr", "hrr": {"side": 2}, "sr": {"gamma": 0.5}}},              # HRR + an SR section
    {"strategy": {"name": "hrr", "hrr": {"side": 2}, "position_mode": "compact"}},       # position mode belongs to HT only
    {"strategy": {"name": "baseline", "top_k": 144}}, {"strategy": {"name": "identity", "hrr": {}}},
    {"strategy": {"name": "hard_threshold", "top_k": 144}, "sr": {"form": "amplify", "gamma": 0.5}},     # a top-level section of another strategy
    {"strategy": {"name": "hard_threshold", "top_k": 144}, "hrr": {"side": 2}},
    {"strategy": {"name": "sr", "sr": {"gamma": 0.5}}, "hrr": {"side": 2}},
    {"strategy": {"name": "hrr", "hrr": {"side": 2}}, "sr": {"gamma": 0.5}},
])
def test_a_configuration_that_would_combine_strategies_is_refused(cfg):
    with pytest.raises(ValueError, match="separate alternatives|one strategy per run"):
        strategy_from_config(make()[1], cfg)


def test_the_merged_modules_own_validation_still_applies_to_their_sections():
    rs, runner = make()
    with pytest.raises(ValueError, match="gamma"):
        strategy_from_config(runner, {"strategy": {"name": "sr", "sr": {"form": "amplify", "gamma": 1.5}}})          # report range [0, 1]
    with pytest.raises(ValueError, match="unknown hrr config key"):
        strategy_from_config(runner, {"strategy": {"name": "hrr", "hrr": {"crop": 1}}})
    with pytest.raises(ValueError, match="not a supported budget"):
        strategy_from_config(runner, {"strategy": {"name": "ht", "top_k": 100}})
    with pytest.raises(ValueError, match="position_mode"):
        strategy_from_config(runner, {"strategy": {"name": "ht", "top_k": 144, "position_mode": "oops"}})


def test_the_pipeline_does_not_know_a_random_k_strategy_yet():
    assert "random" not in " ".join(lp.STRATEGIES) and lp.STRATEGIES == ("baseline", "identity", "ht", "sr", "hrr")
    with pytest.raises(ValueError, match="unknown strategy"):
        strategy_from_config(make()[1], {"strategy": {"name": "random_select"}})


# ============================================================================ configuration: nothing is ignored silently
def test_a_top_level_position_mode_is_refused_instead_of_being_ignored():
    rs, runner = make()
    for name in ("hard_threshold", "ht"):
        with pytest.raises(ValueError, match=r"top-level key\(s\) \['position_mode'\]"):
            strategy_from_config(runner, {"strategy": {"name": name, "top_k": 144}, "position_mode": "compact"})
    with pytest.raises(ValueError, match="position_mode"):
        strategy_from_config(runner, {"strategy": {"name": "sr", "sr": {"gamma": 0.5}}, "position_mode": "original"})
    with pytest.raises(ValueError, match="position_mode"):
        strategy_from_config(runner, {"strategy": {"name": "baseline"}, "position_mode": None})
    ok = strategy_from_config(runner, {"strategy": {"name": "ht", "top_k": 144, "position_mode": "compact"}})
    assert ok.position_mode == "compact"                                         # the supported place for it


@pytest.mark.parametrize("key", ["top_k", "hard_threshold", "hard_token_selection", "ht", "soft_reweight", "soft_reweighting",
                                 "soft_re_weighting", "highres_reencode", "high_res_reencode", "baseline", "identity"])
def test_other_strategy_related_top_level_keys_are_refused(key):
    rs, runner = make()
    with pytest.raises(ValueError, match="top-level key"):
        strategy_from_config(runner, {"strategy": {"name": "ht", "top_k": 144}, key: {"anything": 1}})
    with pytest.raises(ValueError, match="top-level key"):
        strategy_from_config(runner, {"strategy": {"name": "sr", "sr": {"gamma": 0.5}}, key: 144})


def test_unrelated_top_level_sections_of_the_real_project_configs_are_still_fine():
    rs, runner = make()
    cfg = {"model": {"name": "x"}, "clip": {}, "loss": {"reconstructor": "mlp3_paper"}, "priority": {"alpha": 0.5}, "relevance": {},
           "checkpoints_dir": "checkpoints", "output_dir": "results", "strategy": {"name": "hard_threshold", "top_k": 144}}
    assert strategy_from_config(runner, cfg).selector.k == 144


@pytest.mark.parametrize("bad", [144.9, 144.0, 1e2, "144", " 144", True, False, None, [144], (144,), {"k": 144}, 2 ** 0.5])
def test_top_k_must_be_a_real_integer_no_implicit_conversion(bad):
    rs, runner = make()
    with pytest.raises(TypeError, match="strategy.top_k must be an integer"):
        strategy_from_config(runner, {"strategy": {"name": "hard_threshold", "top_k": bad}})
    with pytest.raises(TypeError, match="strategy.top_k"):
        LadpPipeline.from_config(runner, rs, {"strategy": {"name": "ht", "top_k": bad}})


@pytest.mark.parametrize("k", [144, 288, 384, 432, 504])
def test_every_integer_budget_the_merged_ht_module_supports_is_still_accepted(k):
    rs, runner = make()
    s = strategy_from_config(runner, {"strategy": {"name": "hard_threshold", "top_k": k}})
    assert s.selector.k == k and isinstance(s.selector.k, int) and s.position_mode == "original"


def test_numpy_integers_are_integers_and_an_absent_top_k_is_the_merged_default():
    rs, runner = make()
    assert strategy_from_config(runner, {"strategy": {"name": "ht", "top_k": np.int64(288)}}).selector.k == 288
    assert strategy_from_config(runner, {"strategy": {"name": "ht"}}).selector.k == 144               # PRIMARY_BUDGET of the merged module
    for bad in (0, -144, 100, 575, 576, 10 ** 6):
        with pytest.raises(ValueError, match="not a supported budget"):
            strategy_from_config(runner, {"strategy": {"name": "ht", "top_k": bad}})                # the merged module's own range check


@pytest.mark.parametrize("cfg", [
    {"strategy": {"name": "sr", "sr": {"gamma": 0.5}}, "sr": {"form": "amplify", "gamma": 0.9}},                   # given in two places
    {"strategy": {"name": "sr", "sr": {}}, "sr": {"form": "amplify", "gamma": 0.9}},                              # the merged SR would silently use the outer one
    {"strategy": {"name": "sr", "sr": None}, "sr": {"form": "amplify", "gamma": 0.9}},
    {"strategy": {"name": "hrr", "hrr": {"side": 2}}, "hrr": {"side": 3}},
    {"strategy": {"name": "hrr", "hrr": {}}, "hrr": {"side": 3}},
])
def test_a_section_given_twice_is_refused_because_the_merged_module_would_silently_prefer_one(cfg):
    with pytest.raises(ValueError, match="given twice"):
        strategy_from_config(make()[1], cfg)


@pytest.mark.parametrize("cfg", [
    {"strategy": {"name": "sr", "sr": "amplify"}}, {"strategy": {"name": "sr", "sr": [0.5]}}, {"strategy": {"name": "sr", "sr": 0.5}},
    {"strategy": {"name": "sr"}, "sr": [1, 2]}, {"strategy": {"name": "hrr", "hrr": "x"}}, {"strategy": {"name": "hrr"}, "hrr": 3},
])
def test_a_strategy_section_that_is_not_a_mapping_is_a_clear_type_error(cfg):
    with pytest.raises(TypeError, match="must be a mapping"):
        strategy_from_config(make()[1], cfg)


def test_the_legacy_single_top_level_section_of_the_named_strategy_is_still_read():
    rs, runner = make()
    assert strategy_from_config(runner, {"strategy": {"name": "sr"}, "sr": {"form": "amplify", "gamma": 0.4}}).reweighter.gamma == 0.4
    assert strategy_from_config(runner, {"strategy": {"name": "hrr"}, "hrr": {"side": 2, "crops": 2}}).reencoder.n_crops == 2


# ============================================================================ hygiene
def test_the_module_imports_neither_pil_nor_yaml():
    import subprocess
    code = ("import sys; sys.path.insert(0, %r); import src.ladp_pipeline as m; "
            "bad = [x for x in ('PIL', 'yaml') if x in sys.modules]; assert not bad, bad; print('ok')") % str(ROOT)
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr
