"""
Tests for src/positioned_generation.py (Stage 0 of the pipeline): greedy generation from a subset of the visual
tokens in which every remaining token keeps its position of the full prompt ("original") or is renumbered
("compact", the ablation / what generate_from_tokens does).

Everything runs on the CPU with the REAL LlavaRunner on the tiny random LLaVA (56 px, 14-px patches = 16 image tokens)
that executes transformers' actual LLaVA / Llama code.  Verified here:

* the position lists; the validation of indices, tokens, generation settings and context length (before the LM runs);
* full-keep and compact equivalence with the existing paths (generate_baseline / generate_from_tokens / HF generate),
  by token ids AND by logits;
* original positions equal the full-length sequence with the dropped tokens masked out (the semantic reference);
* EOS, max_new_tokens, unsupported generation settings, fp16 / bfloat16, no mutation of any state.

No GPU, no data, no checkpoint is used; nothing is trained or downloaded.
"""

import copy
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.llava_runner import LlavaRunner  # noqa: E402
from src.positioned_generation import (POSITION_MODES, PositionedResult, build_positions, check_kept_indices,  # noqa: E402
                                       generate_with_positions)
from _tiny_llava import N_PATCHES, tiny_inputs, tiny_llava  # noqa: E402

GEN = {"max_new_tokens": 6, "do_sample": False}
D = 48


def tiny_llava_nonzero_pad():
    """The tiny LLaVA with a NON-ZERO embedding for token id 0.

    ``nn.Embedding(padding_idx=0)`` initialises row 0 to zeros.  transformers 4.46.3's legacy LLaVA decoding path
    (``LlavaForConditionalGeneration.forward``) marks cache slots whose layer-0 key sums to exactly zero as "not attended", so
    a tiny random model that happens to generate id 0 makes ``model.generate`` (the baseline) differ from every language-model-level
    path.  Real LLaVA has no all-zero token embedding, so this is an artefact of the tiny test model only.
    """
    model = tiny_llava()
    emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    emb = emb if emb is not None else model.language_model.get_input_embeddings()
    with torch.no_grad():
        emb.weight[0] = torch.randn(emb.weight.shape[1], generator=torch.Generator().manual_seed(7)) * 0.02
    return model


def make(seed=1, n_before=3, n_after=5, gen=None, model=None):
    runner = LlavaRunner(model if model is not None else tiny_llava_nonzero_pad(), None, generation=dict(gen or GEN))
    ids, px = tiny_inputs(seed=seed, n_before=n_before, n_after=n_after)
    runner.prepare_tensors(ids, torch.ones_like(ids), px)
    return runner


def toks(seed, dtype=torch.float32):
    return (torch.randn(N_PATCHES, D, generator=torch.Generator().manual_seed(100 + seed)) * 0.5).to(dtype)


class Spy:
    """Records every call of the language model's forward (its position_ids and sequence lengths)."""

    def __init__(self, runner):
        self.calls = []
        runner.language_model.register_forward_pre_hook(self._hook, with_kwargs=True)

    def _hook(self, module, args, kwargs):
        pos = kwargs.get("position_ids")
        emb = kwargs.get("inputs_embeds")
        self.calls.append({"pos": None if pos is None else pos.clone(), "len": None if emb is None else int(emb.shape[1])})


def hf_reference(runner, T_kept, max_new=None):
    """HF's own greedy generate on the compact sequence: (ids, per-step logits)."""
    emb, mask = runner.build_inputs_embeds(T_kept)
    out = runner.language_model.generate(inputs_embeds=emb, attention_mask=mask, output_scores=True, return_dict_in_generate=True,
                                         generation_config=copy.deepcopy(runner.model.generation_config), do_sample=False,
                                         max_new_tokens=max_new or runner.generation["max_new_tokens"])
    return out.sequences[0].cpu(), [s[0].float().cpu() for s in out.scores]


def max_diff(a, b):
    a, b = a.detach(), b.detach()
    ok = torch.isfinite(a) & torch.isfinite(b)
    return float((a - b)[ok].abs().max())


# ============================================================================ position lists
def test_original_positions_keep_the_baseline_numbers_and_the_answer_continues_at_L():
    runner = make()
    p = runner.current_prompt
    s, n, L = p.image_start, p.n_image_tokens, p.prompt_len
    assert (s, n, L) == (4, 16, 25)
    pos, first = build_positions(p, [0, 5, 12, 15], "original")
    assert pos.tolist() == [[0, 1, 2, 3, 4, 9, 16, 19, 20, 21, 22, 23, 24]] and first == L == 25
    pos, first = build_positions(p, [0, 5, 12, 15], "compact")
    assert pos.tolist() == [list(range(13))] and first == 13
    assert pos.dtype == torch.long and pos.shape == (1, 13)


@pytest.mark.parametrize("n_before,n_after", [(3, 5), (0, 0), (3, 0), (0, 4)])
def test_full_keep_gives_the_identical_positions_in_both_modes(n_before, n_after):
    runner = make(n_before=n_before, n_after=n_after)
    p = runner.current_prompt
    full = list(range(N_PATCHES))
    a, fa = build_positions(p, full, "original")
    b, fb = build_positions(p, full, "compact")
    assert torch.equal(a, b) and torch.equal(a, torch.arange(p.prompt_len)[None]) and fa == fb == p.prompt_len


def test_image_at_the_end_of_the_prompt_still_continues_at_the_full_prompt_length():
    runner = make(n_after=0)                                   # no text after the image: the last prompt token is a patch
    p = runner.current_prompt
    pos, first = build_positions(p, [1, 2], "original")
    assert pos[0, -1].item() == p.image_start + 2 and first == p.prompt_len           # not "last position + 1"
    _, first_c = build_positions(p, [1, 2], "compact")
    assert first_c == p.prompt_len - N_PATCHES + 2


@pytest.mark.parametrize("bad,exc,match", [
    ([], ValueError, "at least one"), ([3, 3], ValueError, "strictly ascending"), ([5, 2], ValueError, "strictly ascending"),
    ([-1, 2], ValueError, r"lie in \[0, 16\)"), ([0, 16], ValueError, r"lie in \[0, 16\)"), ([0.0, 1.0], TypeError, "integer"),
    ([True, False], TypeError, "integer"), (["a"], TypeError, "integer"), (np.array([0.5]), TypeError, "integers"),
    (torch.tensor([True, False]), TypeError, "integers"), (torch.zeros(2, 2, dtype=torch.long), ValueError, "1-D"),
    (None, TypeError, "kept indices"), (5, TypeError, "kept indices"), ("012", TypeError, "kept indices"),
])
def test_invalid_kept_indices_are_refused(bad, exc, match):
    with pytest.raises(exc, match=match):
        check_kept_indices(bad, N_PATCHES)


def test_valid_kept_index_inputs_are_normalised_to_long_tensors():
    for ok in ([0, 3], (0, 3), np.array([0, 3]), np.array([0, 3], dtype=np.int32), torch.tensor([0, 3]), torch.tensor([0, 3], dtype=torch.int32)):
        t = check_kept_indices(ok, N_PATCHES)
        assert t.dtype == torch.long and t.tolist() == [0, 3]


def test_unknown_position_mode_is_refused():
    runner = make()
    with pytest.raises(ValueError, match="position_mode"):
        build_positions(runner.current_prompt, [0], "shifted")
    with pytest.raises(ValueError, match="position_mode"):
        generate_with_positions(runner, toks(0)[:1], [0], position_mode="nope")
    assert POSITION_MODES == ("original", "compact")


# ============================================================================ equivalence with the existing paths
@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("mode", POSITION_MODES)
def test_keeping_every_token_equals_the_baseline_and_generate_from_tokens_exactly(seed, mode):
    runner = make(seed=seed)
    T = runner.extract_features().T
    base = runner.generate_baseline()
    via_tokens = runner.generate_from_tokens(T)
    res = generate_with_positions(runner, T, list(range(N_PATCHES)), mode, return_logits=True)
    assert torch.equal(res.token_ids, base.token_ids) and torch.equal(res.token_ids, via_tokens.token_ids)
    ref_ids, ref_logits = hf_reference(runner, T)
    assert torch.equal(res.token_ids, ref_ids)
    assert max(max_diff(a, b) for a, b in zip(res.logits, ref_logits)) < 1e-5
    assert res.n_prompt_tokens == runner.current_prompt.prompt_len and res.n_kept == N_PATCHES


@pytest.mark.parametrize("seed", range(8))
def test_compact_mode_equals_generate_from_tokens_and_hf_generate_for_every_subset_size(seed):
    runner = make(seed=seed, gen={"max_new_tokens": 7, "do_sample": False})
    T = toks(seed)
    g = torch.Generator().manual_seed(seed)
    for k in (1, 2, 5, 9, 16):
        idx = torch.sort(torch.randperm(N_PATCHES, generator=g)[:k]).values
        res = generate_with_positions(runner, T[idx], idx, "compact", return_logits=True)
        ref_ids, ref_logits = hf_reference(runner, T[idx])
        assert torch.equal(res.token_ids, runner.generate_from_tokens(T[idx]).token_ids) and torch.equal(res.token_ids, ref_ids), (seed, k)
        assert max(max_diff(a, b) for a, b in zip(res.logits, ref_logits)) < 1e-5, (seed, k)
        assert res.first_new_position == res.n_prompt_tokens == runner.current_prompt.prompt_len - N_PATCHES + k


def full_length_reference(runner, T, kept, generated):
    """Logits of the next token after ``generated`` for the FULL baseline sequence with the dropped patches masked out of attention."""
    p = runner.current_prompt
    emb_full, _ = runner.build_inputs_embeds(T)                                    # every patch present, baseline positions 0 … L-1
    lm = runner.language_model
    if generated:
        emb_full = torch.cat([emb_full, lm.get_input_embeddings()(torch.tensor([generated]))], dim=1)
    n_tot = emb_full.shape[1]
    keep = torch.ones(n_tot, dtype=torch.bool)
    dropped = [p.image_start + i for i in range(p.n_image_tokens) if i not in set(kept)]
    keep[dropped] = False
    allowed = torch.tril(torch.ones(n_tot, n_tot, dtype=torch.bool)) & keep[None, :]
    allowed |= torch.eye(n_tot, dtype=torch.bool)                                  # a dropped slot only sees itself; its output is unused
    bias = torch.zeros(1, 1, n_tot, n_tot, dtype=emb_full.dtype).masked_fill(~allowed[None, None], torch.finfo(emb_full.dtype).min)
    with torch.no_grad():
        return lm(inputs_embeds=emb_full, attention_mask=bias, position_ids=torch.arange(n_tot)[None]).logits[0, -1].float()


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("kept", [[0, 5, 12, 15], [3], [0, 1, 2, 3, 4, 5, 6, 7], [15], [2, 4, 6, 8, 10, 12, 14]])
def test_original_positions_equal_the_full_sequence_with_the_dropped_tokens_masked_out(seed, kept):
    runner = make(seed=seed, gen={"max_new_tokens": 5, "do_sample": False})
    T = toks(seed)
    idx = torch.tensor(kept)
    res = generate_with_positions(runner, T[idx], idx, "original", return_logits=True)
    generated = []
    for step, logits in enumerate(res.logits):                                     # every step, including the decoded ones
        ref = full_length_reference(runner, T, kept, generated)
        assert max_diff(logits, ref) < 1e-5, (seed, kept, step)
        generated.append(int(res.token_ids[step]))


def test_original_and_compact_positions_really_differ_and_the_original_ones_are_fed_to_the_model():
    runner = make(seed=3)
    spy = Spy(runner)
    T, idx = toks(3), torch.tensor([0, 5, 12, 15])
    orig = generate_with_positions(runner, T[idx], idx, "original", return_logits=True)
    calls_o = list(spy.calls)
    spy.calls.clear()
    comp = generate_with_positions(runner, T[idx], idx, "compact", return_logits=True)
    calls_c = list(spy.calls)
    assert max_diff(orig.logits[0], comp.logits[0]) > 1e-6                          # the gaps change what the model computes
    # prefill: the gapped list; then one call per extra token at L, L+1, ... (original) / S, S+1, ... (compact)
    assert calls_o[0]["pos"].tolist() == [[0, 1, 2, 3, 4, 9, 16, 19, 20, 21, 22, 23, 24]] and calls_o[0]["len"] == 13
    assert [c["pos"].item() for c in calls_o[1:]] == [25 + t for t in range(len(calls_o) - 1)]
    assert calls_c[0]["pos"].tolist() == [list(range(13))]
    assert [c["pos"].item() for c in calls_c[1:]] == [13 + t for t in range(len(calls_c) - 1)]
    assert orig.first_new_position == 25 and comp.first_new_position == 13 and orig.positions.tolist() == calls_o[0]["pos"][0].tolist()


def test_hf_generate_with_user_position_ids_goes_stale_after_the_first_step_which_is_why_the_loop_exists():
    """Characterises transformers 4.46.3: generate() never extends a supplied position_ids, so only step 0 is right."""
    runner = make(seed=2, gen={"max_new_tokens": 6, "do_sample": False})
    T, idx = toks(2), torch.tensor([0, 5, 12, 15])
    ours = generate_with_positions(runner, T[idx], idx, "original", return_logits=True)
    emb, mask = runner.build_inputs_embeds(T[idx])
    pos, _ = build_positions(runner.current_prompt, idx, "original")
    out = runner.language_model.generate(inputs_embeds=emb, attention_mask=mask, position_ids=pos, output_scores=True, return_dict_in_generate=True,
                                         generation_config=copy.deepcopy(runner.model.generation_config), do_sample=False,
                                         min_new_tokens=6, max_new_tokens=6)
    gen_scores = [s[0].float().cpu() for s in out.scores]
    forced = out.sequences[0][:5].tolist()                                          # score ours on the same token path
    lm = runner.language_model
    from transformers import DynamicCache
    o = lm(inputs_embeds=emb, attention_mask=mask, position_ids=pos, past_key_values=DynamicCache(), use_cache=True)
    cache, sys_logits, nxt, m = o.past_key_values, [o.logits[0, -1].float()], torch.full((1, 1), 25, dtype=torch.long), mask   # the intended positions
    for t in forced:
        m = torch.cat([m, torch.ones_like(m[:, :1])], dim=1)
        o = lm(inputs_embeds=lm.get_input_embeddings()(torch.tensor([[t]])), attention_mask=m, position_ids=nxt, past_key_values=cache, use_cache=True)
        cache, nxt = o.past_key_values, nxt + 1
        sys_logits.append(o.logits[0, -1].float())
    d = [max_diff(g, r) for g, r in zip(gen_scores, sys_logits)]
    assert d[0] < 1e-5 and max(d[1:]) > 1e-5                                         # right at step 0, wrong afterwards
    assert ours.logits is not None


# ============================================================================ stopping rules
def first_token(runner, T_kept, idx):
    return int(generate_with_positions(runner, T_kept, idx, "original").token_ids[0])


@pytest.mark.parametrize("seed", range(4))
def test_eos_stops_generation_and_is_included_like_generate_does(seed):
    runner = make(seed=seed, gen={"max_new_tokens": 8, "do_sample": False})
    T, idx = toks(seed), torch.tensor([0, 3, 9])
    tok = first_token(runner, T[idx], idx)
    runner.model.generation_config.eos_token_id = tok                               # the first answer token becomes the EOS
    res = generate_with_positions(runner, T[idx], idx, "compact")
    assert res.token_ids.tolist() == [tok] and res.stop_reason == "eos"
    ref, _ = hf_reference(runner, T[idx])
    assert torch.equal(res.token_ids, ref)
    runner.model.generation_config.eos_token_id = [tok, 3, 7]                        # a list of EOS ids
    assert generate_with_positions(runner, T[idx], idx, "compact").token_ids.tolist() == [tok]
    runner.model.generation_config.eos_token_id = None                               # no EOS at all: runs to the limit
    res = generate_with_positions(runner, T[idx], idx, "compact")
    assert res.stop_reason == "max_new_tokens" and res.token_ids.numel() == 8
    assert torch.equal(res.token_ids, hf_reference(runner, T[idx])[0])


@pytest.mark.parametrize("max_new", [1, 2, 3, 7, 16])
def test_max_new_tokens_is_obeyed_and_matches_generate(max_new):
    runner = make(seed=4, gen={"max_new_tokens": max_new, "do_sample": False})
    runner.model.generation_config.eos_token_id = 63                                 # an id the tiny model does not produce here
    T, idx = toks(4), torch.tensor([1, 4, 8, 13])
    res = generate_with_positions(runner, T[idx], idx, "original", return_logits=True)
    assert res.token_ids.numel() == max_new and res.stop_reason == "max_new_tokens" and len(res.logits) == max_new
    assert torch.equal(res.token_ids, hf_reference(runner, T[idx], max_new)[0])
    assert res.text is None                                                          # the tiny runner has no processor


def test_a_single_new_token_runs_the_language_model_exactly_once():
    runner = make(seed=1, gen={"max_new_tokens": 1, "do_sample": False})
    spy = Spy(runner)
    generate_with_positions(runner, toks(1)[:3], [0, 1, 2], "original")
    assert len(spy.calls) == 1                                                       # prefill only; no needless extra forward


@pytest.mark.parametrize("bad", ["absent", None, 0, -1, True, 6.0, "6", [6]])
def test_max_new_tokens_must_be_an_explicit_positive_integer_before_the_model_runs(bad):
    runner = make()
    spy = Spy(runner)
    if bad == "absent":
        del runner.generation["max_new_tokens"]
    else:
        runner.generation["max_new_tokens"] = bad
    with pytest.raises((ValueError, TypeError), match="max_new_tokens"):
        generate_with_positions(runner, toks(0)[:2], [0, 1])
    assert spy.calls == []


@pytest.mark.parametrize("gen,match", [
    ({"max_new_tokens": 5, "do_sample": True}, "sampling"), ({"max_new_tokens": 5, "do_sample": None}, "sampling"),   # None means "sample" to generate()
    ({"max_new_tokens": 5, "do_sample": False, "top_p": 0.9}, "unsupported generation"),
    ({"max_new_tokens": 5, "do_sample": False, "num_beams": 2}, "unsupported generation"),
    ({"max_new_tokens": 5, "do_sample": False, "temperature": 0.7}, "unsupported generation"),
    ({"max_new_tokens": 5, "do_sample": False, "max_length": 40}, "unsupported generation"),
    ({"max_new_tokens": 5, "do_sample": False, "repetition_penalty": 1.2}, "unsupported generation"),
])
def test_unsupported_generation_settings_are_refused_not_ignored(gen, match):
    runner = make(gen=gen)
    spy = Spy(runner)
    with pytest.raises(ValueError, match=match):
        generate_with_positions(runner, toks(0)[:2], [0, 1])
    assert spy.calls == []


@pytest.mark.parametrize("field,value", [
    # logits processors
    ("repetition_penalty", 1.3), ("no_repeat_ngram_size", 2), ("encoder_repetition_penalty", 1.2), ("encoder_no_repeat_ngram_size", 2),
    ("min_new_tokens", 2), ("min_length", 5), ("bad_words_ids", [[5]]), ("suppress_tokens", [3]), ("begin_suppress_tokens", [3]),
    ("forced_bos_token_id", 1), ("forced_eos_token_id", 2), ("forced_decoder_ids", [[1, 2]]), ("sequence_bias", {(5,): 1.0}),
    ("exponential_decay_length_penalty", (3, 1.1)), ("diversity_penalty", 0.5), ("guidance_scale", 1.5),
    ("remove_invalid_values", True), ("renormalize_logits", True),
    # stopping rules
    ("max_time", 5.0), ("stop_strings", ["x"]),
    # a decoding strategy other than greedy search
    ("num_beams", 2), ("num_beams", None), ("num_beam_groups", 2), ("num_return_sequences", 2), ("num_return_sequences", None),
    ("penalty_alpha", 0.6), ("penalty_alpha", 1e-6), ("penalty_alpha", -0.5), ("constraints", [1]), ("force_words_ids", [[5]]),
    ("dola_layers", "low"), ("prompt_lookup_num_tokens", 3), ("low_memory", True),
    # other behaviour this loop does not reproduce
    ("use_cache", False), ("use_cache", None), ("cache_implementation", "static"), ("token_healing", True),
    # anything it has never heard of
    ("generation_kwargs", {"foo": 1}), ("some_future_flag", 1)])
def test_a_generation_config_that_would_alter_the_logits_the_stopping_or_the_strategy_is_refused(field, value):
    runner = make()
    setattr(runner.model.generation_config, field, value)
    spy = Spy(runner)
    with pytest.raises(ValueError, match="positioned generation"):
        generate_with_positions(runner, toks(0)[:2], [0, 1])
    assert spy.calls == []


def test_a_watermarking_config_is_refused():
    from transformers import WatermarkingConfig
    runner = make()
    runner.model.generation_config.watermarking_config = WatermarkingConfig()
    spy = Spy(runner)
    with pytest.raises(ValueError, match="watermarking_config"):
        generate_with_positions(runner, toks(0)[:2], [0, 1])
    assert spy.calls == []


@pytest.mark.parametrize("top_k", [50, 5, 2, 1, None])
def test_penalty_alpha_is_refused_whatever_top_k_is_because_with_the_default_top_k_it_selects_contrastive_search(top_k):
    from transformers.generation.configuration_utils import GenerationMode
    runner = make()
    cfg = runner.model.generation_config
    cfg.penalty_alpha, cfg.top_k = 0.6, top_k
    if top_k is not None and top_k > 1:                                              # characterises transformers 4.46.3: this is NOT greedy search
        assert cfg.get_generation_mode() == GenerationMode.CONTRASTIVE_SEARCH
    spy = Spy(runner)
    with pytest.raises(ValueError, match="penalty_alpha"):
        generate_with_positions(runner, toks(0)[:2], [0, 1])
    assert spy.calls == []


@pytest.mark.parametrize("field,value", [
    ("temperature", 0.3), ("top_p", 0.5), ("top_k", 3), ("top_k", 1), ("top_k", None), ("min_p", 0.2), ("typical_p", 0.4), ("epsilon_cutoff", 0.1),
    ("eta_cutoff", 0.1), ("length_penalty", 2.0), ("early_stopping", True), ("max_length", 5), ("max_new_tokens", 2), ("output_scores", True),
    ("return_dict_in_generate", True), ("penalty_alpha", 0), ("penalty_alpha", 0.0), ("pad_token_id", 5), ("bos_token_id", 9),
    ("decoder_start_token_id", 3)])
@pytest.mark.filterwarnings("ignore:.*this flag is only used in:UserWarning")     # transformers' own notice that the knob is ignored by greedy search
def test_settings_that_cannot_change_greedy_search_are_accepted_and_the_answer_still_equals_generate(field, value):
    runner = make(gen={"max_new_tokens": 6, "do_sample": False})
    setattr(runner.model.generation_config, field, value)
    T, idx = toks(1), torch.tensor([0, 3, 9, 14])
    res = generate_with_positions(runner, T[idx], idx, "compact", return_logits=True)
    ref_ids, ref_logits = hf_reference(runner, T[idx], 6)
    assert torch.equal(res.token_ids, ref_ids) and res.token_ids.numel() >= 1, (field, value)
    assert max(max_diff(a, b) for a, b in zip(res.logits, ref_logits)) < 1e-5, (field, value)


def test_the_actual_cached_llava_generation_config_is_accepted_without_any_download(monkeypatch):
    """Loads the real ``generation_config.json`` of the locally cached llava-hf/llava-1.5-7b-hf, offline only.

    Skips (never downloads) when that file is not in the local Hugging Face cache."""
    from transformers import GenerationConfig
    from src.positioned_generation import _check_generation_config
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    try:
        cfg = GenerationConfig.from_pretrained("llava-hf/llava-1.5-7b-hf", local_files_only=True)
    except (OSError, EnvironmentError) as e:                  # not cached: do not download, do not guess
        pytest.skip(f"llava-hf/llava-1.5-7b-hf generation_config.json is not in the local cache ({str(e)[:80]})")
    _check_generation_config(cfg)
    assert cfg.eos_token_id == 2 and cfg.bos_token_id == 1 and cfg.pad_token_id == 32001


def test_the_generation_config_of_the_real_llava_checkpoint_is_accepted():
    from transformers import GenerationConfig
    from src.positioned_generation import _check_generation_config
    _check_generation_config(GenerationConfig(bos_token_id=1, eos_token_id=2, pad_token_id=32001))     # the fields of llava-hf/llava-1.5-7b-hf
    _check_generation_config(GenerationConfig())
    _check_generation_config(make().model.generation_config)


def test_do_sample_follows_generate_the_runner_setting_overrides_the_model_config_and_a_missing_one_falls_back_to_it():
    runner = make(gen={"max_new_tokens": 4})                                         # do_sample left out: the config's value (False) applies
    assert generate_with_positions(runner, toks(0)[:2], [0, 1]).token_ids.numel() > 0
    runner.model.generation_config.do_sample = True
    spy = Spy(runner)
    with pytest.raises(ValueError, match="sampling"):                                 # falls back to the config's True: refused
        generate_with_positions(runner, toks(0)[:2], [0, 1])
    assert spy.calls == []
    runner.generation["do_sample"] = False                                           # an explicit False wins, exactly as in generate()
    assert generate_with_positions(runner, toks(0)[:2], [0, 1]).token_ids.numel() > 0
    assert torch.equal(generate_with_positions(runner, toks(0)[:2], [0, 1]).token_ids, hf_reference(runner, toks(0)[:2], 4)[0])


def test_a_non_llama_language_model_is_refused():
    runner = make()
    runner.language_model.config.model_type = "mistral"
    with pytest.raises(ValueError, match="Llama"):
        generate_with_positions(runner, toks(0)[:2], [0, 1])


# ============================================================================ validation happens before the language model runs
def test_all_input_errors_are_raised_before_any_forward_pass():
    runner = make()
    spy = Spy(runner)
    T = toks(0)
    with pytest.raises(ValueError, match="strictly ascending"):
        generate_with_positions(runner, T[:2], [5, 2])
    with pytest.raises(ValueError, match="lie in"):
        generate_with_positions(runner, T[:2], [0, 16])
    with pytest.raises(ValueError, match="token rows"):
        generate_with_positions(runner, T[:3], [0, 1])                               # 3 rows for 2 indices
    with pytest.raises(TypeError, match="tensor"):
        generate_with_positions(runner, [[0.0] * D] * 2, [0, 1])
    with pytest.raises(ValueError, match="NaN"):
        bad = T[:2].clone(); bad[0, 0] = float("nan")
        generate_with_positions(runner, bad, [0, 1])
    with pytest.raises(ValueError, match="feature dimension"):
        generate_with_positions(runner, torch.zeros(2, D + 1), [0, 1])
    assert spy.calls == []
    runner2 = LlavaRunner(tiny_llava(), None, generation=dict(GEN))
    with pytest.raises(RuntimeError, match="No prompt prepared"):
        generate_with_positions(runner2, T[:2], [0, 1])


def test_tokens_may_be_K_by_d_or_one_by_K_by_d_and_both_give_the_identical_result():
    runner = make(seed=2)
    T = toks(2)[:4]
    a = generate_with_positions(runner, T, [1, 2, 3, 4], "original", return_logits=True)
    b = generate_with_positions(runner, T[None], [1, 2, 3, 4], "original", return_logits=True)
    assert torch.equal(a.token_ids, b.token_ids) and all(torch.equal(x, y) for x, y in zip(a.logits, b.logits))
    assert torch.equal(a.positions, b.positions) and a.n_kept == b.n_kept == 4


@pytest.mark.parametrize("shape,exc,match", [
    ((2, 2, D), ValueError, "batch size 1"),          # two "images" whose rows happen to match the number of kept indices
    ((2, 1, D), ValueError, "batch size 1"), ((3, 2, D), ValueError, "batch size 1"), ((0, 2, D), ValueError, "batch size 1"),
    ((D,), ValueError, "tokens must have shape"), ((1, 1, 2, D), ValueError, "tokens must have shape"),
])
def test_tokens_with_a_batch_other_than_one_or_a_wrong_rank_are_rejected_before_the_language_model_runs(shape, exc, match):
    runner = make()
    spy = Spy(runner)
    with pytest.raises(exc, match=match):
        generate_with_positions(runner, torch.zeros(*shape), [0, 1])
    with pytest.raises(ValueError, match="tokens must have shape"):                 # a 0-d tensor
        generate_with_positions(runner, torch.tensor(1.0), [0, 1])
    assert spy.calls == []


@pytest.mark.parametrize("dtype", [torch.int64, torch.bool, torch.uint8])
def test_non_floating_point_tokens_are_rejected_before_the_language_model_runs(dtype):
    runner = make()
    spy = Spy(runner)
    with pytest.raises(TypeError, match="floating-point"):
        generate_with_positions(runner, torch.zeros(2, D, dtype=dtype), [0, 1])
    assert spy.calls == []


def test_padding_in_the_prompt_is_refused():
    runner = make()
    ids, px = tiny_inputs(seed=1)
    mask = torch.ones_like(ids)
    mask[0, 0] = 0
    runner.prepare_tensors(ids, mask, px)
    with pytest.raises(ValueError, match="padding"):
        generate_with_positions(runner, toks(0)[:2], [0, 1])


def test_the_context_limit_uses_the_full_prompt_length_in_original_mode():
    runner = make(gen={"max_new_tokens": 6, "do_sample": False})
    L = runner.current_prompt.prompt_len                                             # 25
    runner.language_model.config.max_position_embeddings = L + 6                     # exactly fits
    assert generate_with_positions(runner, toks(0)[:2], [0, 1], "original").token_ids.numel() > 0
    runner.language_model.config.max_position_embeddings = L + 5
    spy = Spy(runner)
    with pytest.raises(ValueError, match="exceeds the language model's context"):
        generate_with_positions(runner, toks(0)[:2], [0, 1], "original")
    assert spy.calls == []
    assert generate_with_positions(runner, toks(0)[:2], [0, 1], "compact").token_ids.numel() > 0       # the compact sequence is shorter


def test_an_explicit_prepared_prompt_is_used_instead_of_the_current_one():
    runner = make(seed=1)
    other = runner.current_prompt
    ids2, px2 = tiny_inputs(seed=9, n_before=1, n_after=2)
    runner.prepare_tensors(ids2, torch.ones_like(ids2), px2)                                 # a different, shorter current prompt
    assert runner.current_prompt is not other and runner.current_prompt.prompt_len != other.prompt_len
    a = generate_with_positions(runner, toks(0)[:3], [0, 4, 9], "original", prepared=other)
    assert a.positions.tolist()[-1] == other.prompt_len - 1 and a.first_new_position == other.prompt_len


# ============================================================================ precision
def skip_unless_cpu_supports(dtype):
    """Skip ONLY when plain torch / transformers / the existing runner cannot run this dtype on this CPU.

    The probe builds the half-precision tiny model and runs the pre-existing paths (the vision pass and the baseline
    ``model.generate``) -- nothing from ``positioned_generation`` -- and skips only if torch reports an operator that is
    "not implemented for" the dtype.  Any other error, and anything raised later by the code under test, fails the test.
    """
    try:
        probe = make(seed=2, model=tiny_llava_nonzero_pad().to(dtype))
        probe.extract_features()
        probe.generate_baseline()
    except RuntimeError as e:
        if "not implemented for" in str(e):
            pytest.skip(f"{dtype} is not supported on this CPU (torch: {str(e)[:100]})")
        raise


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mode", POSITION_MODES)
def test_half_precision_models_work_and_match_hf_generate(dtype, mode):
    skip_unless_cpu_supports(dtype)                                                   # the only place a skip can happen
    model = tiny_llava_nonzero_pad().to(dtype)
    runner = make(seed=2, model=model)
    T = runner.extract_features().T
    assert T.dtype == dtype
    idx = torch.tensor([0, 2, 5, 8, 13])
    res = generate_with_positions(runner, T[idx], idx, mode, return_logits=True)     # any error here FAILS the test
    assert all(torch.isfinite(l).all() for l in res.logits)
    if mode == "compact":
        ref_ids, ref_logits = hf_reference(runner, T[idx])
        assert torch.equal(res.token_ids, ref_ids)
        tol = 5e-3 if dtype == torch.float16 else 5e-2
        assert max(max_diff(a, b) for a, b in zip(res.logits, ref_logits)) < tol
    full = generate_with_positions(runner, T, list(range(N_PATCHES)), mode)
    assert torch.equal(full.token_ids, runner.generate_baseline().token_ids)           # full keep == baseline in half precision as well


# ============================================================================ transformers version guard
def test_the_supported_transformers_version_is_4_46_3_and_the_installed_one_is_accepted():
    import transformers
    from src.positioned_generation import SUPPORTED_TRANSFORMERS_VERSION, _check_transformers_version
    assert SUPPORTED_TRANSFORMERS_VERSION == "4.46.3"
    if transformers.__version__ != SUPPORTED_TRANSFORMERS_VERSION:
        pytest.skip(f"environment has transformers {transformers.__version__}")
    _check_transformers_version()
    assert generate_with_positions(make(), toks(0)[:2], [0, 1]).token_ids.numel() > 0


def test_a_supported_version_string_passes_the_guard(monkeypatch):
    import transformers
    from src.positioned_generation import _check_transformers_version
    monkeypatch.setattr(transformers, "__version__", "4.46.3")
    _check_transformers_version()


@pytest.mark.parametrize("version", ["4.46.2", "4.46.4", "4.45.2", "4.47.0", "4.46", "4.460.3", "5.0.0", "5.1.0.dev0", "4.46.3.dev0", "4.46.3rc1",
                                     "4.46.3.post1", "4.46.3+local", "garbage", "", None, 4.46])
def test_any_other_transformers_version_is_refused_before_the_language_model_runs(monkeypatch, version):
    import transformers
    runner = make()
    spy = Spy(runner)
    monkeypatch.setattr(transformers, "__version__", version)
    with pytest.raises(RuntimeError, match=r"verified only on transformers 4\.46\.3"):
        generate_with_positions(runner, toks(0)[:2], [0, 1])
    assert spy.calls == []


def test_the_version_error_names_the_found_version_and_comes_first(monkeypatch):
    import transformers
    monkeypatch.setattr(transformers, "__version__", "5.2.0")
    with pytest.raises(RuntimeError, match=r"found '5\.2\.0'"):
        generate_with_positions(make(), toks(0)[:2], [5, 2], position_mode="nope")       # also invalid input: the version error wins
    monkeypatch.setattr(transformers, "__version__", "4.46.3")
    with pytest.raises(ValueError, match="position_mode"):                                # supported again: the ordinary validation applies
        generate_with_positions(make(), toks(0)[:2], [0, 1], position_mode="nope")


def test_a_missing_packaging_module_is_reported_as_an_import_error_not_as_an_unbound_variable(monkeypatch):
    import builtins
    from src.positioned_generation import _check_transformers_version
    real_import = builtins.__import__

    def no_packaging(name, *args, **kwargs):
        if name == "packaging" or name.startswith("packaging."):
            raise ImportError("No module named 'packaging'")
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", no_packaging)
    with pytest.raises(ImportError, match="packaging"):
        _check_transformers_version()


def test_the_pure_position_helpers_do_not_need_the_version_guard(monkeypatch):
    import transformers
    monkeypatch.setattr(transformers, "__version__", "9.9.9")
    runner = make()
    assert build_positions(runner.current_prompt, [0, 5], "original")[1] == runner.current_prompt.prompt_len
    assert check_kept_indices([0, 3], N_PATCHES).tolist() == [0, 3]


# ============================================================================ nothing else changes
def test_runner_state_model_and_inputs_are_untouched_and_runs_are_deterministic():
    runner = make(seed=5)
    p, gen_before = runner.current_prompt, dict(runner.generation)
    sd = {k: v.clone() for k, v in runner.model.state_dict().items()}
    T, idx = toks(5), torch.tensor([0, 4, 7, 11])
    T0, idx0 = T.clone(), idx.clone()
    base_before = runner.generate_baseline().token_ids
    a = generate_with_positions(runner, T[idx], idx, "original", return_logits=True)
    b = generate_with_positions(runner, T[idx], idx, "original", return_logits=True)
    assert torch.equal(a.token_ids, b.token_ids) and all(torch.equal(x, y) for x, y in zip(a.logits, b.logits))
    assert runner.current_prompt is p and runner.generation == gen_before
    assert torch.equal(T, T0) and torch.equal(idx, idx0)
    assert all(torch.equal(v, runner.model.state_dict()[k]) for k, v in sd.items()) and not runner.model.training
    assert torch.equal(runner.generate_baseline().token_ids, base_before)                # the baseline path behaves as before
    assert torch.equal(runner.generate_from_tokens(T[idx]).token_ids, hf_reference(runner, T[idx])[0])
    assert not any(q.requires_grad and q.grad is not None for q in runner.model.parameters())


def test_no_deprecated_cache_format_warning_is_triggered():
    runner = make()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        generate_with_positions(runner, toks(0)[:3], [0, 1, 2])
    assert not [x for x in w if "tuple of tuples" in str(x.message) or "legacy" in str(x.message).lower()]


def test_the_result_object_reports_what_was_run():
    runner = make(seed=2)
    r = generate_with_positions(runner, toks(2)[:4], [1, 2, 3, 4], "original")
    assert isinstance(r, PositionedResult) and r.logits is None and r.position_mode == "original" and r.n_kept == 4
    assert r.token_ids.dtype == torch.long and r.token_ids.device.type == "cpu" and r.positions.dtype == torch.long
    assert r.n_prompt_tokens == runner.current_prompt.prompt_len - N_PATCHES + 4 and r.stop_reason in ("eos", "max_new_tokens")
    assert generate_with_positions(runner, toks(2)[:4][None], [1, 2, 3, 4]).n_kept == 4                     # (1, K, d) tokens are accepted


def test_the_module_imports_neither_pil_nor_yaml():
    import subprocess
    code = ("import sys; sys.path.insert(0, %r); import src.positioned_generation as m; "
            "bad = [x for x in ('PIL', 'yaml') if x in sys.modules]; assert not bad, bad; print('ok')") % str(ROOT)
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr
