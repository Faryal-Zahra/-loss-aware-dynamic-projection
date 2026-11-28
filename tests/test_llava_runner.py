"""
Focused tests for src/llava_runner.py on the tiny random LLaVA (real transformers code):
feature shapes / single vision pass, token ordering in inputs_embeds, baseline == raw
model.generate, and parity of generate_from_tokens(T) (all visual tokens) with the baseline.
Device/dtype handling is exercised with bf16 on CPU and, when available, fp16 on CUDA.
"""

import sys
from pathlib import Path

import pytest
import torch
from transformers import BatchFeature

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.llava_runner import LlavaRunner  # noqa: E402
from _tiny_llava import IMAGE_TOKEN, N_PATCHES, tiny_inputs, tiny_llava  # noqa: E402

GEN = {"max_new_tokens": 8, "do_sample": False}


def make_runner(seed=0, **kw):
    model = tiny_llava(seed)
    ids, px = tiny_inputs()
    r = LlavaRunner(model, generation=GEN, **kw)
    p = r.prepare_tensors(ids, torch.ones_like(ids), px)
    return r, p


class StubProcessor:
    """Stands in for AutoProcessor: fixed tiny inputs, decode = space-joined ids."""

    def __call__(self, images, text, return_tensors):
        ids, px = tiny_inputs()
        self.last_text = text
        return BatchFeature({"input_ids": ids, "attention_mask": torch.ones_like(ids),
                             "pixel_values": px})

    def decode(self, ids, skip_special_tokens=True):
        return " " + " ".join(str(int(i)) for i in ids) + " "


# ---------------------------------------------------------------- features

def test_feature_shapes_and_values_one_vision_pass():
    r, p = make_runner()
    lm_calls = []
    r.language_model.register_forward_hook(lambda *a: lm_calls.append(1))
    f = r.extract_features()
    assert f.E.shape == (N_PATCHES, 32) and f.T.shape == (N_PATCHES, 48) and f.X.shape == (N_PATCHES, 32)
    with torch.no_grad():
        hs = r.model.vision_tower(p.pixel_values, output_hidden_states=True)
    assert torch.equal(f.E, hs.hidden_states[-2][0, 1:])            # projector input, CLS removed
    assert torch.equal(f.X, hs.last_hidden_state[0, 1:])            # final layer
    assert not torch.allclose(f.E, f.X)
    assert torch.allclose(f.T, r.model.multi_modal_projector(f.E[None])[0].detach())
    assert lm_calls == []                                           # the LLM did not run
    assert f.E.device.type == "cpu"


def test_baseline_capture_uses_the_generation_vision_pass_only():
    r, _ = make_runner()
    a = r.generate_baseline(capture_features=True)
    b = r.generate_baseline()
    f = r.extract_features()
    assert torch.equal(a.token_ids, b.token_ids)                    # capture does not change output
    assert b.features is None
    for x, y in ((a.features.E, f.E), (a.features.T, f.T), (a.features.X, f.X)):
        assert torch.equal(x, y)


# ---------------------------------------------------------------- baseline

def test_baseline_equals_raw_model_generate():
    r, p = make_runner()
    with torch.no_grad():
        ref = r.model.generate(input_ids=p.input_ids, attention_mask=p.attention_mask,
                               pixel_values=p.pixel_values, **GEN)[0, p.prompt_len:]
    got = r.generate_baseline()
    assert torch.equal(got.token_ids, ref.cpu()) and got.token_ids.numel() > 0
    assert got.text is None                                         # no processor given


def test_prepare_uses_processor_and_standard_prompt():
    model = tiny_llava()
    proc = StubProcessor()
    r = LlavaRunner(model, proc, generation=GEN)
    p = r.prepare(image=object(), question="What colour?")
    assert proc.last_text.startswith("USER: <image>\nWhat colour?") and proc.last_text.endswith("ASSISTANT:")
    assert (p.image_start, p.n_image_tokens) == (4, N_PATCHES)
    res = r.generate_baseline()
    assert res.text == proc.decode(res.token_ids).strip()


# ---------------------------------------------------------------- token ordering

def test_inputs_embeds_layout_and_token_order():
    r, p = make_runner()
    T = r.extract_features().T
    emb = r.model.get_input_embeddings()(p.input_ids).detach()
    s, n = p.image_start, p.n_image_tokens
    # full T: identical to the model's own merge
    full, mask = r.build_inputs_embeds(T)
    assert full.shape == (1, p.prompt_len, 48) and torch.equal(mask, p.attention_mask)
    assert torch.equal(full[0, s:s + n], T) and torch.equal(full[:, :s], emb[:, :s])
    assert torch.equal(full[:, s + n:], emb[:, s + n:])
    # subset in original order: text untouched, rows in the order given, shorter sequence
    keep = torch.tensor([1, 4, 5, 11])
    sub, smask = r.build_inputs_embeds(T[keep])
    assert sub.shape[1] == p.prompt_len - n + 4 and smask.shape == (1, sub.shape[1])
    assert torch.equal(sub[0, s:s + 4], T[keep]) and torch.equal(sub[:, :s], emb[:, :s])
    assert torch.equal(sub[:, s + 4:], emb[:, s + n:])
    # order is the caller's: a permutation is not silently re-sorted
    perm, _ = r.build_inputs_embeds(T[keep.flip(0)])
    assert torch.equal(perm[0, s:s + 4], T[keep.flip(0)]) and not torch.equal(perm, sub)


# ---------------------------------------------------------------- parity

def test_full_token_logits_match_original_forward():
    r, p = make_runner()
    T = r.extract_features().T
    embeds, mask = r.build_inputs_embeds(T)
    with torch.no_grad():
        ref = r.model(input_ids=p.input_ids, attention_mask=p.attention_mask,
                      pixel_values=p.pixel_values).logits
        got = r.language_model(inputs_embeds=embeds, attention_mask=mask).logits
    assert torch.equal(got, ref)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_full_token_generation_matches_baseline(seed):
    r, _ = make_runner(seed)
    base = r.generate_baseline(capture_features=True)
    pruned_path = r.generate_from_tokens(base.features.T)
    assert torch.equal(pruned_path.token_ids, base.token_ids) and base.token_ids.numel() > 0
    # (1, K, d) input is accepted too
    assert torch.equal(r.generate_from_tokens(base.features.T[None]).token_ids, base.token_ids)


def test_generate_from_tokens_skips_vision_and_runs_with_fewer_tokens():
    r, _ = make_runner()
    T = r.extract_features().T
    vis = []
    r.model.vision_tower.register_forward_hook(lambda *a: vis.append(1))
    res = r.generate_from_tokens(T[::2])                           # 8 of 16 tokens
    assert vis == [] and 0 < res.token_ids.numel() <= GEN["max_new_tokens"]


# ---------------------------------------------------------------- device / dtype

def test_dtype_cast_bf16_model_with_fp32_tokens():
    model = tiny_llava().to(torch.bfloat16)
    ids, px = tiny_inputs()
    r = LlavaRunner(model, generation=GEN)
    p = r.prepare_tensors(ids, torch.ones_like(ids), px)           # fp32 pixels cast to bf16
    assert p.pixel_values.dtype == torch.bfloat16
    f = r.extract_features()
    assert f.T.dtype == torch.bfloat16
    base = r.generate_baseline()
    # fp32 T_prime (e.g. from a scorer working in float32) is cast to the model dtype
    embeds, _ = r.build_inputs_embeds(f.T.float())
    assert embeds.dtype == torch.bfloat16
    assert torch.equal(r.generate_from_tokens(f.T.float()).token_ids, base.token_ids)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_fp16_parity_and_cpu_token_input():
    model = tiny_llava().half().cuda()
    ids, px = tiny_inputs()
    r = LlavaRunner(model, generation=GEN)
    p = r.prepare_tensors(ids, torch.ones_like(ids), px)           # CPU inputs -> cuda, fp16
    assert p.input_ids.is_cuda and p.pixel_values.dtype == torch.float16
    f = r.extract_features()
    assert f.T.device.type == "cpu"                                # features are returned on CPU
    base = r.generate_baseline()
    got = r.generate_from_tokens(f.T)                              # CPU T is moved to cuda
    assert torch.equal(got.token_ids, base.token_ids) and got.token_ids.device.type == "cpu"


# ---------------------------------------------------------------- validation

def test_input_validation():
    r, p = make_runner()
    T = r.extract_features().T
    with pytest.raises(ValueError, match="hidden size"):
        r.generate_from_tokens(T[:, :10])
    with pytest.raises(ValueError, match="zero visual tokens"):
        r.generate_from_tokens(T[:0])
    with pytest.raises(ValueError, match="shape"):
        r.generate_from_tokens(T[None, None])
    with pytest.raises(TypeError):
        r.generate_from_tokens(torch.zeros(4, 48, dtype=torch.long))
    bad = T.clone(); bad[0, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        r.generate_from_tokens(bad)
    ids, px = tiny_inputs()
    with pytest.raises(ValueError, match="no <image>"):
        r.prepare_tensors(torch.full_like(ids, 5), torch.ones_like(ids), px)
    nc = ids.clone(); nc[0, 8] = 5                                  # break the contiguous run
    with pytest.raises(ValueError, match="contiguous"):
        r.prepare_tensors(nc, torch.ones_like(ids), px)
    short = ids.clone(); short[0, 4] = 5                            # 15 placeholders, not 16
    with pytest.raises(ValueError, match="expects"):
        r.prepare_tensors(short, torch.ones_like(ids), px)
    with pytest.raises(ValueError, match=r"\(1, L\)"):
        r.prepare_tensors(ids.repeat(2, 1), torch.ones_like(ids).repeat(2, 1), px)
    with pytest.raises(RuntimeError, match="needs a processor"):
        r.prepare(object(), "q")
    fresh = LlavaRunner(tiny_llava(), generation=GEN)
    with pytest.raises(RuntimeError, match="No prompt prepared"):
        fresh.generate_baseline()
    assert IMAGE_TOKEN == 63


# ---------------------------------------------------------------- current_prompt (public, read-only)

def test_current_prompt_property_is_public_read_only_and_tracks_prepare():
    import dataclasses
    r = LlavaRunner(tiny_llava(), generation=GEN)
    assert r.current_prompt is None                                   # nothing prepared yet
    ids, px = tiny_inputs()
    p1 = r.prepare_tensors(ids, torch.ones_like(ids), px)
    assert r.current_prompt is p1                                     # the very object prepare returned
    p2 = r.prepare_tensors(ids, torch.ones_like(ids), px)             # same content, new call -> new state
    assert r.current_prompt is p2 and p2 is not p1
    with pytest.raises(AttributeError):
        r.current_prompt = p1                                         # no setter
    assert r.current_prompt is p2
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.current_prompt.image_start = 0                              # fields cannot be reassigned
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.current_prompt.input_ids = ids
    assert isinstance(LlavaRunner.current_prompt, property)
    assert LlavaRunner.current_prompt.fset is None and LlavaRunner.current_prompt.fdel is None


def test_current_prompt_is_unchanged_by_feature_and_generation_calls():
    r, p = make_runner()
    state = r.current_prompt
    assert state is p
    r.extract_features()
    r.generate_baseline()
    r.generate_baseline(capture_features=True)
    r.generate_from_tokens(r.extract_features().T[:5])
    assert r.current_prompt is state                                  # none of these change the prompt state
    ids, px = tiny_inputs(seed=5)
    r.prepare_tensors(ids, torch.ones_like(ids), px)
    assert r.current_prompt is not state                              # only prepare / prepare_tensors do
