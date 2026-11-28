"""
Tests for src/hrr_reencoding.py, STAGE 2: crop the original image at the selected windows, preprocess the crops with
the runner's own image processor, encode them with its vision tower + projector, append the tokens after the original
ones and generate with the runner's existing flow.

Everything runs on the CPU with the REAL LlavaRunner on the tiny random LLaVA (56 px, 14-px patches = a 4 x 4 grid,
16 tokens per image) and a real CLIPImageProcessor configured for 56 px as the processor.  Verified here:

* crop boxes (patch_geometry) and crop pixels, the preprocessing, the encoding (against an independent route);
* the original tokens stay bit-identical, are never modified, and come first; the crop tokens follow in order;
* the existing generation flow is used unchanged; zero crops equals the baseline exactly;
* the prompt-state and image-identity safeguards, geometry and budget checks all fire BEFORE any vision pass or
  generation (counted with hooks);
* controls, dtypes, margins and edge-case image sizes.

No GPU, no data, no checkpoint and no held-out split is used; nothing is trained or downloaded.
"""

import copy
import dataclasses
import gc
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

from src.hrr_reencoding import (CropInfo, HighResReencoder, HRRResult, _source_gain)  # noqa: E402
from src.ht_selection import HardTokenSelector  # noqa: E402
from src.llava_runner import LlavaRunner  # noqa: E402
from src.loss_estimator import LossEstimator, NormStats, ReconstructionNet  # noqa: E402
from src.patch_geometry import visible_box, visible_box_int, window_box  # noqa: E402
from src.relevance_scorer import CLIPRelevanceScorer  # noqa: E402
from src.score_engine import ScoreEngine  # noqa: E402
from src.score_integration import RunnerScorer  # noqa: E402
from src.sr_reweighting import SoftReweighter  # noqa: E402
from _tiny_llava import N_PATCHES, tiny_inputs, tiny_llava  # noqa: E402

DV, DT, D = 32, 48, 16
GEN = {"max_new_tokens": 6, "do_sample": False}
SIZE_PX, GRID = 56, 4


# ============================================================================ fixtures: tiny runner, processor stub, scorer
class TinyProcessor:
    """Stands in for LlavaProcessor: a REAL CLIPImageProcessor at 56 px, the prompt text decides the input ids."""

    def __init__(self):
        self.image_processor = CLIPImageProcessor(size={"shortest_edge": SIZE_PX}, crop_size={"height": SIZE_PX, "width": SIZE_PX}, resample=3)

    def __call__(self, images, text, return_tensors):
        pv = self.image_processor(images=images, return_tensors="pt")["pixel_values"]       # the call LlavaProcessor makes
        ids, _ = tiny_inputs(seed=1 + sum(map(ord, text)) % 97)
        return BatchFeature({"input_ids": ids, "attention_mask": torch.ones_like(ids), "pixel_values": pv})

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(int(i)) for i in ids)


class _Text:
    def __call__(self, q):
        g = torch.Generator().manual_seed(sum(map(ord, q)))
        return torch.randn(D, generator=g)


def make(model=None, processor=None):
    torch.manual_seed(0)
    net = ReconstructionNet(d_in=DT, d_out=DV, hidden_dim=8, depth="mlp2", dropout=0.1).eval()
    g = torch.Generator().manual_seed(5)
    ns = NormStats(E_mean=torch.randn(DV, generator=g), E_std=torch.rand(DV, generator=g) + 0.5,
                   T_mean=torch.randn(DT, generator=g), T_std=torch.rand(DT, generator=g) + 0.5, L_p5=0.4, L_p95=2.5)
    torch.manual_seed(1)
    clip = CLIPRelevanceScorer.from_components(torch.nn.LayerNorm(DV), torch.randn(DV, D), encode_text=_Text())
    runner = LlavaRunner(model if model is not None else tiny_llava(), processor or TinyProcessor(), generation=GEN)
    return RunnerScorer(runner, ScoreEngine(LossEstimator(net, ns), clip)), runner


def photo(w=120, h=90, seed=0, mode="RGB"):
    arr = np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)
    return Image.fromarray(arr).convert(mode)


class Spy:
    """Counts vision-tower passes (with their batch sizes) and generate_from_tokens calls on a runner."""

    def __init__(self, runner):
        self.vision, self.gen = [], []
        runner.model.vision_tower.register_forward_hook(lambda m, i, o: self.vision.append(int(i[0].shape[0])))
        real = runner.generate_from_tokens
        runner.generate_from_tokens = lambda T, *a, **k: (self.gen.append(tuple(T.shape)), real(T, *a, **k))[1]


def hrr(runner, **kw):
    kw.setdefault("side", 2)                                     # 2 x 2 windows of the 4 x 4 grid = 2x zoom
    return HighResReencoder.for_runner(runner, **kw)


# ============================================================================ geometry: boxes and pixels
@pytest.mark.parametrize("w,h", [(120, 90), (90, 120), (56, 56), (57, 56), (200, 150), (101, 77), (1000, 50), (50, 1000), (20, 15)])
def test_crop_boxes_are_the_patch_geometry_boxes_and_lie_inside_the_visible_region(w, h):
    rs, runner = make()
    img = photo(w, h)
    scored = rs.score(img, "q")
    for region, n in (("densest", 2), ("center", 2), ("random", 2), ("bbox", 1)):
        h_ = hrr(runner, n_crops=n, region=region, seed=3)
        windows = h_.select(scored.scores)
        boxes = h_.crop_boxes(img.size, windows)
        vb = visible_box_int(w, h, SIZE_PX)
        for win, b in zip(windows, boxes):
            assert b == window_box(w, h, win.row, win.col, win.side, SIZE_PX, 14)
            assert vb[0] <= b[0] < b[2] <= vb[2] and vb[1] <= b[1] < b[3] <= vb[3]


def test_crops_are_the_exact_sub_images_of_the_original():
    rs, runner = make()
    arr = np.arange(90 * 120 * 3, dtype=np.int64).reshape(90, 120, 3) % 251                   # every pixel is unique-ish
    img = Image.fromarray(arr.astype(np.uint8))
    scored = rs.score(img, "q")
    h = hrr(runner, n_crops=2)
    windows = h.select(scored.scores)
    crops, boxes = h.crop_images(img, windows)
    for crop, (x0, y0, x1, y1) in zip(crops, boxes):
        assert crop.size == (x1 - x0, y1 - y0)
        assert np.array_equal(np.asarray(crop), np.asarray(img)[y0:y1, x0:x1])
    rgba = img.convert("RGBA")                                                                   # converted to RGB, same pixels
    crops2, _ = h.crop_images(rgba, windows)
    assert all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(crops, crops2))
    with pytest.raises(TypeError, match="PIL image"):
        h.crop_images(np.asarray(img), windows)


def test_crop_pixel_values_are_the_runners_own_preprocessing_on_the_model_device_and_dtype():
    rs, runner = make()
    img = photo()
    scored = rs.score(img, "q")
    h = hrr(runner, n_crops=2)
    crops, _ = h.crop_images(img, h.select(scored.scores))
    like = runner.current_prompt.pixel_values
    pvs = h.crop_pixel_values(runner, crops, like)
    for crop, pv in zip(crops, pvs):
        ref = runner.processor.image_processor(images=crop, return_tensors="pt")["pixel_values"]
        assert torch.equal(pv, ref.to(like.dtype)) and pv.shape == like.shape == (1, 3, SIZE_PX, SIZE_PX)
        assert pv.dtype == like.dtype and pv.device == like.device
    bad = SimpleProcessorWithWrongSize()
    runner2 = copy.copy(runner)
    runner2.processor = bad
    with pytest.raises(ValueError, match="preprocessed crop has shape"):
        h.crop_pixel_values(runner2, crops, like)
    runner3 = copy.copy(runner)
    runner3.processor = object()
    with pytest.raises(RuntimeError, match="image_processor"):
        h.crop_pixel_values(runner3, crops, like)


class SimpleProcessorWithWrongSize:
    def __init__(self):
        self.image_processor = CLIPImageProcessor(size={"shortest_edge": 28}, crop_size={"height": 28, "width": 28}, resample=3)


REAL_336 = CLIPImageProcessor(size={"shortest_edge": 336}, crop_size={"height": 336, "width": 336}, resample=3)   # LLaVA-1.5's settings


def _processor_geometry(w, h):
    """Resize (short side -> 336, long side int-truncated) and centre-crop offsets of the CLIP processor."""
    short, long_ = (w, h) if w <= h else (h, w)
    new_long = int(336 * long_ / short)
    rw, rh = (336, new_long) if w <= h else (new_long, 336)
    return rw, rh, (rw - 336) // 2, (rh - 336) // 2


def test_the_real_processor_maps_non_square_crop_boxes_by_resize_then_centre_crop_without_distortion():
    # integer boxes are up to 2 px non-square; ramp images show exactly where each output pixel comes from
    for bw, bh in [(100, 102), (101, 100), (60, 62), (62, 60), (30, 32), (120, 118), (168, 170), (170, 168)]:
        kx, ky = 255 // (bw - 1), 255 // (bh - 1)                                                   # integer ramp slopes (>= 1)
        arr = np.zeros((bh, bw, 3), np.uint8)
        arr[:, :, 0] = (np.arange(bw) * kx)[None, :]
        arr[:, :, 1] = (np.arange(bh) * ky)[:, None]
        pv = REAL_336(images=Image.fromarray(arr), return_tensors="pt")["pixel_values"]
        assert tuple(pv.shape) == (1, 3, 336, 336)                                                  # always the model's square input
        mean, std = np.array(REAL_336.image_mean)[:, None, None], np.array(REAL_336.image_std)[:, None, None]
        img = (pv[0].numpy() * std + mean) * 255.0
        rw, rh, left, top = _processor_geometry(bw, bh)
        sx, sy = rw / bw, rh / bh
        assert abs(sx / sy - 1) < 0.01                                                              # per-axis scales differ by < 1 %
        u = np.arange(336)
        src_x, src_y = (left + u + 0.5) / sx - 0.5, (top + u + 0.5) / sy - 0.5                      # source pixel of output column / row u
        mid = slice(40, 296)                                                                        # away from the clamped borders
        assert np.abs(img[0, 168, mid] / kx - src_x[mid]).max() < 0.3, (bw, bh)                     # affine, as the analytic map says
        assert np.abs(img[1, mid, 168] / ky - src_y[mid]).max() < 0.3, (bw, bh)
        assert np.all(np.diff(img[0, 168, mid]) >= 0) and np.all(np.diff(img[1, mid, 168]) >= 0)      # never decreasing: no flip or fold
        assert img[0, 168, 295] - img[0, 168, 40] > 0 and img[1, 295, 168] - img[1, 40, 168] > 0       # ... and really increasing


@pytest.mark.parametrize("w,h", [(640, 480), (480, 640), (333, 500), (968, 1296), (336, 336), (1000, 50), (200, 150), (500, 375),
                                 (1296, 968), (97, 33), (50, 1000)])
@pytest.mark.parametrize("side", [12, 8])
def test_the_region_the_model_sees_of_a_crop_is_the_ideal_window_up_to_the_documented_rounding(w, h, side):
    """The crop box covers the ideal window (floor / ceil) and may be up to 2 px non-square; the processor then trims
    the longer axis symmetrically (centre crop).  So each edge of what the model sees is off the ideal window by at most
    the 1 px of box rounding, plus half the width/height difference, plus one resized pixel of truncation."""
    from src.patch_geometry import window_box_float
    for r in range(25 - side):
        for c in range(25 - side):
            fx0, fy0, fx1, fy1 = window_box_float(w, h, r, c, side)
            x0, y0, x1, y1 = window_box(w, h, r, c, side)
            bw, bh = x1 - x0, y1 - y0
            assert abs(bw - bh) <= 2                                                                # the up-to-2-px non-squareness
            assert x0 <= fx0 + 1e-6 and y0 <= fy0 + 1e-6 and x1 >= fx1 - 1e-6 and y1 >= fy1 - 1e-6   # the box covers the window
            rw, rh, left, top = _processor_geometry(bw, bh)
            sx, sy = rw / bw, rh / bh
            cx0, cx1 = x0 + left / sx, x0 + (left + 336) / sx                                       # the part of the SOURCE that
            cy0, cy1 = y0 + top / sy, y0 + (top + 336) / sy                                         # reaches the 336 x 336 input
            bound = 1.0 + abs(bw - bh) / 2 + min(bw, bh) / 336 + 1e-6
            for got_edge, want_edge in ((cx0, fx0), (cx1, fx1), (cy0, fy0), (cy1, fy1)):
                assert abs(got_edge - want_edge) <= bound, (w, h, side, r, c, got_edge, want_edge, bound)


def test_encoding_a_crop_equals_the_runners_own_capture_route_on_an_identical_model():
    rs, runner = make()
    img = photo()
    scored = rs.score(img, "q")
    h = hrr(runner, n_crops=1)
    crops, _ = h.crop_images(img, h.select(scored.scores))
    pv = h.crop_pixel_values(runner, crops, runner.current_prompt.pixel_values)[0]
    tokens = h.encode_crop(runner, pv, scored.T)
    assert tokens.shape == scored.T.shape == (16, 48) and tokens.dtype == scored.T.dtype and tokens.device.type == "cpu"
    ids, _ = tiny_inputs()
    other = LlavaRunner(tiny_llava(), TinyProcessor(), generation=GEN)                         # same seed -> identical weights
    other.prepare_tensors(ids, torch.ones_like(ids), pv)
    assert torch.equal(other.extract_features().T, tokens)                                      # LlavaFeatureCapture route
    cfg = runner.model.config
    direct = runner.model.get_image_features(pixel_values=pv, vision_feature_layer=cfg.vision_feature_layer,
                                             vision_feature_select_strategy=cfg.vision_feature_select_strategy)
    assert torch.equal(direct[0], tokens)
    assert not torch.equal(tokens, scored.T)                                                    # a crop is NOT the original view


def test_crop_features_follow_the_runners_own_layer_and_strategy_not_a_mutated_model_config():
    rs, runner = make()
    img = photo(seed=29)
    scored = rs.score(img, "q")
    h = hrr(runner, n_crops=1)
    crops, _ = h.crop_images(img, h.select(scored.scores))
    pv = h.crop_pixel_values(runner, crops, runner.current_prompt.pixel_values)[0]
    own = runner.extract_features(dataclasses.replace(runner.current_prompt, pixel_values=pv)).T     # how T itself is made
    assert torch.equal(h.encode_crop(runner, pv, scored.T), own)
    cfg = runner.model.config
    cfg.vision_feature_layer = -1                                    # the model config changes AFTER the runner was built
    other_layer = runner.model.get_image_features(pixel_values=pv, vision_feature_layer=cfg.vision_feature_layer,
                                                  vision_feature_select_strategy=cfg.vision_feature_select_strategy)[0]
    assert not torch.equal(other_layer, own)                         # the mutation WOULD change the features (the test is meaningful)
    assert torch.equal(h.encode_crop(runner, pv, scored.T), own)     # ... but HRR still uses the runner's own layer
    cfg.vision_feature_select_strategy = "full"                      # would give 17 tokens per crop
    assert torch.equal(h.encode_crop(runner, pv, scored.T), own)
    assert h.apply(runner, scored, img).tokens.shape == (32, 48)
    assert runner.current_prompt is scored.prepared                  # encoding a crop never touches the runner's prompt state


# ============================================================================ the original tokens and the crop-token order
@pytest.mark.parametrize("n_crops", [1, 2])
def test_original_tokens_stay_bit_identical_and_crop_tokens_follow_in_selection_order(n_crops):
    rs, runner = make()
    img = photo(120, 90, seed=1)
    scored = rs.score(img, "What is it?")
    T0 = scored.T.clone()
    S0 = scored.scores.S.clone()
    h = hrr(runner, n_crops=n_crops)
    res = h.apply(runner, scored, img)
    assert isinstance(res, HRRResult) and res.tokens.shape == (16 * (1 + n_crops), 48) and (res.n_base, res.n_extra) == (16, 16 * n_crops)
    assert torch.equal(res.tokens[:16], T0)                                                     # the originals come first, unchanged
    assert torch.equal(scored.T, T0) and torch.equal(scored.scores.S, S0)                       # and the inputs were never modified
    assert res.tokens.data_ptr() != scored.T.data_ptr()                                         # a NEW tensor
    windows = h.select(scored.scores)
    crops, boxes = h.crop_images(img, windows)
    for k, (crop, win) in enumerate(zip(crops, windows)):
        pv = h.crop_pixel_values(runner, [crop], runner.current_prompt.pixel_values)[0]
        assert torch.equal(res.tokens[16 * (k + 1): 16 * (k + 2)], h.encode_crop(runner, pv, scored.T)), k
        assert res.crops[k].window == win and res.crops[k].box == boxes[k]
    assert windows[0].mass >= (windows[1].mass if n_crops == 2 else 0)
    res.tokens[:] = 0                                                                            # tampering with the result...
    assert torch.equal(scored.T, T0)                                                             # ...cannot touch the scored image


def test_the_first_crop_does_not_depend_on_how_many_crops_are_requested():
    rs, runner = make()
    img = photo(120, 90, seed=2)
    scored = rs.score(img, "q")
    one = hrr(runner, n_crops=1).apply(runner, scored, img)
    two = hrr(runner, n_crops=2).apply(runner, scored, img)
    assert torch.equal(two.tokens[:32], one.tokens)                                              # one vision pass per crop, batch size 1


def test_apply_is_deterministic_and_repeatable_while_the_prompt_is_current():
    rs, runner = make()
    img = photo(seed=3)
    scored = rs.score(img, "q")
    h = hrr(runner, n_crops=2)
    a, b = h.apply(runner, scored, img), h.apply(runner, scored, img)
    assert torch.equal(a.tokens, b.tokens) and torch.equal(a.token_ids, b.token_ids) and a.answer == b.answer


# ============================================================================ the existing generation flow
def test_generation_uses_the_runners_existing_flow_with_the_extended_visual_sequence():
    rs, runner = make()
    img = photo(seed=4)
    scored = rs.score(img, "What is it?")
    res = hrr(runner, n_crops=2).apply(runner, scored, img)
    direct = runner.generate_from_tokens(res.tokens)
    assert torch.equal(res.token_ids, direct.token_ids) and res.answer == direct.text and res.token_ids.numel() > 0
    p = runner.current_prompt
    emb, mask = runner.build_inputs_embeds(res.tokens)
    assert emb.shape[1] == p.prompt_len - 16 + 48 and mask.shape == (1, emb.shape[1])
    text = runner.language_model.get_input_embeddings()(p.input_ids).detach()
    s = p.image_start
    assert torch.equal(emb[:, :s], text[:, :s]) and torch.equal(emb[:, s + 48:], text[:, s + 16:])      # the prompt text is untouched
    assert torch.equal(emb[0, s:s + 48], res.tokens)                                                      # visual slot = originals + crops


def test_baseline_generation_and_the_model_are_unchanged_by_hrr():
    rs, runner = make()
    img = photo(seed=5)
    scored = rs.score(img, "q")
    before = runner.generate_baseline()
    gen_before = dict(runner.generation)
    sd = {k: v.clone() for k, v in runner.model.state_dict().items()}
    prompt = runner.current_prompt
    hrr(runner, n_crops=2).apply(runner, scored, img)
    after = runner.generate_baseline()
    assert torch.equal(before.token_ids, after.token_ids) and runner.generation == gen_before
    assert all(torch.equal(v, runner.model.state_dict()[k]) for k, v in sd.items())
    assert runner.current_prompt is prompt and scored.prepared is prompt                                   # the prompt state is untouched
    assert not runner.model.training and not any(p.requires_grad and p.grad is not None for p in runner.model.parameters())


def test_ht_and_sr_still_work_on_the_same_scored_image_after_hrr():
    rs, runner = make()
    img = photo(seed=6)
    scored = rs.score(img, "q")
    ht_before = HardTokenSelector(6, budgets=(6,)).apply(runner, scored)
    sr_before = SoftReweighter("amplify", gamma=0.5).apply(runner, scored)
    hrr(runner, n_crops=2).apply(runner, scored, img)
    ht_after = HardTokenSelector(6, budgets=(6,)).apply(runner, scored)
    sr_after = SoftReweighter("amplify", gamma=0.5).apply(runner, scored)
    assert torch.equal(ht_before.token_ids, ht_after.token_ids) and torch.equal(sr_before.token_ids, sr_after.token_ids)


# ============================================================================ zero crops and the duplicate control
@pytest.mark.parametrize("region", ["densest", "center", "random", "bbox"])
def test_zero_crops_is_the_identity_and_equals_the_baseline_exactly(region):
    rs, runner = make()
    img = photo(seed=7)
    scored = rs.score(img, "What is it?")
    spy = Spy(runner)
    base = runner.generate_baseline()
    spy.vision.clear()                                                                   # the baseline runs its own vision pass
    res = hrr(runner, n_crops=0, region=region).apply(runner, scored)                   # no image needed
    assert torch.equal(res.token_ids, base.token_ids) and res.answer == base.text
    assert torch.equal(res.tokens, scored.T) and res.tokens.data_ptr() != scored.T.data_ptr()
    assert (res.n_base, res.n_extra, res.crops, res.n_crops) == (16, 0, [], 0)
    assert spy.vision == [] and spy.gen == [(16, 48)]                                    # no vision pass; the 16 original tokens only
    e0, m = runner.build_inputs_embeds(scored.T)
    e1, _ = runner.build_inputs_embeds(res.tokens)
    with torch.no_grad():
        assert torch.equal(runner.language_model(inputs_embeds=e0, attention_mask=m).logits,
                           runner.language_model(inputs_embeds=e1, attention_mask=m).logits)          # identical logits too
    spy.vision.clear(); spy.gen.clear()
    with_image = hrr(runner, n_crops=0, region=region).apply(runner, scored, img)               # the right image: verified, then unused
    assert torch.equal(with_image.token_ids, base.token_ids) and with_image.answer == base.text
    assert torch.equal(with_image.tokens, scored.T) and spy.vision == [] and spy.gen == [(16, 48)]
    for same in (img.copy(), img.convert("RGBA")):                                               # same pixels: accepted
        assert torch.equal(hrr(runner, n_crops=0, region=region).apply(runner, scored, same).token_ids, base.token_ids)


def test_zero_crops_verifies_a_supplied_image_but_accepts_none():
    rs, runner = make()
    img = photo(120, 90, seed=8)
    scored = rs.score(img, "q")
    base = runner.generate_baseline()
    spy = Spy(runner)
    h = hrr(runner, n_crops=0)
    for wrong in (photo(120, 90, seed=99), img.transpose(Image.FLIP_LEFT_RIGHT), img.resize((60, 45)), img.convert("L")):
        with pytest.raises(ValueError, match="does not match the prepared prompt"):
            h.apply(runner, scored, wrong)
    with pytest.raises(TypeError, match="PIL image"):
        h.apply(runner, scored, np.asarray(img))
    assert spy.vision == [] and spy.gen == []                                                    # refused before any generation
    ok = h.apply(runner, scored, None)                                                           # no image consumed: allowed
    assert torch.equal(ok.token_ids, base.token_ids) and ok.answer == base.text and spy.vision == [] and spy.gen == [(16, 48)]
    assert (ok.n_extra, ok.crops, ok.info["vision_passes"]) == (0, [], 0)
    with pytest.raises(ValueError, match="needs the original image"):                          # but one or more crops still need it
        hrr(runner, n_crops=1).apply(runner, scored, None)


# ============================================================================ safeguards (all BEFORE any vision pass / generation)
def test_a_stale_prompt_is_refused_before_anything_is_encoded_or_generated():
    rs, runner = make()
    img = photo(seed=9)
    s1 = rs.score(img, "What is it?")
    rs.score(img, "Is the light on?")                                                           # the runner moved on
    spy = Spy(runner)
    for n in (0, 2):                                                                             # zero crops is checked too
        with pytest.raises(RuntimeError, match="Stale scored result"):
            hrr(runner, n_crops=n).apply(runner, s1, img)
    s3 = rs.score(img, "What is it?")                                                           # same question prepared again: also stale
    spy.vision.clear()                                                                           # scoring ran its own vision pass
    with pytest.raises(RuntimeError, match="Stale scored result"):
        hrr(runner, n_crops=1).apply(runner, s1, img)
    gc.collect()
    assert s1.prepared is None                                                                   # the old state object was released
    assert spy.vision == [] and spy.gen == []
    assert hrr(runner, n_crops=1).apply(runner, s3, img).n_extra == 16 and spy.vision == [1] and len(spy.gen) == 1


def test_the_image_must_be_the_one_the_prompt_was_prepared_from():
    rs, runner = make()
    img = photo(120, 90, seed=10)
    scored = rs.score(img, "q")
    spy = Spy(runner)
    h = hrr(runner, n_crops=2)
    other = photo(120, 90, seed=11)
    for wrong in (other, img.transpose(Image.FLIP_LEFT_RIGHT), img.transpose(Image.ROTATE_90), img.resize((60, 45)), img.convert("L")):
        with pytest.raises(ValueError, match="does not match the prepared prompt"):
            h.apply(runner, scored, wrong)
    with pytest.raises(ValueError, match="needs the original image"):
        h.apply(runner, scored, None)
    with pytest.raises(TypeError, match="PIL image"):
        h.apply(runner, scored, np.asarray(img))
    assert spy.vision == [] and spy.gen == []                                                    # nothing ran
    for same in (img.copy(), img.convert("RGBA"), Image.fromarray(np.asarray(img))):             # same pixels: accepted
        assert h.apply(runner, scored, same).n_extra == 32


def test_pixels_outside_the_visible_region_cannot_matter_and_are_not_detected_pixels_inside_are():
    rs, runner = make()
    img = photo(160, 90, seed=12)                                                                # landscape: the model sees a centred ~90-px band
    scored = rs.score(img, "q")
    vx0, vy0, vx1, vy1 = visible_box_int(160, 90, SIZE_PX)
    assert vx0 > 4 and vx1 < 156
    h = hrr(runner, n_crops=1)
    edited = np.asarray(img).copy()
    edited[:, :vx0 - 2] = 0                                                                      # change only the cropped-away left border
    out = h.apply(runner, scored, Image.fromarray(edited))                                       # identical processor output: accepted,
    assert torch.equal(out.tokens, h.apply(runner, scored, img).tokens)                          # and the crop tokens are the same anyway
    edited = np.asarray(img).copy()
    edited[45, 80] = (255 - edited[45, 80])                                                      # one pixel inside the visible region
    with pytest.raises(ValueError, match="does not match"):
        h.apply(runner, scored, Image.fromarray(edited))


def test_geometry_mismatches_are_refused():
    rs, runner = make()
    img = photo(seed=13)
    scored = rs.score(img, "q")
    spy = Spy(runner)
    with pytest.raises(ValueError, match="built for a 24x24 grid of 14-px patches"):
        HighResReencoder(n_crops=1).apply(runner, scored, img)                                   # default 336-px encoder, tiny runner
    with pytest.raises(ValueError, match="for_runner"):
        HighResReencoder(n_crops=1, side=2, grid=4, patch=7).apply(runner, scored, img)
    with pytest.raises(ValueError, match="T must have shape"):
        hrr(runner, n_crops=1).apply(runner, dataclasses.replace(scored, T=scored.T[:10]), img)
    with pytest.raises(ValueError, match="T must have shape"):
        hrr(runner, n_crops=1).apply(runner, dataclasses.replace(scored, T=scored.T[0]), img)
    bad_scores = dataclasses.replace(scored.scores, S=scored.scores.S[:10])
    with pytest.raises(ValueError, match="S has 10 patches"):
        hrr(runner, n_crops=1).apply(runner, dataclasses.replace(scored, scores=bad_scores), img)
    runner.image_seq_length = 15
    with pytest.raises(ValueError, match="expects 15 image tokens"):
        hrr(runner, n_crops=1).apply(runner, scored, img)
    assert spy.vision == [] and spy.gen == []
    g, p = HighResReencoder.for_runner(runner, side=2).grid, HighResReencoder.for_runner(runner, side=2).patch
    assert (g, p) == (4, 14)


def test_the_context_budget_is_enforced_exactly_before_anything_runs():
    rs, runner = make()
    img = photo(seed=14)
    scored = rs.score(img, "q")
    spy = Spy(runner)
    text = runner.current_prompt.prompt_len - 16
    need = text + 48 + GEN["max_new_tokens"]                                                    # 2 crops: 16 + 32 visual tokens
    cfg = runner.language_model.config
    cfg.max_position_embeddings = need - 1
    with pytest.raises(ValueError, match="exceeds the language model's context"):
        hrr(runner, n_crops=2).apply(runner, scored, img)
    assert spy.vision == [] and spy.gen == []
    cfg.max_position_embeddings = need                                                          # exactly at the limit: accepted
    res = hrr(runner, n_crops=2).apply(runner, scored, img)
    assert res.info["sequence_tokens"] == text + 48 and res.info["max_new_tokens"] == GEN["max_new_tokens"] and res.n_extra == 32
    cfg.max_position_embeddings = text + 32 + GEN["max_new_tokens"] - 1                          # one crop would not fit either
    with pytest.raises(ValueError, match="exceeds the language model's context"):
        hrr(runner, n_crops=1).apply(runner, scored, img)


@pytest.mark.parametrize("n_crops", [0, 1, 2])
@pytest.mark.parametrize("missing", ["absent", None, 0, -1, -16])
def test_max_new_tokens_must_be_present_and_positive_before_anything_runs(n_crops, missing):
    rs, runner = make()
    img = photo(seed=25)
    scored = rs.score(img, "q")
    spy = Spy(runner)
    if missing == "absent":
        del runner.generation["max_new_tokens"]
    else:
        runner.generation["max_new_tokens"] = missing
    expected = ValueError if missing in ("absent", 0, -1, -16) else TypeError
    with pytest.raises(expected, match="max_new_tokens"):
        hrr(runner, n_crops=n_crops).apply(runner, scored, img)
    assert spy.vision == [] and spy.gen == []


@pytest.mark.parametrize("bad", [True, False, 6.0, "6", np.float64(6), [6]])
def test_max_new_tokens_of_an_invalid_type_is_refused(bad):
    rs, runner = make()
    img = photo(seed=26)
    scored = rs.score(img, "q")
    spy = Spy(runner)
    runner.generation["max_new_tokens"] = bad
    with pytest.raises(TypeError, match="max_new_tokens"):
        hrr(runner, n_crops=1).apply(runner, scored, img)
    assert spy.vision == [] and spy.gen == []


def test_max_new_tokens_accepts_a_positive_integer_including_numpy_integers_and_a_missing_generation_dict_is_refused():
    rs, runner = make()
    img = photo(seed=27)
    scored = rs.score(img, "q")
    runner.generation["max_new_tokens"] = np.int64(3)
    res = hrr(runner, n_crops=1).apply(runner, scored, img)
    assert res.info["max_new_tokens"] == 3 and isinstance(res.info["max_new_tokens"], int)
    runner.generation = None
    with pytest.raises(ValueError, match="max_new_tokens"):
        hrr(runner, n_crops=1).apply(runner, scored, img)


@pytest.mark.parametrize("n_crops", [0, 1, 2])
@pytest.mark.parametrize("bad", ["absent", None, 0, -3, True, 6.0, "6"])
def test_max_new_tokens_is_validated_before_the_image_is_processed_or_verified(n_crops, bad):
    rs, runner = make()
    img = photo(120, 90, seed=28)
    scored = rs.score(img, "q")
    spy = Spy(runner)
    real = runner.processor.image_processor
    calls = []
    runner.processor.image_processor = lambda *a, **k: (calls.append(1), real(*a, **k))[1]
    if bad == "absent":
        del runner.generation["max_new_tokens"]
    else:
        runner.generation["max_new_tokens"] = bad
    wrong = photo(120, 90, seed=99)                                                              # would ALSO fail the identity check
    for image in (img, wrong, None):
        with pytest.raises((ValueError, TypeError), match="max_new_tokens"):                     # the budget error wins every time
            hrr(runner, n_crops=n_crops).apply(runner, scored, image)
    assert calls == [] and spy.vision == [] and spy.gen == []


def test_the_visual_token_budget_is_checked_first_even_if_the_attribute_is_changed_later():
    rs, runner = make()
    img = photo(seed=15)
    scored = rs.score(img, "q")
    spy = Spy(runner)
    h = hrr(runner, n_crops=2)
    h.max_visual_tokens = 47                                                                      # below the 48 tokens two crops need
    with pytest.raises(ValueError, match="max_visual_tokens"):
        h.apply(runner, scored, img)
    assert spy.vision == [] and spy.gen == []
    h.max_visual_tokens = 48
    assert h.apply(runner, scored, img).n_tokens == 48


# ============================================================================ vision passes, regions, margins, controls
def test_exactly_one_single_image_vision_pass_per_crop():
    rs, runner = make()
    img = photo(seed=16)
    scored = rs.score(img, "q")
    spy = Spy(runner)
    for n, region, expected in ((1, "densest", [1]), (2, "densest", [1, 1]), (1, "bbox", [1]), (2, "center", [1, 1]), (2, "random", [1, 1]),
                                (0, "densest", [])):
        spy.vision.clear()
        res = hrr(runner, n_crops=n, region=region, seed=1).apply(runner, scored, img)
        assert spy.vision == expected, (n, region)                                              # batch size 1 each: like the base image
        assert res.info["vision_passes"] == len(expected)


@pytest.mark.parametrize("region", ["densest", "center", "random", "bbox"])
def test_every_region_strategy_runs_end_to_end_inside_the_visible_region(region):
    rs, runner = make()
    img = photo(120, 90, seed=17)
    scored = rs.score(img, "q")
    n = 1 if region == "bbox" else 2
    h = hrr(runner, n_crops=n, region=region, seed=4, side=2)
    res = h.apply(runner, scored, img)
    vb = visible_box_int(120, 90, SIZE_PX)
    assert res.tokens.shape == (16 * (1 + n), 48) and torch.isfinite(res.tokens).all() and res.region == region
    for c in res.crops:
        assert vb[0] <= c.box[0] < c.box[2] <= vb[2] and vb[1] <= c.box[1] < c.box[3] <= vb[3]
        assert c.zoom == pytest.approx(c.window.zoom) and c.source_gain >= 1.0
    again = HighResReencoder.for_runner(runner, n_crops=n, region=region, seed=4, side=2).apply(runner, scored, img)
    assert torch.equal(again.tokens, res.tokens)                                                  # seeded and deterministic


def test_a_margin_enlarges_the_crop_keeping_it_square_and_inside_the_visible_region():
    rs, runner = make()
    img = photo(120, 90, seed=18)
    scored = rs.score(img, "q")
    plain = hrr(runner, n_crops=1, side=1).apply(runner, scored, img)
    grown = hrr(runner, n_crops=1, side=1, margin=1).apply(runner, scored, img)                  # 1 patch + 1 on each side = 3 patches
    assert plain.crops[0].window.side == 1 and grown.crops[0].window.side == 3
    bw = lambda c: c.box[2] - c.box[0]
    assert bw(grown.crops[0]) > bw(plain.crops[0]) and grown.crops[0].zoom == pytest.approx(4 / 3)
    full = hrr(runner, n_crops=1, side=2, margin=1).apply(runner, scored, img)                    # 2 + 2 = the whole grid: zoom 1x, the visible region
    assert full.crops[0].window.side == 4 and full.crops[0].box == visible_box_int(120, 90, SIZE_PX)


def test_source_gain_accounts_for_the_source_resolution():
    assert _source_gain(968, 484, 336) == pytest.approx(2.0)                                      # VizWiz-like: a 2x zoom really gains 2x
    assert _source_gain(480, 240, 336) == pytest.approx(480 / 336)                                # COCO-like: the crop only recovers what the base lost
    assert _source_gain(90, 45, 336) == 1.0 and _source_gain(336, 336, 336) == 1.0                # tiny sources / the whole view: nothing gained
    assert _source_gain(3000, 3000, 336) == 1.0 and _source_gain(3000, 1500, 336) == pytest.approx(2.0)


def test_apply_through_the_runner_scorer_call_matches_score_then_apply():
    rs, runner = make()
    img = photo(seed=19)
    h = hrr(runner, n_crops=2)
    via_call = h(rs, img, "What is it?")
    via_apply = h.apply(runner, rs.score(img, "What is it?"), img)
    assert torch.equal(via_call.tokens, via_apply.tokens) and torch.equal(via_call.token_ids, via_apply.token_ids)


def test_result_info_reports_the_budgets_and_the_geometry():
    rs, runner = make()
    img = photo(seed=20)
    scored = rs.score(img, "q")
    res = hrr(runner, n_crops=2).apply(runner, scored, img)
    p = runner.current_prompt
    assert res.info["grid"] == 4 and res.info["patch"] == 14 and res.info["model_size"] == 56 and res.info["image_size"] == img.size
    assert res.info["text_tokens"] == p.prompt_len - 16 and res.info["visual_tokens"] == 48 and res.info["vision_passes"] == 2
    assert res.info["max_position_embeddings"] == 512 and res.n_tokens == 48
    assert isinstance(res.crops[0], CropInfo) and res.answer is not None


# ============================================================================ dtype, edge cases, CPU only
def test_bfloat16_model_keeps_the_token_dtype_and_the_image_check_still_works():
    rs, runner = make(tiny_llava().to(torch.bfloat16))
    img = photo(seed=21)
    scored = rs.score(img, "q")
    assert scored.T.dtype == torch.bfloat16
    res = hrr(runner, n_crops=2).apply(runner, scored, img)
    assert res.tokens.dtype == torch.bfloat16 and torch.equal(res.tokens[:16], scored.T) and torch.isfinite(res.tokens.float()).all()
    with pytest.raises(ValueError, match="does not match"):
        hrr(runner, n_crops=1).apply(runner, scored, photo(seed=77))


@pytest.mark.parametrize("like_dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_crop_tokens_take_the_dtype_of_the_original_tokens_whatever_the_model_dtype(like_dtype):
    rs, runner = make(tiny_llava().to(torch.bfloat16))                       # a bf16 model, tokens requested in another dtype
    img = photo(seed=24)
    scored = rs.score(img, "q")
    h = hrr(runner, n_crops=1)
    crops, _ = h.crop_images(img, h.select(scored.scores))
    pv = h.crop_pixel_values(runner, crops, runner.current_prompt.pixel_values)[0]
    like = scored.T.to(like_dtype)
    out = h.encode_crop(runner, pv, like)
    assert out.dtype == like_dtype and out.device.type == "cpu" and out.shape == like.shape
    assert torch.equal(out, h.encode_crop(runner, pv, scored.T).to(like_dtype))      # the same values, only the dtype differs
    full = h.apply(runner, dataclasses.replace(scored, T=like), img)
    assert full.tokens.dtype == like_dtype and torch.equal(full.tokens[:16], like)


@pytest.mark.parametrize("w,h", [(56, 56), (57, 56), (20, 15), (1000, 50), (50, 1000), (200, 150), (33, 97)])
def test_unusual_image_sizes_work_end_to_end(w, h):
    rs, runner = make()
    img = photo(w, h, seed=22)
    scored = rs.score(img, "q")
    res = hrr(runner, n_crops=2).apply(runner, scored, img)
    assert res.tokens.shape == (48, 48) and torch.isfinite(res.tokens).all() and torch.equal(res.tokens[:16], scored.T)
    vb = visible_box_int(w, h, SIZE_PX)
    assert all(vb[0] <= c.box[0] < c.box[2] <= vb[2] and vb[1] <= c.box[1] < c.box[3] <= vb[3] for c in res.crops)


def test_no_cuda_context_is_ever_created():
    # Process-global state: another test module may already have initialised CUDA before this one runs, so the check is
    # "HRR did not initialise it" (before -> after) plus "everything it touched is on the CPU", not an absolute.
    before = torch.cuda.is_initialized()
    rs, runner = make()
    img = photo(seed=23)
    res = hrr(runner, n_crops=2).apply(runner, rs.score(img, "q"), img)
    assert runner.device.type == "cpu" and res.tokens.device.type == "cpu" and res.token_ids.device.type == "cpu"
    assert torch.cuda.is_initialized() == before                                                 # HRR changed nothing
    if not before:
        assert not torch.cuda.is_initialized()


def test_importing_the_module_stays_free_of_torch_and_pil():
    import subprocess
    code = ("import sys; sys.path.insert(0, %r); import src.hrr_reencoding as m; "
            "bad = [x for x in ('torch', 'transformers', 'PIL', 'yaml') if x in sys.modules]; assert not bad, bad; print('ok')") % str(ROOT)
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr
