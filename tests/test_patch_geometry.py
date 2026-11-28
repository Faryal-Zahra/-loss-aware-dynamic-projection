"""
Tests for src/patch_geometry.py (LLaVA-1.5 patch / window <-> original image geometry).  CPU only.

* The resize + centre-crop rule is compared with transformers' own functions and with the REAL LLaVA-1.5
  image processor (pixel for pixel).
* Patch and window boxes are checked analytically, against the real processor's output (a marker painted at
  the box lands exactly in the expected patch / window) and at every boundary (off-by-one).
* Grounding-mask tests use TUNING-split VizWiz images only (VQA index < data.vizwiz_heldout_start); the
  held-out split is never read.

Nothing is trained, nothing is written, no GPU is used.
"""

import json
import math
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import patch_geometry as pg  # noqa: E402
from src.patch_geometry import (GRID, MASK_SIZE_TOLERANCE_PX, N_PATCHES, PATCH, SIZE, bounding_region,  # noqa: E402
                                crop_geometry, index_to_rc, mask_to_patch_coverage, patch_boxes, rc_to_index,
                                visible_box, visible_box_int, window_box, window_box_float, window_patch_indices)

# shapes: landscape, portrait, square, odd sizes, extreme aspect ratios, smaller than 336, equal to 336
SHAPES = [(640, 480), (480, 640), (333, 500), (336, 336), (337, 336), (336, 337), (1001, 77), (77, 1001),
          (200, 150), (150, 200), (968, 1296), (1224, 1632), (360, 480), (1000, 750), (672, 672)]
PURE_SHAPES = SHAPES + [(1, 1), (2, 5000), (5000, 2), (1, 336), (336, 1)]


# ---------------------------------------------------------------------------- the real processor
@pytest.fixture(scope="module")
def processor():
    """The LLaVA-1.5 image processor from the local HF cache (no download); the same configuration built
    by hand if the cache is absent."""
    from transformers import AutoImageProcessor, CLIPImageProcessor
    try:
        return AutoImageProcessor.from_pretrained("llava-hf/llava-1.5-7b-hf", local_files_only=True)
    except Exception:
        return CLIPImageProcessor(size={"shortest_edge": 336}, crop_size={"height": 336, "width": 336}, resample=3,
                                  do_center_crop=True, image_mean=[0.48145466, 0.4578275, 0.40821073],
                                  image_std=[0.26862954, 0.26130258, 0.27577711])


def test_processor_uses_resize_short_side_then_centre_crop_not_padding(processor):
    assert processor.do_resize and processor.do_center_crop
    assert processor.size == {"shortest_edge": SIZE} and processor.crop_size == {"height": SIZE, "width": SIZE}
    assert int(processor.resample) == 3                                       # PIL BICUBIC


# ---------------------------------------------------------------------------- constants and the resize / crop rule
def test_constants():
    assert (SIZE, PATCH, GRID, N_PATCHES) == (336, 14, 24, 576)


@pytest.mark.parametrize("w,h,rw,rh", [(640, 480, 448, 336), (480, 640, 336, 448), (333, 500, 336, 504),
                                       (336, 336, 336, 336), (1001, 77, 4368, 336)])
def test_resize_and_crop_offsets_known_values(w, h, rw, rh):
    g = crop_geometry(w, h)
    assert (g.resized_w, g.resized_h) == (rw, rh)
    assert (g.left, g.top) == ((rw - 336) // 2, (rh - 336) // 2)


@pytest.mark.parametrize("w,h", PURE_SHAPES)
def test_resize_size_equals_transformers_function(w, h):
    from transformers.image_transforms import get_resize_output_image_size
    from transformers.image_utils import ChannelDimension
    ref = get_resize_output_image_size(np.zeros((h, w, 3)), size=336, default_to_square=False,
                                       input_data_format=ChannelDimension.LAST)
    g = crop_geometry(w, h)
    assert (g.resized_h, g.resized_w) == tuple(ref)
    assert min(g.resized_w, g.resized_h) == 336


@pytest.mark.parametrize("w,h", SHAPES)
def test_matches_the_real_processor_pixel_for_pixel(processor, w, h):
    rng = np.random.default_rng(w * 7919 + h)
    arr = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    g = crop_geometry(w, h)
    resized = processor.resize(arr, size={"shortest_edge": SIZE}, resample=processor.resample,
                               input_data_format="channels_last", data_format="channels_last")
    assert resized.shape[:2] == (g.resized_h, g.resized_w)                    # the resize size
    cropped = processor.center_crop(resized, size=processor.crop_size, input_data_format="channels_last",
                                    data_format="channels_last")
    assert np.array_equal(cropped, resized[g.top:g.top + SIZE, g.left:g.left + SIZE])    # the crop offsets
    pv = processor(images=Image.fromarray(arr), return_tensors="np")["pixel_values"][0]
    mean, std = np.array(processor.image_mean, np.float32), np.array(processor.image_std, np.float32)
    expected = ((cropped.astype(np.float32) / 255 - mean) / std).transpose(2, 0, 1)
    assert pv.shape == (3, SIZE, SIZE) and np.abs(pv - expected).max() < 1e-5   # the whole pipeline


@pytest.mark.parametrize("bad", [(0, 5), (5, 0), (-1, 5), (5, -3)])
def test_invalid_image_sizes_are_refused(bad):
    with pytest.raises(ValueError, match="invalid image size"):
        crop_geometry(*bad)
    with pytest.raises(ValueError):
        patch_boxes(*bad)


@pytest.mark.parametrize("bad", [(640.0, 480), (640, "480"), (True, 480), (None, 480)])
def test_non_integer_image_sizes_are_refused(bad):
    with pytest.raises(TypeError, match="integer"):
        crop_geometry(*bad)


def test_numpy_integer_sizes_are_accepted():
    assert crop_geometry(np.int64(640), np.int32(480)) == crop_geometry(640, 480)


def test_visible_box_known_values():
    assert visible_box(672, 672) == (0.0, 0.0, 672.0, 672.0)
    x0, y0, x1, y1 = visible_box(640, 480)                                    # 640x480 -> 448x336, left = 56
    assert (x0, y0, x1, y1) == pytest.approx((80.0, 0.0, 560.0, 480.0))
    x0, y0, x1, y1 = visible_box(480, 640)
    assert (x0, y0, x1, y1) == pytest.approx((0.0, 80.0, 480.0, 560.0))
    assert visible_box(333, 500)[1] == pytest.approx(84 / (504 / 500))        # odd sizes: truncated resize, per-axis scale


@pytest.mark.parametrize("w,h", PURE_SHAPES)
def test_the_visible_region_is_inside_the_image_and_cuts_only_the_long_side(w, h):
    x0, y0, x1, y1 = visible_box(w, h)
    assert -1e-9 <= x0 and x1 <= w + 1e-9 and -1e-9 <= y0 and y1 <= h + 1e-9
    g = crop_geometry(w, h)
    if w == h:
        assert (x0, y0, x1, y1) == pytest.approx((0, 0, w, h))
    elif w > h:                                        # landscape: the full height and a centred width of about h
        assert (y0, y1) == pytest.approx((0, h))
        assert -1e-9 <= (x1 - x0) - h <= h / g.resized_w + 1e-9                  # truncated resize: at most h / resized_w wider
        assert abs(x0 - (w - x1)) <= 1 / g.scale_x + 1e-9                    # centred up to one resized pixel (floor offset)
    else:                                              # portrait
        assert (x0, x1) == pytest.approx((0, w))
        assert -1e-9 <= (y1 - y0) - w <= w / g.resized_h + 1e-9
        assert abs(y0 - (h - y1)) <= 1 / g.scale_y + 1e-9


def test_visible_box_int_is_the_covering_integer_box_of_the_visible_region():
    assert visible_box_int(672, 672) == (0, 0, 672, 672)
    assert visible_box_int(640, 480) == (80, 0, 560, 480) and visible_box_int(480, 640) == (0, 80, 480, 560)
    x0, y0, x1, y1 = visible_box(333, 500)                                    # a non-integer edge: y0 = 83.33
    assert (y0, y1) == pytest.approx((84 / 1.008, 420 / 1.008)) and visible_box_int(333, 500)[1] == 83 and visible_box_int(333, 500)[3] == math.ceil(y1 - 1e-7)
    for w, h in PURE_SHAPES:
        f, i = visible_box(w, h), visible_box_int(w, h)
        assert 0 <= i[0] <= f[0] + 1e-9 and 0 <= i[1] <= f[1] + 1e-9 and i[2] >= f[2] - 1e-9 and i[3] >= f[3] - 1e-9
        assert i[2] <= w and i[3] <= h
        assert f[0] - i[0] < 1 and f[1] - i[1] < 1 and i[2] - f[2] < 1 and i[3] - f[3] < 1          # less than one pixel of rounding


# ---------------------------------------------------------------------------- patches
def test_square_image_boxes_tile_the_image_row_major():
    b = patch_boxes(672, 672)
    assert b.shape == (N_PATCHES, 4)
    assert np.allclose(b[0], [0, 0, 28, 28]) and np.allclose(b[575], [644, 644, 672, 672])
    assert np.allclose(b[1], [28, 0, 56, 28]) and np.allclose(b[24], [0, 28, 28, 56])   # next col, then next row


@pytest.mark.parametrize("w,h", PURE_SHAPES)
def test_patch_boxes_tile_the_visible_region_in_row_major_order(w, h):
    b = patch_boxes(w, h).reshape(GRID, GRID, 4)
    x0, y0, x1, y1 = visible_box(w, h)
    assert b[0, 0, 0] == pytest.approx(x0) and b[0, 0, 1] == pytest.approx(y0)
    assert b[-1, -1, 2] == pytest.approx(x1) and b[-1, -1, 3] == pytest.approx(y1)
    assert np.allclose(b[:, :-1, 2], b[:, 1:, 0]) and np.allclose(b[:-1, :, 3], b[1:, :, 1])    # neighbours touch
    assert (np.diff(b[:, :, 0], axis=1) > 0).all() and (np.diff(b[:, :, 1], axis=0) > 0).all()  # col -> x, row -> y
    assert np.allclose(b[:, :, 0], b[0:1, :, 0]) and np.allclose(b[:, :, 1], b[:, 0:1, 1])      # rows share y, cols share x
    g = crop_geometry(w, h)
    assert np.allclose(b[..., 2] - b[..., 0], PATCH / g.scale_x) and np.allclose(b[..., 3] - b[..., 1], PATCH / g.scale_y)


def test_patch_boxes_are_deterministic_and_wide_image_is_centred():
    assert np.array_equal(patch_boxes(640, 480), patch_boxes(640, 480))
    b = patch_boxes(640, 480)                                                 # resized 448x336, left = 56, scale 0.7
    assert b[0, 0] == pytest.approx(56 / 0.7) and b[0, 1] == 0 and b[:, 2].max() == pytest.approx(392 / 0.7)


@pytest.mark.parametrize("w,h", [(640, 480), (480, 640), (333, 500), (336, 336), (360, 480), (1000, 750)])
@pytest.mark.parametrize("patch", [0, 23, 552, 575, 300, 137, 12 * 24 + 12])
def test_marker_in_a_patch_box_lands_in_exactly_that_patch_of_the_real_processor_output(processor, w, h, patch):
    rng = np.random.default_rng(w + h)
    base = rng.integers(60, 200, (h, w, 3), dtype=np.uint8)
    b = patch_boxes(w, h)[patch]
    bw, bh = b[2] - b[0], b[3] - b[1]
    x0, x1 = int(np.ceil(b[0] + 0.25 * bw)), int(np.floor(b[2] - 0.25 * bw))
    y0, y1 = int(np.ceil(b[1] + 0.25 * bh)), int(np.floor(b[3] - 0.25 * bh))
    marked = base.copy()
    marked[y0:y1, x0:x1] = (255, 0, 0)
    pv0 = processor(images=Image.fromarray(base), return_tensors="np")["pixel_values"][0]
    pv1 = processor(images=Image.fromarray(marked), return_tensors="np")["pixel_values"][0]
    delta = np.abs(pv1 - pv0).mean(axis=0).reshape(GRID, PATCH, GRID, PATCH).mean(axis=(1, 3)).reshape(-1)
    order = np.argsort(-delta)
    assert int(order[0]) == patch                                             # the marked patch changed the most ...
    assert delta[order[1]] < 0.05 * delta[order[0]]                           # ... and no other patch noticeably


def test_index_and_row_col_round_trip_row_major():
    for i in range(N_PATCHES):
        r, c = index_to_rc(i)
        assert rc_to_index(r, c) == i and i == r * GRID + c
    assert index_to_rc(0) == (0, 0) and index_to_rc(23) == (0, 23) and index_to_rc(24) == (1, 0) and index_to_rc(575) == (23, 23)


@pytest.mark.parametrize("bad", [-1, 576, 10 ** 6])
def test_index_to_rc_range_errors(bad):
    with pytest.raises(ValueError, match="outside"):
        index_to_rc(bad)


@pytest.mark.parametrize("rc", [(-1, 0), (0, -1), (24, 0), (0, 24)])
def test_rc_to_index_range_errors(rc):
    with pytest.raises(ValueError, match="outside"):
        rc_to_index(*rc)


@pytest.mark.parametrize("bad", [True, 1.0, "3", None])
def test_index_helpers_refuse_non_integers(bad):
    with pytest.raises(TypeError, match="integer"):
        index_to_rc(bad)
    with pytest.raises(TypeError, match="integer"):
        rc_to_index(bad, 0)


def test_grid_size_must_divide():
    with pytest.raises(ValueError, match="multiple"):
        patch_boxes(100, 100, size=336, patch=13)
    assert patch_boxes(100, 100, size=56, patch=14).shape == (16, 4)          # the tiny test geometry (4 x 4 patches)


# ---------------------------------------------------------------------------- windows
def test_window_patch_indices_are_row_major_unique_and_ascending():
    idx = window_patch_indices(1, 2, 3)
    assert idx.tolist() == [26, 27, 28, 50, 51, 52, 74, 75, 76] and idx.dtype == np.int64
    assert np.array_equal(window_patch_indices(0, 0, 24), np.arange(576))     # the full grid
    assert window_patch_indices(5, 7, 1).tolist() == [rc_to_index(5, 7)]
    assert window_patch_indices(12, 12, 12)[[0, -1]].tolist() == [12 * 24 + 12, 23 * 24 + 23]
    for r, c, s in [(0, 0, 12), (12, 12, 12), (3, 9, 8), (16, 16, 8)]:
        idx = window_patch_indices(r, c, s)
        assert len(idx) == s * s and len(set(idx.tolist())) == s * s and (np.diff(idx) > 0).all()
        assert np.array_equal(idx, window_patch_indices(r, c, s))             # deterministic


@pytest.mark.parametrize("args", [(-1, 0, 12), (0, -1, 12), (13, 0, 12), (0, 13, 12), (0, 0, 0), (0, 0, 25), (0, 0, -3),
                                  (24, 24, 1), (1, 0, 24), (0, 1, 24)])
def test_windows_outside_the_grid_are_refused(args):
    with pytest.raises(ValueError):
        window_patch_indices(*args)
    with pytest.raises(ValueError):
        window_box(640, 480, *args)
    with pytest.raises(ValueError):
        window_box_float(640, 480, *args)


@pytest.mark.parametrize("bad", [(0.0, 0, 12), (0, "0", 12), (0, 0, True), (None, 0, 12)])
def test_window_arguments_must_be_integers(bad):
    with pytest.raises(TypeError, match="integer"):
        window_patch_indices(*bad)


def test_window_boundaries_are_exact_with_no_off_by_one():
    assert (window_box(672, 672, 0, 0, 12), window_box(672, 672, 12, 12, 12)) == ((0, 0, 336, 336), (336, 336, 672, 672))
    assert window_box(672, 672, 0, 0, 24) == (0, 0, 672, 672) and window_box(672, 672, 5, 7, 1) == (7 * 28, 5 * 28, 8 * 28, 6 * 28)
    assert window_box(640, 480, 0, 0, 12) == (80, 0, 320, 240)
    assert window_box(640, 480, 12, 12, 12) == (320, 240, 560, 480)
    assert window_box(640, 480, 0, 0, 24) == (80, 0, 560, 480)                # the whole visible region
    assert window_box(480, 640, 0, 0, 12) == (0, 80, 240, 320)
    assert window_box(336, 336, 3, 4, 2) == (4 * 14, 3 * 14, 6 * 14, 5 * 14)  # scale 1: patch grid == pixel grid


def _exact_window_box(w, h, r, c, side):
    """Reference in exact rational arithmetic: floor of the start, ceil of the end, clipped."""
    g = crop_geometry(w, h)
    sx, sy = Fraction(g.resized_w, w), Fraction(g.resized_h, h)
    x0, x1 = (g.left + c * PATCH) / sx, (g.left + (c + side) * PATCH) / sx
    y0, y1 = (g.top + r * PATCH) / sy, (g.top + (r + side) * PATCH) / sy
    return (max(0, math.floor(x0)), max(0, math.floor(y0)), min(w, math.ceil(x1)), min(h, math.ceil(y1)))


def test_float_noise_in_a_box_edge_never_adds_a_pixel_cases_found_in_real_geometry():
    # the float edge is 250.00000000000003 although the exact value is 250: a plain ceil would give 251
    f = window_box_float(242, 500, 0, 0, 12)
    assert f[3] != 250.0 and f[3] == pytest.approx(250.0) and math.ceil(f[3]) == 251
    assert window_box(242, 500, 0, 0, 12)[3] == 250 == _exact_window_box(242, 500, 0, 0, 12)[3]
    # and downwards: 249.99999999999997 must floor to 250, not 249
    g = window_box_float(249, 500, 12, 12, 12)
    assert g[1] != 250.0 and g[1] == pytest.approx(250.0) and math.floor(g[1]) == 249
    assert window_box(249, 500, 12, 12, 12)[1] == 250 == _exact_window_box(249, 500, 12, 12, 12)[1]


def test_window_box_equals_the_exact_rational_reference_over_many_shapes_and_windows():
    rng = np.random.default_rng(2026)
    shapes = SHAPES + [(int(a), int(b)) for a, b in rng.integers(40, 2500, (150, 2))]
    for w, h in shapes:
        for _ in range(25):
            side = int(rng.integers(1, GRID + 1)); r, c = (int(x) for x in rng.integers(0, GRID - side + 1, 2))
            assert window_box(w, h, r, c, side) == _exact_window_box(w, h, r, c, side), (w, h, r, c, side)


def test_window_clipping_is_defensive_and_never_active_for_valid_windows():
    """Exact rational edges of every window already lie inside the image, so clipping cannot change a result."""
    rng = np.random.default_rng(7)
    for w, h in SHAPES + [(int(a), int(b)) for a, b in rng.integers(40, 2500, (100, 2))]:
        g = crop_geometry(w, h)
        sx, sy = Fraction(g.resized_w, w), Fraction(g.resized_h, h)
        for r, c, side in [(0, 0, 24), (0, 0, 1), (23, 23, 1), (0, 23, 1), (23, 0, 1), (12, 12, 12), (0, 12, 12)]:
            x0, x1 = (g.left + c * PATCH) / sx, (g.left + (c + side) * PATCH) / sx
            y0, y1 = (g.top + r * PATCH) / sy, (g.top + (r + side) * PATCH) / sy
            assert 0 <= math.floor(x0) and math.floor(y0) >= 0 and math.ceil(x1) <= w and math.ceil(y1) <= h


@pytest.mark.parametrize("w,h", SHAPES)
def test_window_box_is_consistent_with_patch_boxes_and_covers_the_float_box(w, h):
    pb = patch_boxes(w, h)
    rng = np.random.default_rng(w * 31 + h)
    for _ in range(40):
        side = int(rng.integers(1, GRID + 1)); r, c = (int(x) for x in rng.integers(0, GRID - side + 1, 2))
        f = window_box_float(w, h, r, c, side)
        corner_a, corner_b = pb[r * GRID + c], pb[(r + side - 1) * GRID + c + side - 1]
        assert f == pytest.approx((corner_a[0], corner_a[1], corner_b[2], corner_b[3]))
        i = window_box(w, h, r, c, side)
        assert 0 <= i[0] < i[2] <= w and 0 <= i[1] < i[3] <= h                # a valid, non-empty box inside the image
        assert i[0] <= f[0] + 1e-6 and i[1] <= f[1] + 1e-6 and i[2] >= f[2] - 1e-6 and i[3] >= f[3] - 1e-6   # always covers the float box
        assert i == _exact_window_box(w, h, r, c, side)                                                       # and equals the exact reference
        assert f[0] - i[0] < 1 + 1e-6 and f[1] - i[1] < 1 + 1e-6 and i[2] - f[2] < 1 + 1e-6 and i[3] - f[3] < 1 + 1e-6   # tight: < 1 px of rounding
        vb = visible_box(w, h)
        assert f[0] >= vb[0] - 1e-9 and f[1] >= vb[1] - 1e-9 and f[2] <= vb[2] + 1e-9 and f[3] <= vb[3] + 1e-9    # inside the visible region


@pytest.mark.parametrize("w,h", [(640, 480), (480, 640), (672, 672), (360, 480), (968, 1296)])
def test_a_window_box_has_the_size_of_its_patches_in_original_pixels(w, h):
    g = crop_geometry(w, h)
    for side in (1, 8, 12, 24):
        x0, y0, x1, y1 = window_box(w, h, 0, 0, side)
        assert abs((x1 - x0) - side * PATCH / g.scale_x) <= 2 and abs((y1 - y0) - side * PATCH / g.scale_y) <= 2


@pytest.mark.parametrize("w,h", [(640, 480), (480, 640), (333, 500), (336, 336), (360, 480), (1000, 750)])
@pytest.mark.parametrize("rcs", [(0, 0, 12), (12, 12, 12), (6, 3, 12), (4, 16, 8), (16, 0, 8), (0, 12, 12), (10, 10, 1)])
def test_painting_a_window_box_changes_exactly_the_window_patches_of_the_real_processor_output(processor, w, h, rcs):
    r, c, side = rcs
    rng = np.random.default_rng(w * 3 + h + r)
    base = rng.integers(60, 200, (h, w, 3), dtype=np.uint8)
    x0, y0, x1, y1 = window_box(w, h, r, c, side)
    marked = base.copy()
    marked[y0:y1, x0:x1] = (255, 0, 0)
    pv0 = processor(images=Image.fromarray(base), return_tensors="np")["pixel_values"][0]
    pv1 = processor(images=Image.fromarray(marked), return_tensors="np")["pixel_values"][0]
    delta = np.abs(pv1 - pv0).mean(axis=0).reshape(GRID, PATCH, GRID, PATCH).mean(axis=(1, 3)).reshape(-1)
    inside = np.zeros(N_PATCHES, bool)
    inside[window_patch_indices(r, c, side)] = True
    assert delta[inside].min() > 0.5 * delta.max()                            # every window patch is (almost) fully marked
    assert delta[~inside].max() < 0.25 * delta.max()                          # nothing outside beyond edge blur


# ---------------------------------------------------------------------------- bounding_region (reference rule)
def test_bounding_region_basics_and_clipping():
    assert bounding_region(672, 672, [0]) == (0, 0, 28, 28)
    assert bounding_region(672, 672, [0, 575]) == (0, 0, 672, 672)
    assert bounding_region(672, 672, [300], margin=10.0) == (56, 56, 644, 644)            # patch 300 = 336..364; margin 10 x 28 px
    assert bounding_region(672, 672, [300], margin=100.0) == (0, 0, 672, 672)             # clipped to the image
    assert bounding_region(640, 480, [0]) == (80, 0, 100, 20)                             # scale 0.7: 14 px -> 20 original px


def test_bounding_region_equals_the_union_of_patch_boxes_for_any_order_and_duplicates():
    ids = [30, 31, 55, 56, 150, 151]
    b = patch_boxes(640, 480)[ids]
    f = (b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max())
    box = bounding_region(640, 480, ids)
    assert box[0] <= f[0] + 1e-6 and box[2] >= f[2] - 1e-6 and f[0] - box[0] < 1.0
    assert bounding_region(640, 480, ids[::-1]) == box == bounding_region(640, 480, ids + ids) == bounding_region(640, 480, np.array(ids))


def _exact_bounding_region(w, h, ids, margin):
    """Exact rational reference: union of patch boxes + margin, intersected with the visible region, covered by integers."""
    g = crop_geometry(w, h)
    sx, sy = Fraction(g.resized_w, w), Fraction(g.resized_h, h)
    rows, cols = zip(*(divmod(int(i), GRID) for i in ids))
    x0, x1 = (g.left + min(cols) * PATCH) / sx, (g.left + (max(cols) + 1) * PATCH) / sx
    y0, y1 = (g.top + min(rows) * PATCH) / sy, (g.top + (max(rows) + 1) * PATCH) / sy
    m = Fraction(margin)
    mx, my = m * (x1 - x0), m * (y1 - y0)
    vx0, vy0, vx1, vy1 = Fraction(g.left) / sx, Fraction(g.top) / sy, Fraction(g.left + SIZE) / sx, Fraction(g.top + SIZE) / sy
    x0, y0, x1, y1 = max(x0 - mx, vx0), max(y0 - my, vy0), min(x1 + mx, vx1), min(y1 + my, vy1)
    return (max(0, math.floor(x0)), max(0, math.floor(y0)), min(w, math.ceil(x1)), min(h, math.ceil(y1)))


def test_bounding_region_margin_stays_inside_the_visible_region_wide_and_tall_images():
    # wide 640x480: visible region (80, 0, 560, 480); patch 0 is (80, 0, 100, 20), margin 5 -> +100 px
    assert visible_box_int(640, 480) == (80, 0, 560, 480)
    assert bounding_region(640, 480, [0], margin=5.0) == (80, 0, 200, 120)            # was (0, 0, 200, 120): left of x = 80 never seen
    assert bounding_region(640, 480, [575], margin=5.0) == (440, 360, 560, 480)      # bottom-right patch, clipped on the right/bottom
    assert bounding_region(640, 480, [300], margin=100.0) == (80, 0, 560, 480)        # a huge margin = the whole visible region
    # tall 480x640: visible region (0, 80, 480, 560)
    assert visible_box_int(480, 640) == (0, 80, 480, 560)
    assert bounding_region(480, 640, [0], margin=5.0) == (0, 80, 120, 200)
    assert bounding_region(480, 640, [575], margin=5.0) == (360, 440, 480, 560)
    assert bounding_region(480, 640, [300], margin=100.0) == (0, 80, 480, 560)
    # square: the visible region is the whole image
    assert bounding_region(672, 672, [0], margin=3.0) == (0, 0, 28 * 4, 28 * 4) and bounding_region(672, 672, [300], margin=100.0) == (0, 0, 672, 672)
    # extreme aspect ratios: 1001x77 sees a 77-px wide window of the long side
    vb = visible_box_int(1001, 77)
    assert bounding_region(1001, 77, [0, 575], margin=50.0) == vb and vb[1] == 0 and vb[3] == 77 and vb[2] - vb[0] <= 79


@pytest.mark.parametrize("w,h", SHAPES)
def test_bounding_region_is_always_inside_the_visible_region_for_any_margin(w, h):
    rng = np.random.default_rng(w * 13 + h)
    vi, vf = visible_box_int(w, h), visible_box(w, h)
    for _ in range(40):
        ids = rng.integers(0, N_PATCHES, int(rng.integers(1, 30)))
        margin = float(rng.choice([0.0, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 100.0]))
        box = bounding_region(w, h, ids, margin=margin)
        assert vi[0] <= box[0] < box[2] <= vi[2] and vi[1] <= box[1] < box[3] <= vi[3]                  # inside the covering visible box
        assert vf[0] - box[0] < 1 and vf[1] - box[1] < 1 and box[2] - vf[2] < 1 and box[3] - vf[3] < 1   # < 1 px beyond the float box
        assert box == _exact_bounding_region(w, h, ids, margin), (w, h, margin)                         # exact reference


@pytest.mark.parametrize("w,h", SHAPES)
def test_bounding_region_without_margin_is_the_plain_covering_box_unchanged_by_the_clip(w, h):
    rng = np.random.default_rng(w * 17 + h)
    pb = patch_boxes(w, h)
    for _ in range(30):
        ids = rng.integers(0, N_PATCHES, int(rng.integers(1, 40)))
        b = pb[ids]
        plain = (max(0, math.floor(b[:, 0].min() + 1e-7)), max(0, math.floor(b[:, 1].min() + 1e-7)),
                 min(w, math.ceil(b[:, 2].max() - 1e-7)), min(h, math.ceil(b[:, 3].max() - 1e-7)))
        assert bounding_region(w, h, ids) == plain == _exact_bounding_region(w, h, ids, 0)


def test_a_window_is_a_bounding_region_of_its_patches():
    for r, c, s in [(0, 0, 12), (7, 9, 8), (12, 12, 12)]:
        assert bounding_region(640, 480, window_patch_indices(r, c, s)) == window_box(640, 480, r, c, s)


def test_bounding_region_validation():
    with pytest.raises(ValueError, match="no patches"):
        bounding_region(672, 672, [])
    for ids in ([-1], [0, -5], [576], [10 ** 6]):
        with pytest.raises(ValueError, match="patch ids must be in"):
            bounding_region(672, 672, ids)                                    # no silent negative-index wraparound
    for ids in ([1.5], [True], ["3"], [None]):
        with pytest.raises(TypeError, match="integer"):
            bounding_region(672, 672, ids)
    for bad in (-0.1, float("nan"), float("inf"), True, "1", None):
        with pytest.raises(ValueError, match="margin"):
            bounding_region(672, 672, [5], margin=bad)


# ---------------------------------------------------------------------------- masks (synthetic)
def test_mask_coverage_of_one_patch_on_a_square_image():
    m = np.zeros((672, 672), np.uint8)
    r, c = 3, 5
    m[r * 28:(r + 1) * 28, c * 28:(c + 1) * 28] = 1                           # exactly patch (3, 5)
    cov = mask_to_patch_coverage(m)
    assert cov.shape == (576,) and cov.dtype == np.float64
    assert cov[rc_to_index(r, c)] == pytest.approx(1.0) and cov.sum() == pytest.approx(1.0)


def test_mask_coverage_follows_the_window_box_on_a_wide_image():
    w, h = 640, 480
    m = np.zeros((h, w), np.uint8)
    x0, y0, x1, y1 = window_box(w, h, 4, 6, 5)
    m[y0:y1, x0:x1] = 255
    cov = mask_to_patch_coverage(m).reshape(GRID, GRID)
    inside = np.zeros((GRID, GRID), bool); inside[4:9, 6:11] = True
    assert cov[inside].min() > 0.9 and cov[~inside].max() < 0.1


def test_mask_in_lower_resolution_with_image_size_matches_the_full_resolution_mask():
    w, h = 968, 1296
    m = np.zeros((h, w), np.uint8)
    x0, y0, x1, y1 = window_box(w, h, 5, 8, 10)
    m[y0:y1, x0:x1] = 1
    small = np.asarray(Image.fromarray(m * 255).resize((w // 8, h // 8), Image.BOX)) > 127
    full = mask_to_patch_coverage(m)
    assert np.abs(mask_to_patch_coverage(small.astype(np.uint8), image_size=(w, h)) - full).mean() < 0.02


def _scaled_mask_size(w, h, s, mode):
    f = {"round": lambda v: int(round(v)), "floor": lambda v: int(math.floor(v)), "ceil": lambda v: int(math.ceil(v))}[mode]
    return max(1, f(w * s)), max(1, f(h * s))


@pytest.mark.parametrize("w,h", [(968, 1296), (640, 480), (1000, 750), (333, 500), (333, 1665), (1665, 333), (1001, 77), (336, 336), (4032, 3024)])
@pytest.mark.parametrize("s", [1.0, 0.5, 0.25, 0.125, 0.1, 0.037, 2.0])
@pytest.mark.parametrize("mode", ["round", "floor", "ceil"])
def test_a_rescaled_copy_of_the_image_is_accepted_for_any_rounding_mode(w, h, s, mode):
    mw, mh = _scaled_mask_size(w, h, s, mode)
    pg._check_mask_matches_image(mw, mh, w, h)                                  # does not raise


def test_lower_and_higher_resolution_masks_still_work_end_to_end():
    w, h = 968, 1296
    m = np.zeros((h, w), np.uint8)
    x0, y0, x1, y1 = window_box(w, h, 5, 8, 10)
    m[y0:y1, x0:x1] = 255
    full = mask_to_patch_coverage(m, image_size=(w, h))
    for factor in (2, 4, 8, 3):
        small = np.asarray(Image.fromarray(m).resize((round(w / factor), round(h / factor)), Image.BOX)) > 127
        assert np.abs(mask_to_patch_coverage(small.astype(np.uint8), image_size=(w, h)) - full).mean() < 0.03, factor
    up = np.asarray(Image.fromarray(m).resize((w * 2, h * 2), Image.NEAREST))
    assert np.abs(mask_to_patch_coverage(up, image_size=(w, h)) - full).mean() < 0.01


@pytest.mark.parametrize("mask_wh,image_wh,why", [
    ((162, 121), (968, 1296), "transposed"), ((1296, 968), (968, 1296), "transposed at full size"),
    ((100, 100), (640, 480), "square mask for a 4:3 image"), ((120, 160), (640, 480), "portrait mask for a landscape image"),
    ((121, 164), (968, 1296), "2 px too tall"), ((121, 160), (968, 1296), "2 px too short"),
    ((125, 125), (1000, 750), "wrong aspect"), ((968, 648), (968, 1296), "cropped to half the height"),
    ((64, 48), (640, 480 * 2), "half the height"), ((968, 1298), (968, 1296), "2 px off at full size")])
def test_masks_that_are_not_rescaled_copies_of_the_image_are_refused_with_a_clear_message(mask_wh, image_wh, why):
    with pytest.raises(ValueError, match="does not match image") as exc:
        pg._check_mask_matches_image(*mask_wh, *image_wh)
    msg = str(exc.value)
    assert f"{mask_wh[0]}x{mask_wh[1]}" in msg and f"{image_wh[0]}x{image_wh[1]}" in msg and "EXIF" in msg and "allowed deviation 1 px" in msg
    m = np.zeros((mask_wh[1], mask_wh[0]), np.uint8)
    with pytest.raises(ValueError, match="does not match image"):
        mask_to_patch_coverage(m, image_size=image_wh)                           # and through the public function


def test_the_tolerance_boundary_is_exactly_one_mask_pixel():
    assert MASK_SIZE_TOLERANCE_PX == 1.0
    w, h = 968, 1296                                                            # image taller than wide: the width is predicted from the height
    pg._check_mask_matches_image(121, 162, w, h)                                # exact (1/8)
    pg._check_mask_matches_image(121, 163, w, h)                                # 121.75 predicted: 0.75 off
    pg._check_mask_matches_image(121, 161, w, h)                                # 120.25 predicted: 0.75 off
    with pytest.raises(ValueError):
        pg._check_mask_matches_image(121, 164, w, h)                            # 122.5 predicted: 1.5 off
    with pytest.raises(ValueError):
        pg._check_mask_matches_image(121, 160, w, h)                            # 119.5 predicted: 1.5 off
    pg._check_mask_matches_image(100, 1, 5000, 2)                               # tiny: short side 0.04 predicted, 1 found: 0.96 off
    with pytest.raises(ValueError):
        pg._check_mask_matches_image(100, 2, 5000, 2)                           # 1.96 off
    with pytest.raises(ValueError):
        pg._check_mask_matches_image(10, 12, 10, 10)                            # square image: 2 px off


def test_without_image_size_no_aspect_check_is_made():
    m = np.zeros((90, 40), np.uint8); m[:, :20] = 1
    cov = mask_to_patch_coverage(m)                                             # geometry from the mask itself, as before
    assert cov.shape == (576,) and 0.0 < cov.sum()


def test_empty_masks_are_refused():
    for shape in ((0, 5), (5, 0)):
        with pytest.raises(ValueError, match="empty"):
            mask_to_patch_coverage(np.zeros(shape, np.uint8))


def test_mask_input_validation_and_channel_handling():
    with pytest.raises(ValueError, match="2-D"):
        mask_to_patch_coverage(np.zeros(10))
    m = np.zeros((100, 100), np.uint8); m[:50] = 1
    rgb = np.stack([m, np.zeros_like(m), np.zeros_like(m)], axis=-1)
    assert np.array_equal(mask_to_patch_coverage(rgb), mask_to_patch_coverage(m))        # first channel
    assert mask_to_patch_coverage(np.zeros((50, 80), np.uint8)).max() == 0.0
    assert mask_to_patch_coverage(np.ones((50, 80), np.uint8)).min() == pytest.approx(1.0)
    with pytest.raises(ValueError, match="invalid image size"):
        mask_to_patch_coverage(m, image_size=(0, 10))


# ---------------------------------------------------------------------------- real data: TUNING split only
DATA = ROOT / "data"
HELDOUT_START = yaml.safe_load((ROOT / "configs" / "paper_10k_mlp3_paper.yaml").read_text(encoding="utf8"))["data"]["vizwiz_heldout_start"]
_have_vizwiz = (DATA / "vizwiz" / "val.json").exists() and (DATA / "vizwiz_grounding" / "annotations" / "val_grounding.json").exists()


def tuning_only(indices):
    """Refuse any VQA index at or beyond the held-out start (never read held-out data)."""
    bad = [i for i in indices if i >= HELDOUT_START]
    assert not bad, f"held-out indices must never be used: {bad}"
    return list(indices)


def test_the_held_out_guard_refuses_held_out_indices():
    assert HELDOUT_START == 3800
    assert tuning_only([0, 3799]) == [0, 3799]
    with pytest.raises(AssertionError, match="held-out"):
        tuning_only([5, 3800])


def _grounded_tuning_images(n):
    val = json.loads((DATA / "vizwiz" / "val.json").read_text(encoding="utf8"))
    ground = json.loads((DATA / "vizwiz_grounding" / "annotations" / "val_grounding.json").read_text(encoding="utf8"))
    idx = [i for i, r in enumerate(val) if r["image"] in ground and i < HELDOUT_START]
    idx = tuning_only(idx[:: max(1, len(idx) // n)][:n])
    return [(i, val[i]["image"]) for i in idx]


@pytest.mark.skipif(not _have_vizwiz, reason="needs the VizWiz validation data and the grounding masks")
def test_real_vizwiz_tuning_images_match_the_real_processor(processor):
    val = json.loads((DATA / "vizwiz" / "val.json").read_text(encoding="utf8"))
    for i in tuning_only([0, 1, 2, 800, 1600, 3200, 3799]):
        with Image.open(DATA / "vizwiz" / "val" / val[i]["image"]) as im:
            img = im.convert("RGB")
        w, h = img.size
        g = crop_geometry(w, h)
        arr = np.asarray(img)
        resized = processor.resize(arr, size={"shortest_edge": SIZE}, resample=processor.resample,
                                   input_data_format="channels_last", data_format="channels_last")
        assert resized.shape[:2] == (g.resized_h, g.resized_w)
        pv = processor(images=img, return_tensors="np")["pixel_values"][0]
        mean, std = np.array(processor.image_mean, np.float32), np.array(processor.image_std, np.float32)
        expected = ((resized[g.top:g.top + SIZE, g.left:g.left + SIZE].astype(np.float32) / 255 - mean) / std).transpose(2, 0, 1)
        assert np.abs(pv - expected).max() < 1e-5
        x0, y0, x1, y1 = window_box(w, h, 6, 6, 12)                                        # a centred 2x window on a real photo
        assert (x1 - x0) > 0 and (y1 - y0) > 0 and abs((x1 - x0) - 12 * PATCH / g.scale_x) <= 2


@pytest.mark.skipif(not _have_vizwiz, reason="needs the VizWiz validation data and the grounding masks")
def test_real_grounding_masks_give_consistent_patch_coverage():
    checked = 0
    for i, name in _grounded_tuning_images(40):
        with Image.open(DATA / "vizwiz" / "val" / name) as im:
            w, h = im.size
        mask = np.asarray(Image.open(DATA / "vizwiz_grounding" / "binary_masks_png" / "val" / name.replace(".jpg", ".png"))) > 0
        if (mask.shape[1], mask.shape[0]) != (w, h):
            continue                                       # EXIF-rotated image file: covered by the next test
        checked += 1
        cov = mask_to_patch_coverage(mask, image_size=(w, h))
        assert cov.shape == (576,) and cov.min() >= 0.0 and cov.max() <= 1.0
        if not mask.any():
            continue
        # independent estimate: the mask pixels inside the visible region, rescaled to the 336 x 336 crop
        mh, mw = mask.shape
        vx0, vy0, vx1, vy1 = visible_box(w, h)
        sub = mask[int(round(vy0 * mh / h)):int(round(vy1 * mh / h)), int(round(vx0 * mw / w)):int(round(vx1 * mw / w))]
        expected_area = sub.mean() * SIZE * SIZE                                       # fraction of the visible area x 336^2
        got_area = cov.sum() * PATCH * PATCH
        assert got_area == pytest.approx(expected_area, rel=0.08, abs=2 * PATCH * PATCH), (name, got_area, expected_area)
        own = mask_to_patch_coverage(mask)                                              # geometry from the mask's own shape
        assert np.abs(own - cov).mean() < 0.02
        # the box around the patches the mask mostly covers lies inside the model-visible region
        covered = np.flatnonzero(cov >= 0.5)
        if covered.size:
            bx0, by0, bx1, by1 = bounding_region(w, h, covered)
            vb = visible_box(w, h)
            assert bx0 >= vb[0] - 1 and by0 >= vb[1] - 1 and bx1 <= vb[2] + 1 and by1 <= vb[3] + 1
    assert checked >= 25


@pytest.mark.skipif(not _have_vizwiz, reason="needs the VizWiz validation data and the grounding masks")
def test_masks_of_exif_rotated_image_files_are_refused_not_silently_mismapped():
    """Some VizWiz image files carry an EXIF rotation tag; their masks (and the annotation width / height) follow
    the ROTATED image while the file's pixels (what PIL and the LLaVA processor read) are not rotated."""
    from PIL import ImageOps
    val = json.loads((DATA / "vizwiz" / "val.json").read_text(encoding="utf8"))
    ground = json.loads((DATA / "vizwiz_grounding" / "annotations" / "val_grounding.json").read_text(encoding="utf8"))
    idx = tuning_only([i for i, r in enumerate(val) if r["image"] in ground and i < HELDOUT_START])       # headers only
    matching, rotated, samples = 0, 0, []
    for i in idx:
        name = val[i]["image"]
        with Image.open(DATA / "vizwiz" / "val" / name) as im:
            w, h = im.size
            orient = im.getexif().get(274, 1)
        with Image.open(DATA / "vizwiz_grounding" / "binary_masks_png" / "val" / name.replace(".jpg", ".png")) as m:
            mw, mh = m.size
        if (mw, mh) == (w, h):
            pg._check_mask_matches_image(mw, mh, w, h)                                  # every consistent pair passes
            matching += 1
            continue
        assert orient in (5, 6, 7, 8), (name, orient)                                   # only EXIF-rotated files differ
        with pytest.raises(ValueError, match="does not match image"):
            pg._check_mask_matches_image(mw, mh, w, h)                                  # ... and the check refuses them
        rotated += 1
        if len(samples) < 3:
            samples.append((name, mw, mh))
    assert matching + rotated == len(idx) and matching > 0.8 * len(idx) and rotated > 20
    for name, mw, mh in samples:                                                        # the mask follows the oriented image
        with Image.open(DATA / "vizwiz" / "val" / name) as im:
            assert ImageOps.exif_transpose(im).size == (mw, mh)
            raw_w, raw_h = im.size
        with pytest.raises(ValueError, match="does not match image"):
            mask_to_patch_coverage(np.zeros((mh, mw), np.uint8), image_size=(raw_w, raw_h))
        assert mask_to_patch_coverage(np.zeros((mh, mw), np.uint8), image_size=(mw, mh)).shape == (576,)


# ---------------------------------------------------------------------------- CPU only
def test_module_is_cpu_only_and_imports_no_torch_or_transformers():
    code = ("import sys; sys.path.insert(0, %r); import src.patch_geometry as pg, numpy as np; "
            "pg.crop_geometry(640, 480); pg.patch_boxes(640, 480); pg.window_box(640, 480, 0, 0, 12); "
            "pg.bounding_region(640, 480, [1, 2]); pg.mask_to_patch_coverage(np.ones((50, 80), np.uint8)); "
            "assert 'torch' not in sys.modules and 'transformers' not in sys.modules, sorted(m for m in sys.modules if m in ('torch', 'transformers')); "
            "print('ok')") % str(ROOT)
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr
