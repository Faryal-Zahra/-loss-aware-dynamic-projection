"""
patch_geometry.py — LADP
========================
Map LLaVA-1.5's 24 x 24 = 576 visual patches (and square windows of them) back to the original image.
Pure geometry: numpy and the standard library only (PIL is imported lazily by the mask helper), CPU only.

What LLaVA-1.5 sees (``llava-hf/llava-1.5-7b-hf``, CLIPImageProcessor, checked in transformers 4.46.3)
-------------------------------------------------------------------------------------------------------
1. resize so the SHORT side is 336, long side = ``int(336 * long / short)`` (truncated;
   ``get_resize_output_image_size(default_to_square=False)``), bicubic;
2. CENTRE-CROP 336 x 336 with ``top = (H' - 336) // 2``, ``left = (W' - 336) // 2``  (the report says
   "resizing and padding"; this checkpoint's processor crops, so the border of the long side is never seen);
3. patch ``p = 24 * row + col`` covers crop pixels ``[14*col, 14*col + 14) x [14*row, 14*row + 14)``.

Patch order is row-major: the order of the 576 visual tokens and of every array returned here.

Coordinates are ORIGINAL-image pixels, ``x`` to the right and ``y`` down, boxes ``(x0, y0, x1, y1)`` with
``x1`` / ``y1`` exclusive.  The resize factors are per axis (``resized_w / width``, ``resized_h / height``)
because the truncated resize makes them differ by less than one resized pixel.

Integer boxes ``COVER`` the float box: ``floor`` of the start and ``ceil`` of the end, with a 1e-7 tolerance
so that float noise (e.g. a 242 x 500 image gives the edge ``250.00000000000003``, whose exact value is 250) does
not add a spurious pixel, clipped to the image.  A true edge is a rational number with a denominator below the
resized image side, so it is either an exact integer or at least 1 / side away from one (>= 1e-6 for any
aspect ratio below about 2500).
Everything a window can reach lies inside the model-visible region (``visible_box``); ``bounding_region`` is
clipped to it as well (integer boxes cover whole pixels, so at a non-integer region edge a box may include the
partly visible edge pixel: it stays inside ``visible_box_int``, less than one pixel beyond ``visible_box``).

Contents
--------
``crop_geometry`` / ``visible_box`` / ``visible_box_int``   the resize + centre-crop of one image size
``patch_boxes`` / ``index_to_rc`` / ``rc_to_index``   the 576 patch boxes, row-major
``window_patch_indices`` / ``window_box_float`` / ``window_box``   a ``side x side`` window of patches
``bounding_region``                            box around arbitrary patches (the report's literal HRR rule;
                                               kept as a reference / control strategy)
``mask_to_patch_coverage``                     binary mask -> per-patch coverage (grounding checks); a mask
                                               given with its image size must be a rescaled copy of that image

Used by HRR (report §5.3.4.3) and by the answer-grounding validation.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

SIZE = 336
PATCH = 14
GRID = SIZE // PATCH            # 24
N_PATCHES = GRID * GRID         # 576
_EPS = 1e-7                     # pixel tolerance for floor / ceil of float box edges
MASK_SIZE_TOLERANCE_PX = 1.0    # a mask's short side may differ by this many mask pixels from the rescaled image


# ---------------------------------------------------------------------------- validation helpers
def _int(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer; got {type(value).__name__} {value!r}")
    return int(value)


def _check_grid(size: int, patch: int) -> int:
    size, patch = _int(size, "size"), _int(patch, "patch")
    if size <= 0 or patch <= 0 or size % patch != 0:
        raise ValueError(f"size ({size}) must be a positive multiple of patch ({patch})")
    return size // patch


def _check_image(width, height) -> Tuple[int, int]:
    width, height = _int(width, "width"), _int(height, "height")
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid image size {width}x{height}")
    return width, height


def _floor(x: float) -> int:
    return int(math.floor(x + _EPS))


def _ceil(x: float) -> int:
    return int(math.ceil(x - _EPS))


# ---------------------------------------------------------------------------- the resize + centre-crop
@dataclass(frozen=True)
class CropGeometry:
    width: int          # original image
    height: int
    resized_w: int      # after the short-side resize
    resized_h: int
    left: int           # centre-crop offset in the resized image
    top: int
    size: int = SIZE    # crop side

    @property
    def scale_x(self) -> float:
        """Resized pixels per original pixel along x."""
        return self.resized_w / self.width

    @property
    def scale_y(self) -> float:
        return self.resized_h / self.height

    @property
    def scale(self) -> float:
        return self.scale_x


def crop_geometry(width: int, height: int, size: int = SIZE) -> CropGeometry:
    """Resize (short side -> ``size``, long side truncated) and centre-crop offsets, as the HF processor does."""
    width, height = _check_image(width, height)
    size = _int(size, "size")
    if size <= 0:
        raise ValueError(f"size must be positive; got {size}")
    if width <= height:
        rw, rh = size, int(size * height / width)
    else:
        rw, rh = int(size * width / height), size
    return CropGeometry(width, height, rw, rh, (rw - size) // 2, (rh - size) // 2, size)


def visible_box(width: int, height: int, size: int = SIZE) -> Tuple[float, float, float, float]:
    """Float box ``(x0, y0, x1, y1)`` of the part of the original image the model actually sees."""
    g = crop_geometry(width, height, size)
    return (g.left / g.scale_x, g.top / g.scale_y, (g.left + size) / g.scale_x, (g.top + size) / g.scale_y)


def visible_box_int(width: int, height: int, size: int = SIZE) -> Tuple[int, int, int, int]:
    """Smallest integer box covering ``visible_box`` (clipped to the image): the largest box ``bounding_region`` can return."""
    x0, y0, x1, y1 = visible_box(width, height, size)
    return (max(0, _floor(x0)), max(0, _floor(y0)), min(width, _ceil(x1)), min(height, _ceil(y1)))


# ---------------------------------------------------------------------------- patches
def index_to_rc(index: int, grid: int = GRID) -> Tuple[int, int]:
    """Row-major patch index -> (row, col)."""
    index, grid = _int(index, "index"), _int(grid, "grid")
    if not 0 <= index < grid * grid:
        raise ValueError(f"patch index {index} outside [0, {grid * grid})")
    return divmod(index, grid)


def rc_to_index(row: int, col: int, grid: int = GRID) -> int:
    """(row, col) -> row-major patch index."""
    row, col, grid = _int(row, "row"), _int(col, "col"), _int(grid, "grid")
    if not (0 <= row < grid and 0 <= col < grid):
        raise ValueError(f"patch ({row}, {col}) outside the {grid}x{grid} grid")
    return row * grid + col


def patch_boxes(width: int, height: int, size: int = SIZE, patch: int = PATCH) -> np.ndarray:
    """``(N, 4)`` float boxes ``x0, y0, x1, y1`` of every patch in ORIGINAL image coordinates, row-major."""
    n = _check_grid(size, patch)
    g = crop_geometry(width, height, size)
    rows, cols = np.divmod(np.arange(n * n), n)
    x0 = (g.left + cols * patch) / g.scale_x
    y0 = (g.top + rows * patch) / g.scale_y
    return np.stack([x0, y0, x0 + patch / g.scale_x, y0 + patch / g.scale_y], axis=1)


# ---------------------------------------------------------------------------- square windows of patches
def _check_window(row, col, side, grid: int) -> Tuple[int, int, int]:
    row, col, side = _int(row, "row"), _int(col, "col"), _int(side, "side")
    if not 1 <= side <= grid:
        raise ValueError(f"window side must be in [1, {grid}]; got {side}")
    if not (0 <= row <= grid - side and 0 <= col <= grid - side):
        raise ValueError(f"a {side}x{side} window at (row={row}, col={col}) leaves the {grid}x{grid} grid "
                         f"(row and col must be in [0, {grid - side}])")
    return row, col, side


def window_patch_indices(row: int, col: int, side: int, grid: int = GRID) -> np.ndarray:
    """Row-major indices of the patches of the ``side x side`` window whose top-left patch is ``(row, col)``."""
    grid = _int(grid, "grid")
    row, col, side = _check_window(row, col, side, grid)
    rr, cc = np.meshgrid(np.arange(row, row + side), np.arange(col, col + side), indexing="ij")
    return (rr * grid + cc).reshape(-1).astype(np.int64)


def window_box_float(width: int, height: int, row: int, col: int, side: int,
                     size: int = SIZE, patch: int = PATCH) -> Tuple[float, float, float, float]:
    """Exact float box of a patch window in original image coordinates."""
    n = _check_grid(size, patch)
    row, col, side = _check_window(row, col, side, n)
    g = crop_geometry(width, height, size)
    return ((g.left + col * patch) / g.scale_x, (g.top + row * patch) / g.scale_y,
            (g.left + (col + side) * patch) / g.scale_x, (g.top + (row + side) * patch) / g.scale_y)


def window_box(width: int, height: int, row: int, col: int, side: int,
               size: int = SIZE, patch: int = PATCH) -> Tuple[int, int, int, int]:
    """Integer crop box ``(x0, y0, x1, y1)`` covering a patch window, clipped to the image.

    Its width and height are ``side * 14 / scale`` plus at most one pixel of rounding on each side, so it is
    square only up to that rounding.
    """
    width, height = _check_image(width, height)
    x0, y0, x1, y1 = window_box_float(width, height, row, col, side, size, patch)
    return (max(0, _floor(x0)), max(0, _floor(y0)), min(width, _ceil(x1)), min(height, _ceil(y1)))


# ---------------------------------------------------------------------------- arbitrary patches (reference rule)
def bounding_region(width: int, height: int, patch_ids: Sequence[int], margin: float = 0.0,
                    size: int = SIZE, patch: int = PATCH) -> Tuple[int, int, int, int]:
    """Integer box covering ``patch_ids`` plus ``margin`` x its size on every side, clipped to the visible region.

    The padded box never leaves the part of the image the model sees (``visible_box``), however large the margin;
    with ``margin = 0`` the result is the plain covering box of the patches.

    This is the report's literal "bounding region of K" (§5.3.4.3).  On LLaVA-1.5 it is degenerate for the
    top-k patches of the priority score (about the whole visible image for k = 144), so HRR uses patch windows
    instead; this function stays as the reference / control rule.
    """
    n = _check_grid(size, patch)
    if len(patch_ids) == 0:
        raise ValueError("no patches given")
    ids = [_int(i, "patch id") for i in patch_ids]
    if min(ids) < 0 or max(ids) >= n * n:
        raise ValueError(f"patch ids must be in [0, {n * n}); got range [{min(ids)}, {max(ids)}]")
    if isinstance(margin, (bool, np.bool_)) or not isinstance(margin, numbers.Real) or not math.isfinite(margin) or margin < 0:
        raise ValueError(f"margin must be a finite number >= 0; got {margin!r}")
    width, height = _check_image(width, height)
    b = patch_boxes(width, height, size, patch)[np.asarray(ids)]
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    mx, my = margin * (x1 - x0), margin * (y1 - y0)
    vx0, vy0, vx1, vy1 = visible_box(width, height, size)             # the model never saw anything outside this box
    x0, y0, x1, y1 = max(x0 - mx, vx0), max(y0 - my, vy0), min(x1 + mx, vx1), min(y1 + my, vy1)
    return (max(0, _floor(x0)), max(0, _floor(y0)), min(width, _ceil(x1)), min(height, _ceil(y1)))


# ---------------------------------------------------------------------------- masks
def _check_mask_matches_image(mask_w: int, mask_h: int, image_w: int, image_h: int) -> None:
    """Raise ``ValueError`` unless a ``mask_w x mask_h`` mask can be a rescaled copy of the ``image_w x image_h`` image.

    Rule: the SHORTER side of the mask must equal the value predicted from the longer side
    (``short = long_mask * short_image / long_image``) within ``MASK_SIZE_TOLERANCE_PX`` mask pixels.  Rounding
    a rescaled size (nearest, floor or ceil) always satisfies it, whatever the aspect ratio; predicting the long
    side from the short one would multiply the rounding error by the aspect ratio.  A transposed mask, a mask
    of another image or a cropped one fails by a wide margin.
    """
    if image_w >= image_h:                                    # long axis of the image is x
        axis, predicted, found = "height", image_h * mask_w / image_w, mask_h
    else:
        axis, predicted, found = "width", image_w * mask_h / image_h, mask_w
    if abs(found - predicted) > MASK_SIZE_TOLERANCE_PX + 1e-9:
        raise ValueError(
            f"mask {mask_w}x{mask_h} (width x height) does not match image {image_w}x{image_h}: if the mask were a "
            f"rescaled copy of the image its {axis} would be {predicted:.2f} px, found {found} (allowed deviation "
            f"{MASK_SIZE_TOLERANCE_PX:g} px). The mask may belong to another image, be transposed, or follow an "
            "EXIF-rotated version of the image file.")


def mask_to_patch_coverage(mask: np.ndarray, size: int = SIZE, patch: int = PATCH,
                           image_size: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """Fraction of each patch covered by a binary mask given in original-image coordinates.

    The mask goes through the same resize + centre-crop as the image (area averaging for the resize), then
    each ``patch x patch`` block is averaged.  ``image_size = (width, height)`` of the image the mask belongs
    to fixes the geometry to the real image: the mask may have a lower (or higher) resolution but must be a
    rescaled copy of that image, otherwise ``ValueError`` (see ``_check_mask_matches_image``; VizWiz masks of
    EXIF-rotated image files are transposed with respect to the file and are refused).  Without ``image_size``
    the geometry comes from the mask's own shape.  Returns ``(N,)`` in [0, 1], row-major.
    """
    from PIL import Image

    n = _check_grid(size, patch)
    m = np.asarray(mask)
    if m.ndim == 3:
        m = m[..., 0]
    if m.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {m.shape}")
    h, w = m.shape
    if h == 0 or w == 0:
        raise ValueError(f"mask is empty (shape {m.shape})")
    if image_size is None:
        iw, ih = w, h
    else:
        iw, ih = _check_image(*image_size)
        _check_mask_matches_image(w, h, iw, ih)
    g = crop_geometry(iw, ih, size)
    f = Image.fromarray((m > 0).astype(np.float32)).resize((g.resized_w, g.resized_h), Image.BOX)
    a = np.asarray(f, dtype=np.float64)[g.top:g.top + size, g.left:g.left + size]
    return a.reshape(n, patch, n, patch).mean(axis=(1, 3)).reshape(-1).clip(0.0, 1.0)
