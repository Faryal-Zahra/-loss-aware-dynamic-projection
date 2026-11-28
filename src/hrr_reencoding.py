"""
hrr_reencoding.py — LADP
========================
HRR (High-Resolution Re-Encoding, report §5.3.4.3): revisit the image regions that matter at a higher
resolution and append their tokens AFTER the original visual tokens.

    image, S ──► Stage 1: which square windows of the patch grid to revisit (pure CPU, exact arithmetic)
    windows  ──► Stage 2: original-image crop boxes (``patch_geometry``) ─► crops of the ORIGINAL image
             ──► the runner's own image processor (short-side resize to 336, bicubic, centre-crop)
             ──► the runner's own vision tower + projector, one image at a time
             ──► T_aug = [ T (the original 576 tokens, untouched) | crop 1 | crop 2 ]
             ──► LlavaRunner.generate_from_tokens(T_aug)   (the existing LLaVA generation flow)

The original tokens are never modified: ``T_aug`` is a new tensor whose first rows are bit-identical to ``T``.
Zero crops is the identity control and equals the baseline exactly.

Regions (a window is ``side x side`` patches of the grid, always inside it, hence inside the visible region)
-----------------------------------------------------------------------------------------------------------
``densest``   PRIMARY.  The square window with the largest SUM of the priority score S, found with a
              summed-area table.  Ties: the lowest row-major start index (row first, then column).  No other
              signal (no loss, no relevance) takes part in the choice.
``center``    control: the window closest to the centre of the grid (ties: lowest row-major start index).
``random``    control: a seeded random window (``random.Random(seed)``, stable across Python versions).
``bbox``      control / reference: the report's literal rule, a square window around the bounding box of the
              top-k patches by S (ties: lowest patch index).  It is degenerate on LLaVA-1.5 for k = 144 (about
              the whole visible image); see ``patch_geometry.bounding_region``.

Several crops are chosen greedily, in this order; a later window is refused if it overlaps an earlier one by
more than ``overlap_max`` (default 50%) of its area.  ``margin`` m enlarges every chosen window by m patches
on each side, keeping it square and inside the grid (it is shifted inward at the borders, never clipped).

The summed-area table is EXACT: every float is a dyadic rational, so the scores are turned into integers over a
common power-of-two denominator.  Python integers do not overflow (the largest float64 plus the smallest
subnormal give integers of ~2100 bits, which are handled exactly); only the reported ``mass`` is converted
back to a float and becomes +-inf beyond the float range instead of raising.  A floating-point table breaks the
tie rule through rounding noise (a flat float64 score map would not select window (0, 0)).

Budgets (checked before any image is cropped or encoded)
--------------------------------------------------------
* visual tokens ``(1 + n_crops) * grid**2`` <= ``max_visual_tokens`` (1728 = the original 576 plus two crops,
  the most that fits the 16 GB RTX A4000 without allocator pressure);
* prompt text + visual tokens + ``max_new_tokens`` <= the language model's ``max_position_embeddings``;
  ``runner.generation["max_new_tokens"]`` must be present and a positive integer (never assumed).

Safeguards: the scored result must belong to the runner's current prompt (HT's strict identity check), and any
image passed in must be the one that prompt was prepared from: its ``pixel_values`` are recomputed with the
runner's processor and must equal the prepared ones exactly.  A wrong image, a stale prompt or a geometry
mismatch raises before any vision pass or generation.  Zero crops consume no image: ``image=None`` is accepted,
and an image that IS supplied is verified like any other.

Import footprint: numpy and ``patch_geometry`` only.  ``torch`` (and HT's safeguard) are imported inside
``apply`` and nothing here imports PIL; the crop operations use the methods of the image object you pass.
"""

from __future__ import annotations

import math
import numbers
import random
from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .patch_geometry import GRID, PATCH, visible_box, window_box, window_patch_indices

DEFAULT_CROPS = 1
MAX_CROPS = 2
DEFAULT_SIDE = 12              # 12 x 12 patches of the 24 x 24 grid = 2x zoom (primary)
ALT_SIDE = 8                   # 8 x 8 = 3x zoom (alternative)
DEFAULT_MARGIN = 0
OVERLAP_MAX = 0.5
MAX_VISUAL_TOKENS = 1728       # including the original 576
REGIONS = ("densest", "center", "random", "bbox")
_WINDOW_REGIONS = ("densest", "center", "random")       # fixed-size windows (side / margin / overlap apply)
_CONFIG_NAMES = ("highres_reencode", "high_res_reencode", "hrr")


# ---------------------------------------------------------------------------- validation helpers
def _int(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer; got {type(value).__name__} {value!r}")
    return int(value)


def _real(value, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number; got {type(value).__name__} {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite; got {value}")
    return value


def _exact_to_float(num: int, den: int) -> float:
    """``num / den`` as a float; a magnitude beyond the float range becomes +-inf instead of raising."""
    try:
        return float(Fraction(num, den))
    except OverflowError:
        return math.inf if num > 0 else -math.inf


# ---------------------------------------------------------------------------- exact summed-area table
def _scores_as_floats(scores, n_expected: int) -> np.ndarray:
    """1-D float64 copy of the scores (a ``.S`` attribute, a numpy array or a CPU/GPU torch tensor).

    float16 / bfloat16 / float32 / float64 convert to float64 exactly.  A wider float (``np.longdouble`` where it is
    80/128-bit) cannot be held in float64 without rounding, which would corrupt the exact tie-breaking, so it is refused."""
    S = getattr(scores, "S", scores)
    if hasattr(S, "detach"):                                          # torch tensor, without importing torch
        t = S.detach().cpu()
        if str(t.dtype) in ("torch.float16", "torch.bfloat16"):
            t = t.float()
        S = t.numpy()
    if not isinstance(S, np.ndarray):
        raise TypeError("scores must be a floating-point array / tensor or an object with an `S` attribute; "
                        f"got {type(S).__name__}")
    if S.dtype.kind != "f":
        raise TypeError(f"scores must be floating point; got dtype {S.dtype}")
    if S.dtype.itemsize > 8:
        raise TypeError(f"scores of dtype {S.dtype} are wider than float64 and cannot be converted without losing "
                        "precision; cast them to float64 explicitly if that rounding is acceptable")
    if S.ndim != 1 or S.shape[0] != n_expected:
        raise ValueError(f"scores must have shape ({n_expected},); got {tuple(S.shape)}")
    a = S.astype(np.float64)
    if not bool(np.isfinite(a).all()):
        raise ValueError("scores contain NaN or Inf")
    return a


def _exact_integers(values: np.ndarray) -> Tuple[List[int], int]:
    """``values`` as Python integers over one common power-of-two denominator: ``value_i = ints[i] / den`` exactly."""
    ratios = [float(v).as_integer_ratio() for v in values]
    den = max(d for _, d in ratios)                                   # every denominator is a power of two
    return [n * (den // d) for n, d in ratios], den


def _summed_area_table(ints: List[int], grid: int) -> List[List[int]]:
    t = [[0] * (grid + 1) for _ in range(grid + 1)]
    for r in range(grid):
        row = 0
        for c in range(grid):
            row += ints[r * grid + c]
            t[r + 1][c + 1] = t[r][c + 1] + row
    return t


def _window_sum(t: List[List[int]], row: int, col: int, side: int) -> int:
    return t[row + side][col + side] - t[row][col + side] - t[row + side][col] + t[row][col]


# ---------------------------------------------------------------------------- windows and results
@dataclass(frozen=True)
class RegionWindow:
    """One selected crop window, in patch-grid coordinates (row-major, top-left corner)."""
    row: int            # the FINAL window: square, inside the grid, margin included
    col: int
    side: int
    core_row: int       # the window that was scored / chosen (equal to the final one when margin = 0)
    core_col: int
    core_side: int
    mass: float         # sum of the priority scores S over the core window (+-inf beyond the float range)
    grid: int = GRID

    @property
    def zoom(self) -> float:
        """Zoom of the crop relative to the base view: grid / side (12 -> 2x, 8 -> 3x)."""
        return self.grid / self.side

    @property
    def n_patches(self) -> int:
        return self.side * self.side

    def patch_indices(self) -> np.ndarray:
        """Row-major indices of the patches of the final window (``patch_geometry.window_patch_indices``)."""
        return window_patch_indices(self.row, self.col, self.side, self.grid)

    def overlap_fraction(self, other: "RegionWindow") -> float:
        """Intersection area divided by this window's area."""
        return _overlap_area(self.row, self.col, self.side, other.row, other.col, other.side) / (self.side * self.side)


@dataclass(frozen=True)
class CropInfo:
    """One appended block of ``grid**2`` tokens."""
    window: RegionWindow
    box: Optional[Tuple[int, int, int, int]]   # original-image pixels (x0, y0, x1, y1), inside the visible region
    zoom: float                                # grid / window side
    source_gain: float                         # >= 1: how much finer than the base view the crop samples the SOURCE pixels


@dataclass
class HRRResult:
    """Outcome of one HRR run."""
    tokens: Any                  # (n_base + n_extra, dt): the original T unchanged, then the crop tokens in order
    n_base: int                  # original visual tokens (576)
    n_extra: int                 # appended tokens (n_crops * 576)
    crops: List[CropInfo]
    answer: Optional[str]        # decoded answer (None if the runner has no processor)
    token_ids: Any               # (n_new,) generated ids, prompt excluded
    region: str
    n_crops: int
    info: dict = field(default_factory=dict)

    @property
    def n_tokens(self) -> int:
        return self.n_base + self.n_extra


def _overlap_area(r1: int, c1: int, s1: int, r2: int, c2: int, s2: int) -> int:
    ix = max(0, min(r1 + s1, r2 + s2) - max(r1, r2))
    iy = max(0, min(c1 + s1, c2 + s2) - max(c1, c2))
    return ix * iy


def _enlarge(row: int, col: int, side: int, margin: int, grid: int) -> Tuple[int, int, int]:
    """Enlarge a window by ``margin`` patches per side, keeping it square and inside the grid (shift, not clip)."""
    s = min(grid, side + 2 * margin)
    return (min(max(row - margin, 0), grid - s), min(max(col - margin, 0), grid - s), s)


def _two_crops_always_placeable(grid: int, side: int, limit: Fraction) -> bool:
    """Wherever the first window goes, some second window overlaps it by at most ``limit`` of its area.

    Overlap factorises over the axes and each factor is smallest at an extreme position, so the four corner
    windows are the only candidates to test.
    """
    m = grid - side
    for r in range(m + 1):
        for c in range(m + 1):
            if not any(_overlap_area(r, c, side, cr, cc, side) <= limit * side * side for cr in (0, m) for cc in (0, m)):
                return False
    return True


def _source_gain(visible_width: float, crop_width: float, model_size: int) -> float:
    """How much finer than the base view a crop samples the source pixels (>= 1).

    The base view maps ``visible_width`` source pixels onto ``model_size`` model pixels; the crop maps
    ``crop_width`` of them.  Below one source pixel per model pixel a crop only interpolates, so the
    crop's sampling step is floored at 1 source pixel: a crop of a small image gains nothing beyond the source.
    """
    base_step = visible_width / model_size
    crop_step = max(crop_width / model_size, 1.0)
    return max(1.0, base_step / crop_step)


def _runner_geometry(runner) -> Tuple[int, int]:
    """``(grid, patch)`` of the runner's vision tower: image_size // patch_size patches per side."""
    vc = runner.model.config.vision_config
    size, patch = int(vc.image_size), int(vc.patch_size)
    if patch < 1 or size % patch:
        raise ValueError(f"vision image_size {size} is not a multiple of patch_size {patch}")
    return size // patch, patch


# ---------------------------------------------------------------------------- the selector / re-encoder
class HighResReencoder:
    """HRR: select regions (Stage 1), then crop, encode, append and generate (Stage 2).

    Parameters
    ----------
    n_crops : 0 (identity control), 1 (default) or 2.
    side : window side in patches; 12 (2x zoom, default) or 8 (3x zoom) are the approved values, any 1..grid works
        (the ``bbox`` control ignores it).
    margin : patches added on every side of each chosen window (default 0); ``side + 2 * margin`` must fit the grid.
    region : ``"densest"`` (primary), ``"center"``, ``"random"`` or ``"bbox"`` (controls).
    seed : seed of the ``random`` control.
    overlap_max : a later window may overlap an earlier one by at most this fraction of its area (default 0.5).
    top_k : patches whose bounding box the ``bbox`` control uses (default: a quarter of the patches = 144).
    max_visual_tokens : cap on ``(1 + n_crops) * grid**2`` (default 1728).
    grid, patch : patches per side and pixels per patch (24 and 14 for LLaVA-1.5; the model input is
        ``grid * patch`` pixels).  ``HighResReencoder.for_runner(runner)`` reads them from the model.
    """

    def __init__(self, n_crops: int = DEFAULT_CROPS, side: int = DEFAULT_SIDE, margin: int = DEFAULT_MARGIN,
                 region: str = "densest", seed: int = 0, overlap_max: float = OVERLAP_MAX,
                 top_k: Optional[int] = None, max_visual_tokens: int = MAX_VISUAL_TOKENS, grid: int = GRID,
                 patch: int = PATCH) -> None:
        grid = _int(grid, "grid")
        if grid < 1:
            raise ValueError(f"grid must be >= 1; got {grid}")
        patch = _int(patch, "patch")
        if patch < 1:
            raise ValueError(f"patch must be >= 1; got {patch}")
        n_crops = _int(n_crops, "n_crops")
        if not 0 <= n_crops <= MAX_CROPS:
            raise ValueError(f"n_crops must be in [0, {MAX_CROPS}]; got {n_crops}")
        if not isinstance(region, str) or region not in REGIONS:
            raise ValueError(f"region must be one of {REGIONS}; got {region!r}")
        uses_window = region in _WINDOW_REGIONS
        side = _int(side, "side")
        if side < 1 or (uses_window and side > grid):                          # bbox does not use `side`
            raise ValueError(f"side must be in [1, {grid}]; got {side}" + ("" if uses_window else f" (ignored by the {region} control, but must be >= 1)"))
        margin = _int(margin, "margin")
        if margin < 0:
            raise ValueError(f"margin must be >= 0; got {margin}")
        seed = _int(seed, "seed")
        overlap_max = _real(overlap_max, "overlap_max")
        if not 0.0 <= overlap_max < 1.0:
            raise ValueError(f"overlap_max must be in [0, 1); got {overlap_max}")
        top_k = max(1, grid * grid // 4) if top_k is None else _int(top_k, "top_k")
        if not 1 <= top_k <= grid * grid:
            raise ValueError(f"top_k must be in [1, {grid * grid}]; got {top_k}")
        max_visual_tokens = _int(max_visual_tokens, "max_visual_tokens")
        if max_visual_tokens < grid * grid:
            raise ValueError(f"max_visual_tokens ({max_visual_tokens}) is below the {grid * grid} original tokens")
        needed = (1 + n_crops) * grid * grid
        if needed > max_visual_tokens:
            raise ValueError(f"{n_crops} crop(s) need {needed} visual tokens (original {grid * grid} + "
                             f"{n_crops} x {grid * grid}) but max_visual_tokens is {max_visual_tokens}")
        if region == "bbox" and n_crops > 1:
            raise ValueError("the bbox control selects one bounding box; use n_crops <= 1")
        if uses_window and side + 2 * margin > grid:
            raise ValueError(f"side {side} + 2 x margin {margin} = {side + 2 * margin} does not fit the {grid}-patch grid")
        self._limit = Fraction(str(overlap_max))                       # the decimal the caller wrote, exactly
        if uses_window and n_crops == 2 and not _two_crops_always_placeable(grid, side + 2 * margin, self._limit):
            raise ValueError(f"two crops of {side + 2 * margin} x {side + 2 * margin} patches cannot always be placed "
                             f"with at most {overlap_max:g} overlap on a {grid} x {grid} grid; use a smaller side/margin "
                             "or a larger overlap_max")
        self.n_crops, self.side, self.margin, self.region, self.seed = n_crops, side, margin, region, seed
        self.overlap_max, self.top_k, self.max_visual_tokens, self.grid, self.patch = overlap_max, top_k, max_visual_tokens, grid, patch

    # ------------------------------------------------------------------ configuration
    @classmethod
    def from_config(cls, cfg: dict, **extra) -> "HighResReencoder":
        """From ``cfg["strategy"]["name"]`` (``highres_reencode``) and ``cfg["strategy"]["hrr"]``
        (``crops``, ``side``, ``margin``, ``region``, ``seed``, ``overlap_max``, ``top_k``, ``max_visual_tokens``).
        Values are validated as they are (no string-to-number conversion); ``extra`` passes ``grid`` / ``patch``."""
        st = (cfg or {}).get("strategy") or {}
        name = str(st.get("name", "")).lower()
        if name not in _CONFIG_NAMES:
            raise ValueError(f"strategy.name={st.get('name')!r} is not HRR; expected one of {_CONFIG_NAMES}")
        h = st.get("hrr") or (cfg or {}).get("hrr") or {}
        if not isinstance(h, Mapping):
            raise TypeError(f"the hrr config section must be a mapping; got {type(h).__name__}")
        keys = (("crops", "n_crops"), ("side", "side"), ("margin", "margin"), ("region", "region"), ("seed", "seed"),
                ("overlap_max", "overlap_max"), ("top_k", "top_k"), ("max_visual_tokens", "max_visual_tokens"))
        unknown = sorted((k for k in h if k not in dict(keys)), key=str)       # a typo must not silently fall back to a default
        if unknown:
            raise ValueError(f"unknown hrr config key(s) {unknown}; allowed: {[k for k, _ in keys]}")
        kw: Dict[str, Any] = {}
        for key, arg in keys:
            if h.get(key) is not None:
                kw[arg] = h[key]
        kw.update(extra)
        return cls(**kw)

    @classmethod
    def for_runner(cls, runner, **kw) -> "HighResReencoder":
        """A re-encoder whose grid and patch size are those of the runner's vision tower."""
        grid, patch = _runner_geometry(runner)
        return cls(grid=grid, patch=patch, **kw)

    def describe(self) -> dict:
        return {"n_crops": self.n_crops, "side": self.side, "margin": self.margin, "region": self.region, "seed": self.seed,
                "overlap_max": self.overlap_max, "top_k": self.top_k, "max_visual_tokens": self.max_visual_tokens,
                "grid": self.grid, "patch": self.patch}

    @property
    def size(self) -> int:
        """Model input side in pixels: ``grid * patch`` (336 for LLaVA-1.5)."""
        return self.grid * self.patch

    @property
    def window_side(self) -> int:
        """Side of every selected window including the margin (``bbox`` windows vary)."""
        return min(self.grid, self.side + 2 * self.margin)

    @property
    def zoom(self) -> Optional[float]:
        """grid / window side, or ``None`` for the bbox control (its windows differ in size)."""
        return None if self.region == "bbox" else self.grid / self.window_side

    @property
    def visual_tokens(self) -> int:
        """Visual tokens passed to the LLM: the original ``grid**2`` plus ``grid**2`` per crop."""
        return (1 + self.n_crops) * self.grid * self.grid

    # ====================================================================== STAGE 1: region selection
    def select(self, scores) -> List[RegionWindow]:
        """The windows to revisit, in selection order (best first).  ``scores``: ``.S`` of a ``PatchScores`` or the
        1-D float score array / tensor itself (``grid**2`` values).  Pure and deterministic; ``scores`` is not modified."""
        g = self.grid
        a = _scores_as_floats(scores, g * g)
        if self.n_crops == 0:
            return []
        ints, den = _exact_integers(a)
        table = _summed_area_table(ints, g)
        if self.region == "bbox":
            return [self._bbox_window(a, table, den)]
        side, margin = self.side, self.margin
        m = g - side + 1
        cands = [(r, c) for r in range(m) for c in range(m)]            # core positions in row-major order
        if self.region == "densest":
            order = sorted(range(len(cands)), key=lambda i: (-_window_sum(table, cands[i][0], cands[i][1], side), i))
        elif self.region == "center":
            def dist2(i):                                               # squared distance of the core centre to the grid
                r, c = cands[i]                                         # centre, in doubled coordinates (exact integers)
                return (2 * r + side - g) ** 2 + (2 * c + side - g) ** 2
            order = sorted(range(len(cands)), key=lambda i: (dist2(i), i))
        else:                                                           # random: a seeded priority per core position
            rng = random.Random(self.seed)
            prio = [rng.random() for _ in cands]
            order = sorted(range(len(cands)), key=lambda i: (prio[i], i))
        chosen: List[RegionWindow] = []
        for _ in range(self.n_crops):
            pick = None
            for i in order:                                             # best-first; ties already lowest index first
                r, c = cands[i]
                fr, fc, fs = _enlarge(r, c, side, margin, g)
                if all(_overlap_area(fr, fc, fs, w.row, w.col, w.side) <= self._limit * fs * fs for w in chosen):
                    pick = (r, c, fr, fc, fs)
                    break
            if pick is None:                                            # excluded by the constructor's feasibility check
                raise RuntimeError("no window satisfies the overlap limit")
            r, c, fr, fc, fs = pick
            chosen.append(RegionWindow(fr, fc, fs, r, c, side, _exact_to_float(_window_sum(table, r, c, side), den), g))
        return chosen

    def _bbox_window(self, a: np.ndarray, table: List[List[int]], den: int) -> RegionWindow:
        """Square window around the bounding box of the top-k patches (ties: lowest patch index), plus the margin."""
        g = self.grid
        top = sorted(range(g * g), key=lambda i: (-a[i], i))[:self.top_k]
        rows = [i // g for i in top]
        cols = [i % g for i in top]
        h, w = max(rows) - min(rows) + 1, max(cols) - min(cols) + 1
        core = max(h, w)
        # the square core, centred on the box (floor on odd differences) and shifted inside the grid
        cr = min(max(min(rows) - (core - h) // 2, 0), g - core)
        cc = min(max(min(cols) - (core - w) // 2, 0), g - core)
        fr, fc, fs = _enlarge(cr, cc, core, self.margin, g)
        return RegionWindow(fr, fc, fs, cr, cc, core, _exact_to_float(_window_sum(table, cr, cc, core), den), g)

    # ====================================================================== STAGE 2: crop, encode, append, generate
    def crop_boxes(self, image_size, windows: List[RegionWindow]) -> List[Tuple[int, int, int, int]]:
        """Original-image integer boxes ``(x0, y0, x1, y1)`` of the windows (``patch_geometry.window_box``).

        Every box lies inside the model-visible region of the image: the model never saw anything outside it.
        """
        w, h = image_size
        return [window_box(w, h, win.row, win.col, win.side, self.size, self.patch) for win in windows]

    def crop_images(self, image, windows: List[RegionWindow]):
        """``(crops, boxes)``: the sub-images of ``image`` at the windows' boxes (RGB, no resampling yet)."""
        if not (hasattr(image, "size") and hasattr(image, "crop") and hasattr(image, "convert")):
            raise TypeError(f"image must be a PIL image (size / crop / convert); got {type(image).__name__}")
        rgb = image if getattr(image, "mode", "RGB") == "RGB" else image.convert("RGB")
        boxes = self.crop_boxes(rgb.size, windows)
        return [rgb.crop(b) for b in boxes], boxes

    @staticmethod
    def crop_pixel_values(runner, crops, like):
        """Each crop through the runner's OWN image processor (the call LLaVA makes for the base image), as
        ``(1, 3, H, W)`` tensors on the model's device and dtype, shaped like the prepared prompt's ``like``."""
        processor = getattr(runner, "processor", None)
        image_processor = getattr(processor, "image_processor", None)
        if image_processor is None:
            raise RuntimeError("HRR needs runner.processor.image_processor to preprocess the crops")
        out = []
        for crop in crops:
            pv = image_processor(images=crop, return_tensors="pt")["pixel_values"]
            if tuple(pv.shape) != tuple(like.shape):
                raise ValueError(f"a preprocessed crop has shape {tuple(pv.shape)} but the prompt's image has {tuple(like.shape)}")
            out.append(pv.to(like.device, like.dtype))
        return out

    @staticmethod
    def encode_crop(runner, pixel_values, like):
        """``(grid**2, d)`` tokens of one crop: the runner's vision tower + projector on that crop alone (batch size 1,
        like the base image), on the CPU in the dtype of ``like`` (the original tokens ``T``).

        The crop goes through ``runner.extract_features`` -- the very call that produced ``T`` -- on a COPY of the
        current prompt that carries the crop's pixels, so the layer and the feature-selection strategy are always the
        runner's own (never a possibly modified ``model.config``) and the runner's prompt state is untouched."""
        import dataclasses
        prepared = getattr(runner, "current_prompt", None)
        if prepared is None:
            raise RuntimeError("the runner holds no prepared prompt, so a crop cannot be encoded the way T was")
        feats = runner.extract_features(dataclasses.replace(prepared, pixel_values=pixel_values)).T
        feats = feats.detach().reshape(-1, feats.shape[-1]).to("cpu", like.dtype)
        if feats.shape != like.shape:
            raise ValueError(f"a crop encodes to {tuple(feats.shape)} but the original tokens are {tuple(like.shape)}")
        if not bool(feats.isfinite().all()):
            raise ValueError("a crop encoded to NaN or Inf")
        return feats

    def _check_runner(self, runner, prepared) -> None:
        grid, patch = _runner_geometry(runner)
        if (grid, patch) != (self.grid, self.patch):
            raise ValueError(f"this re-encoder is built for a {self.grid}x{self.grid} grid of {self.patch}-px patches but the "
                             f"runner's vision tower has {grid}x{grid} of {patch}-px; build it with HighResReencoder.for_runner(runner)")
        n = self.grid * self.grid
        seq = getattr(runner, "image_seq_length", 0)
        if seq and seq != n:
            raise ValueError(f"the runner expects {seq} image tokens but the grid has {n}")
        if prepared.n_image_tokens != n:
            raise ValueError(f"the prepared prompt has {prepared.n_image_tokens} image tokens but the grid has {n}")

    def _context_budget(self, runner, prepared) -> dict:
        """Refuse a run whose token budget or sequence cannot fit (before anything is encoded)."""
        if self.visual_tokens > self.max_visual_tokens:
            raise ValueError(f"{self.n_crops} crop(s) need {self.visual_tokens} visual tokens but max_visual_tokens is "
                             f"{self.max_visual_tokens}")
        text_len = prepared.prompt_len - prepared.n_image_tokens
        seq_len = text_len + self.visual_tokens
        generation = getattr(runner, "generation", None)
        if not isinstance(generation, dict) or "max_new_tokens" not in generation:
            raise ValueError("runner.generation must define max_new_tokens explicitly (the context budget needs it)")
        max_new = _int(generation["max_new_tokens"], "runner.generation['max_new_tokens']")
        if max_new < 1:
            raise ValueError(f"runner.generation['max_new_tokens'] must be a positive integer; got {max_new}")
        limit = getattr(getattr(runner.language_model, "config", None), "max_position_embeddings", None)
        if limit is not None and seq_len + max_new > int(limit):
            raise ValueError(f"prompt text {text_len} + visual tokens {self.visual_tokens} + max_new_tokens {max_new} = "
                             f"{seq_len + max_new} exceeds the language model's context of {int(limit)}")
        return {"text_tokens": text_len, "visual_tokens": self.visual_tokens, "sequence_tokens": seq_len,
                "max_new_tokens": max_new, "max_position_embeddings": None if limit is None else int(limit)}

    def _verified_image(self, runner, prepared, image):
        """``image`` as RGB, after proving it is the image the prompt was prepared from."""
        import torch
        if image is None:
            raise ValueError(f"region {self.region!r} with {self.n_crops} crop(s) needs the original image")
        if not (hasattr(image, "size") and hasattr(image, "crop") and hasattr(image, "convert")):
            raise TypeError(f"image must be a PIL image (size / crop / convert); got {type(image).__name__}")
        image_processor = getattr(getattr(runner, "processor", None), "image_processor", None)
        if image_processor is None:
            raise RuntimeError("HRR needs runner.processor.image_processor to verify the image")
        base = prepared.pixel_values
        again = image_processor(images=image, return_tensors="pt")["pixel_values"].to(base.device, base.dtype)
        if again.shape != base.shape or not bool(torch.equal(again, base)):
            raise ValueError("the image does not match the prepared prompt: its pixel values differ from the ones the "
                             "runner's current prompt was prepared with (a different image, or a different orientation / mode)")
        return image if getattr(image, "mode", "RGB") == "RGB" else image.convert("RGB")

    def apply(self, runner, scored, image=None) -> HRRResult:
        """Append the crop tokens after the original ones and generate with the runner's existing flow.

        ``scored`` is a ``ScoredImage`` of the runner's current prompt (HT's strict identity check); ``image`` the
        original PIL image that prompt was prepared from (needed whenever crops are cropped; verified exactly whenever
        it is supplied, also with zero crops, where ``None`` is accepted because no image is consumed).
        Everything that can fail does so BEFORE any crop is encoded or any text generated.
        """
        import torch
        from .ht_selection import check_prompt_state                    # lazy: HT imports torch

        T, scores = scored.T, scored.scores
        n = self.grid * self.grid
        check_prompt_state(runner, scored)
        prepared = runner.current_prompt
        self._check_runner(runner, prepared)                             # grid / patch / token count first: clearest message
        if T.dim() != 2 or T.shape[0] != n:
            raise ValueError(f"T must have shape ({n}, d) for a {self.grid}x{self.grid} grid; got {tuple(T.shape)}")
        if scores.S.shape[0] != n:
            raise ValueError(f"S has {scores.S.shape[0]} patches but the grid has {n}")
        budget = self._context_budget(runner, prepared)
        info = {"grid": self.grid, "patch": self.patch, "model_size": self.size, "vision_passes": 0, **budget}

        if self.n_crops == 0:                                            # identity control: exactly the baseline
            if image is not None:                                        # no image is consumed, but one that is given is checked
                self._verified_image(runner, prepared, image)
            gen = runner.generate_from_tokens(T)
            return HRRResult(tokens=T.clone(), n_base=n, n_extra=0, crops=[], answer=gen.text, token_ids=gen.token_ids,
                             region=self.region, n_crops=0, info=info)

        windows = self.select(scores)
        rgb = self._verified_image(runner, prepared, image)
        crop_imgs, boxes = self.crop_images(rgb, windows)
        vx0, _, vx1, _ = visible_box(rgb.size[0], rgb.size[1], self.size)
        pixel_values = self.crop_pixel_values(runner, crop_imgs, prepared.pixel_values)
        extra = [self.encode_crop(runner, pv, T) for pv in pixel_values]          # one vision pass per crop, one image at a time
        info["vision_passes"] = len(extra)
        info["image_size"] = tuple(rgb.size)
        crops = [CropInfo(w, b, w.zoom, _source_gain(vx1 - vx0, b[2] - b[0], self.size))
                 for w, b in zip(windows, boxes)]

        tokens = torch.cat([T] + extra, dim=0)                           # a NEW tensor: T itself is never touched
        if tokens.shape[0] > self.max_visual_tokens:                     # defence in depth; the constructor already enforces it
            raise ValueError(f"{tokens.shape[0]} visual tokens exceed max_visual_tokens {self.max_visual_tokens}")
        gen = runner.generate_from_tokens(tokens)
        return HRRResult(tokens=tokens, n_base=n, n_extra=int(tokens.shape[0]) - n, crops=crops, answer=gen.text,
                         token_ids=gen.token_ids, region=self.region, n_crops=self.n_crops, info=info)

    def __call__(self, runner_scorer, image, question: str) -> HRRResult:
        """Score ``image`` for ``question`` with the ``RunnerScorer`` and answer from the original + crop tokens."""
        scored = runner_scorer.score(image, question)
        return self.apply(runner_scorer.runner, scored, image)
