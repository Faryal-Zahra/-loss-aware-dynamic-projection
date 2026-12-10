"""
ht_variants.py — LADP
=====================
HT (keep the top-k visual tokens, original positions) driven by a NAMED score map instead of always ``S``.

It exists to compare, at the same budget and on the same scored image, which per-patch signal is worth keeping tokens for:

    map             what ranks the patches                                            tie-break
    --------------  ----------------------------------------------------------------  ---------
    S               the pipeline's priority score (the existing HT)                   raw L, index
    S_<variant>     the priority score with another relevance variant                 raw L, index
                    (``scores.extra['S_clearclip']``; needs ``relevance.extra``)
    L               the raw connector loss only                                       index
    L_low           the raw connector loss, direction reversed (lowest L kept)        index
    R, R_<variant>  raw relevance only (current dense CLIP map / ClearCLIP / ...)     raw L, index
    centre          closeness to the centre of the 24 x 24 grid (image-independent)   index
    contrast        local contrast: per-patch std of the grayscale image the model    index
                    sees (resize short side to 336, centre-crop), a pixel statistic
                    that needs no model
    contrast_low    local contrast, direction reversed (lowest contrast kept, so      index
                    keeping k removes the N - k highest-contrast patches)

``centre``, ``contrast`` and ``contrast_low`` are controls: they carry no connector or CLIP information (the raw loss is deliberately NOT used to break ties).
Selection, original-position generation and the prompt-state safeguard are the existing ones (``HardTokenSelector.select_from``,
``positioned_generation.generate_with_positions``, ``ht_selection.check_prompt_state``); nothing in a merged module is changed.
The strategy is a normal ``Strategy`` (kind ``ht``), so the evaluation harness runs it like any HT entry (``name: ht_map``, ``map: S_clearclip``).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Optional

import numpy as np
import torch
from torch import Tensor

from . import ladp_pipeline as lp
from .ht_selection import HardTokenSelector, PRIMARY_BUDGET, SUPPORTED_BUDGETS, check_prompt_state
from .patch_geometry import GRID, PATCH, SIZE, crop_geometry
from .positioned_generation import POSITION_MODES, generate_with_positions

NAMES = ("ht_map", "hard_threshold_map")
FIXED_MAPS = ("S", "L", "L_low", "R", "centre", "contrast", "contrast_low")
_VARIANT_MAP = re.compile(r"^(S|R)_([a-z_]+)$")
_ALLOWED_KEYS = {"name", "map", "top_k", "position_mode"}
_CONTROLS = ("centre", "contrast", "contrast_low")


def valid_map_name(name) -> str:
    if not isinstance(name, str) or not (name in FIXED_MAPS or _VARIANT_MAP.match(name)):
        raise ValueError(f"map must be one of {FIXED_MAPS} or S_<variant> / R_<variant> (for example S_clearclip); got {name!r}")
    return name


def centre_map(grid: int = GRID) -> Tensor:
    """Negative distance of every patch to the grid centre (higher = closer), ``(grid * grid,)`` float32, row-major."""
    r, c = np.divmod(np.arange(grid * grid), grid)
    d = np.hypot(r - (grid - 1) / 2.0, c - (grid - 1) / 2.0)
    return torch.from_numpy((-d).astype(np.float32))


def contrast_map(image, size: int = SIZE, patch: int = PATCH) -> Tensor:
    """Per-patch standard deviation of the grayscale image as the model sees it, ``(grid * grid,)`` float32, row-major.

    ``image`` is the PIL image the strategy is run on.  Grayscale (PIL ``L``), resized so the short side is ``size`` (bicubic, long side
    truncated, like the HF processor) and centre-cropped to ``size`` x ``size``; no EXIF transposition (the evaluation does not apply one).
    """
    from PIL import Image
    if not hasattr(image, "convert") or not hasattr(image, "size"):
        raise TypeError(f"the contrast map needs a PIL image; got {type(image).__name__}")
    w, h = image.size
    g = crop_geometry(w, h, size)
    gray = image.convert("L").resize((g.resized_w, g.resized_h), Image.BICUBIC)
    a = np.asarray(gray, dtype=np.float32)[g.top:g.top + size, g.left:g.left + size]
    n = size // patch
    return torch.from_numpy(a.reshape(n, patch, n, patch).std(axis=(1, 3)).reshape(-1).astype(np.float32))


class MapHTStrategy(lp.Strategy):
    """HT from a named score map: top-``k`` patches by the map, original positions."""

    name = lp.HT
    needs_scores = True

    def __init__(self, map_name: str, k: int = PRIMARY_BUDGET, position_mode: str = lp.DEFAULT_POSITION_MODE,
                 budgets=SUPPORTED_BUDGETS) -> None:
        """``budgets`` is the set of budgets accepted (only the tests, with 16-patch tiny models, change it)."""
        self.map = valid_map_name(map_name)
        self.selector = HardTokenSelector(k, budgets)
        if not isinstance(position_mode, str) or position_mode not in POSITION_MODES:
            raise ValueError(f"position_mode must be one of {POSITION_MODES}; got {position_mode!r}")
        self.position_mode = position_mode

    def describe(self) -> dict:
        tie = "index" if self.map in _CONTROLS or self.map in ("L", "L_low") else "L"
        return {"k": self.selector.k, "position_mode": self.position_mode, "map": self.map, "tie_break": tie}

    # ------------------------------------------------------------------ the map
    def score_map(self, scored, image=None) -> Tensor:
        """``(N,)`` ranking values and the tie-break vector for ``scored`` (higher = kept first)."""
        sc = scored.scores
        n = int(sc.S.shape[0])
        if self.map == "S":
            return sc.S
        if self.map == "L":
            return sc.L
        if self.map == "L_low":
            return -sc.L                                        # same selector as "L", only the direction is reversed
        if self.map == "R":
            return sc.R
        if self.map == "centre":
            m = centre_map(int(round(n ** 0.5)))
        elif self.map in ("contrast", "contrast_low"):
            if image is None:
                raise ValueError(f"the {self.map!r} map needs the image the scored result belongs to")
            m = contrast_map(image, size=int(round(n ** 0.5)) * PATCH)      # the model's view: grid x patch pixels (24 x 14 = 336 for LLaVA-1.5)
            if self.map == "contrast_low":
                m = -m                                                     # same selector as "contrast", only the direction is reversed
        else:
            extra = getattr(sc, "extra", None) or {}
            if self.map not in extra:
                raise KeyError(f"the scores have no {self.map!r}; available variant maps: {sorted(extra)}. "
                               "Configure relevance.extra in the base config (for example [clearclip]).")
            m = extra[self.map]
        if m.shape != sc.S.shape:
            raise ValueError(f"the {self.map!r} map has {tuple(m.shape)} values but there are {tuple(sc.S.shape)} patches")
        return m

    def tie_break(self, scored, ranking: Tensor) -> Tensor:
        """Raw L breaks ties for the pipeline maps; the controls and ``L`` itself fall back to the patch index."""
        if self.map in _CONTROLS or self.map in ("L", "L_low"):
            return torch.zeros_like(ranking, dtype=torch.float32)
        return scored.scores.L

    # ------------------------------------------------------------------ run
    def run(self, runner, scored, image=None) -> lp.PipelineResult:
        check_prompt_state(runner, scored)                                       # stale / foreign scored result -> RuntimeError before anything is selected
        T = scored.T
        if T.dim() != 2 or T.shape[0] != scored.scores.S.shape[0]:
            raise ValueError(f"T has shape {tuple(T.shape)} but there are {tuple(scored.scores.S.shape)} scored patches")
        ranking = self.score_map(scored, image).detach().float().cpu()
        kept = self.selector.select_from(ranking, self.tie_break(scored, ranking).detach().float().cpu())
        res = generate_with_positions(runner, T[kept], kept, self.position_mode, prepared=runner.current_prompt)
        return lp.PipelineResult(lp.HT, self.describe(), res.text, res.token_ids, int(kept.numel()), self.position_mode, kept, res)


def strategy_from_config(cfg: dict) -> MapHTStrategy:
    """``cfg["strategy"]``: ``name: ht_map``, ``map``, ``top_k`` (default 144), ``position_mode`` (default ``original``)."""
    st = (cfg or {}).get("strategy")
    if not isinstance(st, Mapping):
        raise ValueError("the configuration needs a 'strategy' mapping")
    if str(st.get("name", "")).lower() not in NAMES:
        raise ValueError(f"strategy.name={st.get('name')!r} is not a map-driven HT; expected one of {NAMES}")
    extra = sorted((k for k in st if k not in _ALLOWED_KEYS), key=str)
    if extra:
        raise ValueError(f"strategy {st.get('name')!r} does not take the key(s) {extra} (allowed: {sorted(_ALLOWED_KEYS)})")
    if "map" not in st:
        raise ValueError(f"strategy {st.get('name')!r} needs 'map': one of {FIXED_MAPS} or S_<variant> / R_<variant>")
    k = st.get("top_k", PRIMARY_BUDGET)
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError(f"strategy.top_k must be an integer budget; got {type(k).__name__} {k!r}")
    mode = st.get("position_mode")
    return MapHTStrategy(st["map"], k, lp.DEFAULT_POSITION_MODE if mode is None else mode)
