"""
hrr_b2.py -- LADP
=================
Reduced B2 experiment: why does appending a high-resolution crop LOWER VQA accuracy?  A 2 x 2 factorial
(content x placement) around ONE fixed, score-free crop window (the centre window), plus a diagnostic loop check.

    content   "fine"       the crop of the ORIGINAL image at the window (finer source pixels; exactly the crop of the existing HRR)
              "upsampled"  the same window cut out of the 336-px BASE VIEW and bicubically up-sampled to 336 px: identical
                           geometry, identical token count, NO source pixel that the base view does not already contain
              "none"       no crop (diagnostic only: the explicit-position loop on the plain 576 tokens)
    placement "append"     [text | T (576) | crop (576) | text]                         1152 visual tokens
              "replace"    [text | T without the 144 covered tokens | crop (576) | text]  1008 visual tokens

Positions (explicit, one rule for every arm; the prompt layout is s = tokens before the image, n = 576, L = prompt length):
    base token i          s + i                      (the position it has in the unmodified prompt, also when its neighbours are removed)
    crop token j          s + n + j
    text after the image  s + n + n_crop + 0, 1, ...  (the same start in append and replace, so "replace" = "append" with the covered
                                                       tokens DELETED and nothing else moved)
    first answer token    s + n + n_crop + (L - s - n)
The window is chosen by geometry only (the grid centre); S, L and R are never read, so the score maps play no part.

``assemble`` and ``generate_at_positions`` are pure / explicit and tested on the tiny model.  Nothing here modifies HT, SR, the scorers,
the reconstruction checkpoint or ``HighResReencoder``; the crop is produced by that class's own methods.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from torch import Tensor

from . import ladp_pipeline as lp
from .hrr_reencoding import CropInfo, HighResReencoder, HRRResult, _source_gain
from .patch_geometry import crop_geometry, visible_box, window_patch_indices
from .positioned_generation import _check_model, _check_transformers_version, _greedy_settings

NAMES = ("hrr_b2", "b2_hrr")
CONTENTS = ("fine", "upsampled", "none")
PLACEMENTS = ("append", "replace")
DEFAULT_SIDE = 12


# ---------------------------------------------------------------------------- geometry (pure)
def centre_window(grid: int, side: int) -> Tuple[int, int]:
    """Top-left patch of the ``side x side`` window closest to the centre of the grid (the existing ``center`` rule)."""
    if not 1 <= side <= grid:
        raise ValueError(f"side must be in [1, {grid}]; got {side}")
    return (grid - side) // 2, (grid - side) // 2


def base_view(image, size: int):
    """The ``size x size`` RGB image the model sees: short side -> ``size`` (bicubic), long side truncated, centre crop
    (``patch_geometry.crop_geometry``, which mirrors the HF processor)."""
    from PIL import Image
    rgb = image if getattr(image, "mode", "RGB") == "RGB" else image.convert("RGB")
    g = crop_geometry(rgb.size[0], rgb.size[1], size)
    resized = rgb.resize((g.resized_w, g.resized_h), Image.BICUBIC)
    return resized.crop((g.left, g.top, g.left + size, g.top + size))


def upsampled_crop(image, row: int, col: int, side: int, grid: int, patch: int):
    """The window cut from the base view and up-sampled to ``grid * patch`` px: no pixel finer than the base view."""
    from PIL import Image
    size = grid * patch
    view = base_view(image, size)
    box = (col * patch, row * patch, (col + side) * patch, (row + side) * patch)
    return view.crop(box).resize((size, size), Image.BICUBIC)


def assemble(T: Tensor, crop: Tensor, placement: str, covered: np.ndarray) -> Tuple[Tensor, Tensor]:
    """``(tokens, rel_positions)``: the visual tokens and their offsets inside the image block (offset 0 = ``s``).

    Never modifies ``T`` or ``crop`` (``torch.cat`` / indexing build new tensors).  ``crop`` may have zero rows (the loop check).
    """
    if placement not in PLACEMENTS:
        raise ValueError(f"placement must be one of {PLACEMENTS}; got {placement!r}")
    n = int(T.shape[0])
    if placement == "append":
        keep = torch.arange(n)
    else:
        mask = torch.ones(n, dtype=torch.bool)
        mask[torch.as_tensor(np.asarray(covered, dtype=np.int64))] = False
        keep = torch.nonzero(mask).flatten()
    tokens = torch.cat([T[keep], crop], dim=0)
    rel = torch.cat([keep, n + torch.arange(int(crop.shape[0]))]).long()
    return tokens, rel


# ---------------------------------------------------------------------------- generation at explicit positions
@torch.no_grad()
def generate_at_positions(runner, tokens: Tensor, rel_positions: Tensor, n_slots: int, prepared=None):
    """Greedy answer from ``[text before | tokens | text after]`` with explicit positions (see the module docstring).

    ``rel_positions`` (strictly increasing, inside ``[0, n_slots)``) are the offsets of the token rows from the image start;
    the text after the image starts at ``s + n_slots``.  Same decoding loop as ``positioned_generation`` (prefill with the explicit
    positions, then one cached token at a time); returns ``(token_ids, text, positions, first_new_position)``."""
    _check_transformers_version()
    from transformers import DynamicCache
    p = prepared if prepared is not None else getattr(runner, "current_prompt", None)
    if p is None:
        raise RuntimeError("No prompt prepared: call runner.prepare()/prepare_tensors() first.")
    _check_model(runner)
    max_new, eos_ids = _greedy_settings(runner)
    if not bool((p.attention_mask == 1).all()):
        raise ValueError("the prompt's attention mask has zeros (padding); explicit positions need an unpadded prompt")
    rel = torch.as_tensor(rel_positions).long().flatten()
    if int(rel.numel()) != int(tokens.shape[-2]):
        raise ValueError(f"{int(rel.numel())} positions for {int(tokens.shape[-2])} token rows")
    if rel.numel() > 1 and not bool((rel[1:] > rel[:-1]).all()):
        raise ValueError("token positions must be strictly increasing")
    if int(rel.min()) < 0 or int(rel.max()) >= n_slots:
        raise ValueError(f"token offsets must lie in [0, {n_slots}); got [{int(rel.min())}, {int(rel.max())}]")
    s, n, L = int(p.image_start), int(p.n_image_tokens), int(p.prompt_len)
    n_after = L - s - n
    positions = torch.cat([torch.arange(s), s + rel, s + n_slots + torch.arange(n_after)])[None].long()
    first_new = s + n_slots + n_after
    limit = getattr(getattr(runner.language_model, "config", None), "max_position_embeddings", None)
    if limit is not None and first_new + max_new > int(limit):
        raise ValueError(f"first answer position {first_new} + max_new_tokens {max_new} exceeds the context of {int(limit)}")
    embeds, mask = runner.build_inputs_embeds(tokens, p)
    if int(embeds.shape[1]) != int(positions.shape[1]):
        raise ValueError(f"internal mismatch: {int(embeds.shape[1])} embeddings for {int(positions.shape[1])} positions")
    lm = runner.language_model
    import inspect
    extra = {"num_logits_to_keep": 1} if "num_logits_to_keep" in inspect.signature(lm.forward).parameters else {}
    pos = positions.to(embeds.device)
    out = lm(inputs_embeds=embeds, attention_mask=mask, position_ids=pos, past_key_values=DynamicCache(), use_cache=True, **extra)
    cache, logits = out.past_key_values, out.logits[:, -1, :]
    next_pos = torch.full((1, 1), first_new, dtype=torch.long, device=embeds.device)
    ids: List[int] = []
    for step in range(max_new):
        nxt = torch.argmax(logits, dim=-1)
        ids.append(int(nxt))
        if int(nxt) in eos_ids or step == max_new - 1:
            break
        mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
        out = lm(inputs_embeds=lm.get_input_embeddings()(nxt[:, None]), attention_mask=mask, position_ids=next_pos,
                 past_key_values=cache, use_cache=True, **extra)
        cache, logits = out.past_key_values, out.logits[:, -1, :]
        next_pos = next_pos + 1
    token_ids = torch.tensor(ids, dtype=torch.long)
    processor = getattr(runner, "processor", None)
    text = None if processor is None else processor.decode(token_ids, skip_special_tokens=True).strip()
    return token_ids, text, positions[0].cpu(), int(first_new)


# ---------------------------------------------------------------------------- the strategy
class B2Strategy(lp.Strategy):
    """One cell of the reduced-B2 design: ``content`` x ``placement`` around the fixed centre window."""

    name = lp.HRR              # the detail is an ``HRRResult``, so the existing slimming / records / summaries apply unchanged
    needs_scores = False       # the window is geometric: no score is read

    def __init__(self, content: str = "fine", placement: str = "append", side: int = DEFAULT_SIDE) -> None:
        if content not in CONTENTS:
            raise ValueError(f"content must be one of {CONTENTS}; got {content!r}")
        if placement not in PLACEMENTS:
            raise ValueError(f"placement must be one of {PLACEMENTS}; got {placement!r}")
        if content == "none" and placement != "append":
            raise ValueError("content='none' (the loop check) has no crop to place: use placement='append'")
        if isinstance(side, bool) or not isinstance(side, int) or side < 1:
            raise ValueError(f"side must be a positive integer; got {side!r}")
        self.content, self.placement, self.side = content, placement, side

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "B2Strategy":
        st = (cfg or {}).get("strategy") or {}
        h = st.get("hrr") or {}
        unknown = sorted(k for k in h if k not in ("content", "placement", "side"))
        if unknown:
            raise ValueError(f"unknown hrr_b2 key(s) {unknown}; allowed: content, placement, side")
        return cls(**{k: h[k] for k in ("content", "placement", "side") if k in h})

    def describe(self) -> dict:
        return {"b2": True, "content": self.content, "placement": self.placement, "side": self.side, "window": "centre", "crops": int(self.content != "none")}

    def run(self, runner, scored, image=None) -> lp.PipelineResult:
        from .ht_selection import check_prompt_state
        check_prompt_state(runner, scored)
        prepared = runner.current_prompt
        T = scored.T
        enc = HighResReencoder.for_runner(runner, n_crops=1, side=self.side, region="center")
        enc._check_runner(runner, prepared)
        n, grid, patch = enc.grid * enc.grid, enc.grid, enc.patch
        if T.dim() != 2 or T.shape[0] != n:
            raise ValueError(f"T must have shape ({n}, d); got {tuple(T.shape)}")
        enc._context_budget(runner, prepared)                                   # the larger (append) budget is checked for every arm
        win = enc.select(np.zeros(n, dtype=np.float64))[0]                      # the centre window: scores play no part
        assert (win.row, win.col) == centre_window(grid, self.side)
        covered = window_patch_indices(win.row, win.col, win.side, grid)
        crops: List[CropInfo] = []
        if self.content == "none":
            crop = T[:0]
        else:
            rgb = enc._verified_image(runner, prepared, image)
            fine_imgs, boxes = enc.crop_images(rgb, [win])
            vx0, _, vx1, _ = visible_box(rgb.size[0], rgb.size[1], enc.size)
            gain = _source_gain(vx1 - vx0, boxes[0][2] - boxes[0][0], enc.size)
            pic = fine_imgs[0] if self.content == "fine" else upsampled_crop(rgb, win.row, win.col, win.side, grid, patch)
            pv = enc.crop_pixel_values(runner, [pic], prepared.pixel_values)[0]
            crop = enc.encode_crop(runner, pv, T)
            crops = [CropInfo(win, boxes[0], win.zoom, gain if self.content == "fine" else 1.0)]
        tokens, rel = assemble(T, crop, self.placement if self.content != "none" else "append", covered)
        n_slots = n + int(crop.shape[0])
        ids, text, positions, first_new = generate_at_positions(runner, tokens, rel, n_slots, prepared)
        n_base = int(tokens.shape[0]) - int(crop.shape[0])
        info = {"b2_content": self.content, "b2_placement": self.placement, "removed_base_tokens": n - n_base, "visual_tokens": int(tokens.shape[0]),
                "first_new_position": first_new, "image_start": int(prepared.image_start), "n_slots": n_slots, "window": [win.row, win.col, win.side]}
        res = HRRResult(tokens=tokens, n_base=n_base, n_extra=int(crop.shape[0]), crops=crops, answer=text, token_ids=ids,
                        region="center", n_crops=len(crops), info=info)
        return lp.PipelineResult(lp.HRR, self.describe(), text, ids, int(tokens.shape[0]), None, None, res)


def strategy_from_config(cfg: Dict[str, Any]) -> B2Strategy:
    name = str(((cfg or {}).get("strategy") or {}).get("name", "")).lower()
    if name not in NAMES:
        raise ValueError(f"strategy.name={name!r} is not a reduced-B2 strategy; expected one of {NAMES}")
    return B2Strategy.from_config(cfg)
