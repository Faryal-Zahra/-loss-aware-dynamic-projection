"""
positioned_generation.py — LADP
===============================
Greedy generation from a SUBSET of the visual tokens in which every remaining token keeps the position
it has in the full (unpruned) prompt -- what the report asks of hard thresholding (§5.3.4.1: "passes only
the corresponding tokens, in their original order and with their original position indices").

    full prompt (length L)   [ text before | patch 0 … patch 575 | text after ]
                               pos 0 … s-1    s … s+575            s+576 … L-1       answer: L, L+1, …

    HT keeps patches idx     [ text before | kept patches        | text after ]
    position_mode="original"   0 … s-1       s+idx_0, s+idx_1, …    s+576 … L-1       answer: L, L+1, …
    position_mode="compact"    0 … s-1       s, s+1, …              s+K … S-1          answer: S, S+1, …   (ablation)

Dropped patches leave GAPS in the position numbers; they are not in the sequence or in the key/value
cache, so the run is as short and as cheap as the compact one.  Llama's rotary embedding only uses the
differences between positions, so every distance the model sees equals the baseline's.

Why not ``language_model.generate(..., position_ids=...)``: in transformers 4.46.3 ``generate`` builds
``position_ids`` from the attention-mask cumulative sum (which closes the gaps) and, when the caller supplies
them, never extends them while decoding (it re-slices ``position_ids[:, -1:]`` of the PROMPT at every step),
so every generated token would get a stale position.  This module therefore runs the (greedy) decoding loop
itself: one prefill with the explicit positions, then one token at a time at the next position.

Scope and safeguards (fail closed):
* greedy decoding only (``do_sample`` false, one beam) with ``max_new_tokens`` required, positive, explicit;
  any other generation key is refused, and so is every ``GenerationConfig`` field that is not at its library default
  unless it provably cannot matter to greedy search (see ``_IGNORED_CONFIG_FIELDS``): logits processors, penalties,
  forced tokens, ``penalty_alpha`` (contrastive search), assisted / DoLa / constrained / beam modes, ``max_time``,
  ``stop_strings``, ``use_cache=False``, and any field this module has never heard of;
* the tokens are one image's rows: ``(K, d)`` or ``(1, K, d)``; any other batch size or rank is refused;
* the language model must be a Llama (rotary positions) accepting ``position_ids`` / ``past_key_values``;
* the kept indices must be strictly ascending, unique, inside the image slots and match the tokens given;
* the prompt must have no padding; ``prompt length + max_new_tokens`` must fit ``max_position_embeddings``;
* transformers must be exactly ``SUPPORTED_TRANSFORMERS_VERSION`` (4.46.3, the only version this loop was verified on): the
  cache defaults, the ``position_ids`` handling of ``generate`` and the legacy LLaVA decoding path all change in later releases.
Nothing here changes ``LlavaRunner``, its prompt state, its baseline path or ``generate_from_tokens``.
Everything that can fail does so BEFORE the language model runs.
"""

from __future__ import annotations

import numbers
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence

import numpy as np
import torch
from torch import Tensor

POSITION_MODES = ("original", "compact")
SUPPORTED_TRANSFORMERS_VERSION = "4.46.3"          # the one release the decoding loop and its tests were verified against
_ALLOWED_GENERATION_KEYS = ("max_new_tokens", "do_sample")
# Generation-config fields that cannot change a greedy, cached decode that stops at EOS or at the runner's max_new_tokens
# (transformers 4.46.3: ``GenerationConfig.get_generation_mode`` / ``_get_logits_processor`` / ``_get_stopping_criteria``).
# EVERY OTHER field must be unset or equal to the library default, so a setting this module has never heard of
# (a new transformers field, a custom attribute, ``generation_kwargs``) is refused instead of silently ignored.
_IGNORED_CONFIG_FIELDS = frozenset({
    "bos_token_id", "pad_token_id", "decoder_start_token_id",           # ids: never read by a greedy decoder-only loop
    "eos_token_id",                                                      # read below (the stopping ids)
    "max_length", "max_new_tokens",                                      # superseded by runner.generation["max_new_tokens"]
    "do_sample",                                                         # checked below together with the runner's own setting
    "transformers_version", "_from_model_config", "_from_auto",         # provenance
    "output_attentions", "output_hidden_states", "output_scores", "output_logits", "return_dict_in_generate", "return_legacy_cache",
    "temperature", "top_k", "top_p", "min_p", "typical_p", "epsilon_cutoff", "eta_cutoff",   # logits warpers: only built when do_sample is true
    "length_penalty", "early_stopping",                                  # beam search only (num_beams must be 1)
    "is_assistant", "num_assistant_tokens", "num_assistant_tokens_schedule", "assistant_confidence_threshold",
    "max_matching_ngram_size",                                           # assisted generation only (prompt_lookup_num_tokens must be unset)
})
# fields where "unset" (None) is NOT the same as the default, so they must equal the default exactly
_EXACT_CONFIG_FIELDS = frozenset({"use_cache", "num_beams", "num_beam_groups", "num_return_sequences"})


def _int(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer; got {type(value).__name__} {value!r}")
    return int(value)


@dataclass
class PositionedResult:
    """Outcome of one positioned generation."""
    token_ids: Tensor              # (n_new,) CPU long: the generated ids, EOS included when it was produced (as ``generate`` does)
    text: Optional[str]            # decoded answer (None if the runner has no processor)
    positions: Tensor              # (S,) CPU long: the position of every prompt token that was fed
    first_new_position: int        # position of the first generated token (L in "original" mode, S in "compact" mode)
    position_mode: str
    n_prompt_tokens: int           # S: tokens actually present in the sequence
    n_kept: int                    # K: image tokens kept
    stop_reason: str               # "eos" | "max_new_tokens"
    logits: Optional[List[Tensor]] = None    # per generated token: the (vocab,) float32 CPU logits it was chosen from (return_logits=True)


# ---------------------------------------------------------------------------- validation
def check_kept_indices(kept, n_patches: int) -> Tensor:
    """``kept`` as a 1-D CPU long tensor: integers, strictly ascending (hence unique), inside ``[0, n_patches)``, at least one."""
    if torch.is_tensor(kept):
        t = kept.detach().cpu()
    elif isinstance(kept, np.ndarray):
        t = torch.from_numpy(kept)
    elif isinstance(kept, (list, tuple)):
        t = torch.tensor([_int(v, "kept index") for v in kept], dtype=torch.long)
    else:
        raise TypeError(f"kept indices must be a tensor, an array or a list of ints; got {type(kept).__name__}")
    if t.dtype == torch.bool or t.is_floating_point() or t.is_complex():
        raise TypeError(f"kept indices must be integers; got dtype {t.dtype}")
    if t.dim() != 1:
        raise ValueError(f"kept indices must be 1-D; got shape {tuple(t.shape)}")
    if t.numel() == 0:
        raise ValueError("at least one image token must be kept")
    t = t.long()
    if int(t.min()) < 0 or int(t.max()) >= n_patches:
        raise ValueError(f"kept indices must lie in [0, {n_patches}); got range [{int(t.min())}, {int(t.max())}]")
    if t.numel() > 1 and not bool((t[1:] > t[:-1]).all()):
        raise ValueError("kept indices must be strictly ascending (original spatial order, no duplicates)")
    return t


def build_positions(prepared, kept, position_mode: str = "original"):
    """``(positions, first_new_position)`` for the sequence ``[text before | kept image tokens | text after]``.

    ``positions`` is a ``(1, S)`` CPU long tensor.  ``"original"``: text before at ``0 … s-1``, kept patch ``i`` at
    ``s + i``, text after at ``s+n … L-1`` (the positions of the full prompt) and the answer starts at ``L``.
    ``"compact"``: ``0 … S-1`` (what ``generate_from_tokens`` does) and the answer starts at ``S``.
    """
    if position_mode not in POSITION_MODES:
        raise ValueError(f"position_mode must be one of {POSITION_MODES}; got {position_mode!r}")
    s, n, L = int(prepared.image_start), int(prepared.n_image_tokens), int(prepared.prompt_len)
    kept = check_kept_indices(kept, n)
    S = L - n + int(kept.numel())
    if position_mode == "compact":
        return torch.arange(S, dtype=torch.long)[None], S
    pos = torch.cat([torch.arange(s, dtype=torch.long), s + kept, torch.arange(s + n, L, dtype=torch.long)])[None]
    return pos, L


def _check_transformers_version() -> None:
    """Refuse to run on any transformers release other than ``SUPPORTED_TRANSFORMERS_VERSION`` (fail closed).

    The loop relies on behaviour of that release: ``DynamicCache`` as the default cache object, the ``num_logits_to_keep``
    argument of the Llama forward, the generation-config fields listed in ``_IGNORED_CONFIG_FIELDS`` and the legacy LLaVA
    decoding path.  Pre-releases, dev builds and local builds count as different versions; an unreadable version is refused."""
    import transformers
    from packaging.version import InvalidVersion, Version          # a hard dependency of transformers; an ImportError here is reported as it is
    found = getattr(transformers, "__version__", None)
    try:
        ok = Version(str(found)) == Version(SUPPORTED_TRANSFORMERS_VERSION)
    except (InvalidVersion, TypeError):
        ok = False
    if not ok:
        raise RuntimeError(f"positioned generation is verified only on transformers {SUPPORTED_TRANSFORMERS_VERSION}; "
                           f"found {found!r}. Refusing to run on an unverified version.")


def _check_model(runner) -> None:
    lm = runner.language_model
    if getattr(getattr(lm, "config", None), "model_type", None) != "llama":
        raise ValueError("positioned generation is implemented for Llama language models (rotary positions); "
                         f"got model_type={getattr(getattr(lm, 'config', None), 'model_type', None)!r}")
    import inspect
    params = inspect.signature(lm.forward).parameters
    missing = [p for p in ("position_ids", "past_key_values", "use_cache") if p not in params]
    if missing:
        raise ValueError(f"the language model's forward() does not accept {missing}; positioned generation is unsupported")


def _check_generation_config(cfg) -> None:
    """Refuse a ``GenerationConfig`` that would make ``generate`` do anything but plain greedy search.

    Every field outside ``_IGNORED_CONFIG_FIELDS`` must be unset or at the library default, ``penalty_alpha`` must be unset or 0
    (any positive value, with the default ``top_k`` of 50, switches ``generate`` to contrastive search), and finally the
    library's own mode selection, evaluated with sampling off, must say greedy search."""
    import copy
    from transformers import GenerationConfig
    from transformers.generation.configuration_utils import GenerationMode

    defaults = GenerationConfig().to_dict()
    for name, value in cfg.to_dict().items():
        if name in _IGNORED_CONFIG_FIELDS:
            continue
        if name == "penalty_alpha":
            neutral = value is None or (isinstance(value, numbers.Real) and not isinstance(value, bool) and value == 0)
        elif name in _EXACT_CONFIG_FIELDS:
            neutral = value == defaults.get(name)
        else:
            neutral = value is None or value == defaults.get(name)
        if not neutral:
            raise ValueError(f"generation_config.{name}={value!r} could change the logits, the stopping rule or the decoding "
                             "strategy and is not implemented by positioned generation (greedy search only)")
    greedy = copy.deepcopy(cfg)
    greedy.do_sample = False
    mode = greedy.get_generation_mode()
    if mode != GenerationMode.GREEDY_SEARCH:
        raise ValueError(f"the generation config selects {mode!r}, not greedy search; positioned generation is greedy only")


def _greedy_settings(runner):
    """``(max_new_tokens, eos_ids)`` after refusing everything this greedy loop does not implement."""
    gen = getattr(runner, "generation", None)
    if not isinstance(gen, dict) or "max_new_tokens" not in gen:
        raise ValueError("runner.generation must define max_new_tokens explicitly")
    extra = sorted(set(gen) - set(_ALLOWED_GENERATION_KEYS), key=str)
    if extra:
        raise ValueError(f"unsupported generation setting(s) {extra}; positioned generation is greedy decoding only "
                         f"and understands {list(_ALLOWED_GENERATION_KEYS)}")
    max_new = _int(gen["max_new_tokens"], "runner.generation['max_new_tokens']")
    if max_new < 1:
        raise ValueError(f"runner.generation['max_new_tokens'] must be a positive integer; got {max_new}")
    cfg = runner.model.generation_config
    do_sample = gen.get("do_sample", getattr(cfg, "do_sample", False))          # as in generate(): the runner's setting overrides the config's
    if do_sample is not False:
        raise ValueError(f"sampling is not supported (do_sample={do_sample!r}); positioned generation is greedy")
    _check_generation_config(cfg)
    eos = getattr(cfg, "eos_token_id", None)
    eos_ids = set() if eos is None else {int(eos)} if isinstance(eos, numbers.Integral) else {int(e) for e in eos}
    return max_new, eos_ids


# ---------------------------------------------------------------------------- generation
@torch.no_grad()
def generate_with_positions(runner, tokens: Tensor, kept, position_mode: str = "original", prepared=None,
                            return_logits: bool = False) -> PositionedResult:
    """Greedy answer from ``tokens`` (the kept image tokens, rows in the order of ``kept``) at explicit positions.

    ``runner`` is a ``LlavaRunner``; ``prepared`` defaults to its current prompt.  ``kept`` are the patch indices
    the rows of ``tokens`` came from (``HardTokenSelector.select`` returns them, ascending).  Nothing about the
    runner is modified; the language model is called directly, ``model.generate`` is not used.
    """
    _check_transformers_version()
    from transformers import DynamicCache

    p = prepared if prepared is not None else getattr(runner, "current_prompt", None)
    if p is None:
        raise RuntimeError("No prompt prepared: call runner.prepare()/prepare_tensors() first.")
    if not torch.is_tensor(tokens):
        raise TypeError(f"tokens must be a (K, d) or (1, K, d) floating-point tensor; got {type(tokens).__name__}")
    if not tokens.is_floating_point():
        raise TypeError(f"tokens must be a floating-point tensor; got dtype {tokens.dtype}")
    if tokens.dim() == 3:
        if int(tokens.shape[0]) != 1:
            raise ValueError(f"tokens must have batch size 1 ((K, d) or (1, K, d)); got shape {tuple(tokens.shape)}")
    elif tokens.dim() != 2:
        raise ValueError(f"tokens must have shape (K, d) or (1, K, d); got shape {tuple(tokens.shape)}")
    _check_model(runner)
    max_new, eos_ids = _greedy_settings(runner)
    kept = check_kept_indices(kept, int(p.n_image_tokens))
    if not bool((p.attention_mask == 1).all()):
        raise ValueError("the prompt's attention mask has zeros (padding); positioned generation needs an unpadded prompt")
    n_rows = int(tokens.shape[-2])
    if n_rows != int(kept.numel()):
        raise ValueError(f"{n_rows} token rows were given for {int(kept.numel())} kept indices")
    positions, first_new = build_positions(p, kept, position_mode)
    limit = getattr(getattr(runner.language_model, "config", None), "max_position_embeddings", None)
    if limit is not None and first_new + max_new > int(limit):
        raise ValueError(f"first answer position {first_new} + max_new_tokens {max_new} exceeds the language model's "
                         f"context of {int(limit)}")
    embeds, mask = runner.build_inputs_embeds(tokens, p)              # validates the tokens (floating, finite, width)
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
    scores: List[Tensor] = []
    stop = "max_new_tokens"
    for step in range(max_new):
        if return_logits:
            scores.append(logits[0].float().cpu())
        nxt = torch.argmax(logits, dim=-1)                              # greedy; ties -> the lowest id, as generate does
        ids.append(int(nxt))
        if int(nxt) in eos_ids:
            stop = "eos"
            break
        if step == max_new - 1:
            break
        mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
        out = lm(inputs_embeds=lm.get_input_embeddings()(nxt[:, None]), attention_mask=mask, position_ids=next_pos,
                 past_key_values=cache, use_cache=True, **extra)
        cache, logits = out.past_key_values, out.logits[:, -1, :]
        next_pos = next_pos + 1
    token_ids = torch.tensor(ids, dtype=torch.long)
    processor = getattr(runner, "processor", None)
    text = None if processor is None else processor.decode(token_ids, skip_special_tokens=True).strip()
    return PositionedResult(token_ids=token_ids, text=text, positions=positions[0].cpu(), first_new_position=int(first_new),
                            position_mode=position_mode, n_prompt_tokens=int(positions.shape[1]), n_kept=int(kept.numel()),
                            stop_reason=stop, logits=scores if return_logits else None)
