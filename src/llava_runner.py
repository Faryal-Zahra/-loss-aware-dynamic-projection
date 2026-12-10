"""
llava_runner.py — LADP
======================
Run LLaVA-1.5 in the two ways LADP needs:

1. **Baseline** (unchanged behaviour): ``model.generate(input_ids, attention_mask,
   pixel_values, **GENERATION)`` with the standard prompt — exactly the path of
   ``llava_answer`` in ``scripts/run_diagnostic.py`` / ``run_baseline.py``.
2. **Pruned / modified visual tokens**: ``generate_from_tokens(T_prime)`` builds
   ``inputs_embeds`` by replacing the 576 image-placeholder embeddings of the prompt
   with ``T_prime`` (K <= 576 rows, in the order given) and decodes with the language
   model only.  With the original, unmodified ``T`` (all 576 tokens, original order)
   it reproduces the baseline path.

One vision pass yields all three feature tensors LADP needs (``LlavaFeatureCapture``):

    E  (N, dv)  projector input   (penultimate layer, CLS removed)   — g_phi's input
    T  (N, dt)  projector output  (what the LLM normally receives)
    X  (N, dv)  vision tower final layer, CLS removed (``E_final``)  — relevance input

Scope: this module only runs the model.  Scoring, selection (HT / SR / HRR), the
LADP pipeline and VQA evaluation live elsewhere.

Batch size is 1 (one image + one prompt), as in the rest of the project.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
from torch import Tensor

from .feature_capture import LlavaFeatureCapture
from .vqa_eval import GENERATION, build_prompt

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PreparedInput:
    """Tokenised prompt + image for one query (batch size 1), on the model's device.

    ``image_start`` / ``n_image_tokens`` locate the contiguous run of ``<image>``
    placeholders in ``input_ids`` (576 for LLaVA-1.5-7B).

    Frozen: the fields cannot be reassigned.  Every ``prepare`` / ``prepare_tensors`` call creates
    a new object, which is what identifies a prompt state (see ``LlavaRunner.current_prompt``).
    """
    input_ids: Tensor            # (1, L) long
    attention_mask: Tensor       # (1, L) long
    pixel_values: Tensor         # (1, 3, H, W) in the model dtype
    image_start: int
    n_image_tokens: int

    @property
    def prompt_len(self) -> int:
        return int(self.input_ids.shape[1])


@dataclass
class VisualFeatures:
    """E, T, X of one image from a single vision pass (CPU tensors, model dtype)."""
    E: Tensor
    T: Tensor
    X: Tensor
    H: Optional[Tensor] = None   # hidden_states[-2] WITH CLS (1 + N, dv): input of the last vision block (dense relevance); None if not returned


@dataclass
class GenerationResult:
    token_ids: Tensor            # (n_new,) generated ids, prompt excluded
    text: Optional[str]          # decoded answer (None if the runner has no processor)
    features: Optional[VisualFeatures] = None   # only set by generate_baseline(capture_features=True)


def _find(model, name: str):
    inner = getattr(model, "model", None)
    v = getattr(model, name, None)
    if v is None and inner is not None:
        v = getattr(inner, name, None)
    return v


class LlavaRunner:
    """Wraps a ``LlavaForConditionalGeneration`` (+ processor) for LADP.

    Parameters
    ----------
    model : LlavaForConditionalGeneration, already on its device, in eval mode is
        enforced here.
    processor : the matching ``AutoProcessor`` (needed for :meth:`prepare` and for
        decoding to text); optional for token-level use.
    generation : generation kwargs for both paths (default: the project's greedy
        ``GENERATION``).
    """

    def __init__(self, model, processor=None, generation: Optional[Dict[str, Any]] = None) -> None:
        self.model = model.eval()
        self.processor = processor
        self.generation = dict(GENERATION if generation is None else generation)

        self.language_model = _find(model, "language_model")
        if self.language_model is None:
            raise RuntimeError("Model has no language_model (expected a LLaVA-style model).")
        emb = self.language_model.get_input_embeddings()
        self._embed = emb
        self.hidden_size = int(emb.weight.shape[1])
        self.image_token_index = int(model.config.image_token_index)
        self.image_seq_length = int(getattr(model.config, "image_seq_length", 0) or 0)
        self._layer = model.config.vision_feature_layer
        self._strategy = model.config.vision_feature_select_strategy
        self._current: Optional[PreparedInput] = None

    # ------------------------------------------------------------------ loading

    @classmethod
    def from_pretrained(cls, model_name: str = "llava-hf/llava-1.5-7b-hf",
                        device: "str | torch.device" = "cuda", precision: str = "fp16",
                        generation: Optional[Dict[str, Any]] = None) -> "LlavaRunner":
        """Load model + processor the same way as ``load_llava`` in run_diagnostic.py."""
        from transformers import AutoProcessor, LlavaForConditionalGeneration

        if precision not in ("fp16", "fp32"):
            raise ValueError(f"precision must be 'fp16' or 'fp32', got {precision!r}")
        dtype = torch.float16 if precision == "fp16" else torch.float32
        device = torch.device(device)
        logger.info("Loading LLaVA-1.5 '%s' on %s (%s) …", model_name, device, dtype)
        processor = AutoProcessor.from_pretrained(model_name)
        model = LlavaForConditionalGeneration.from_pretrained(
            model_name, torch_dtype=dtype, low_cpu_mem_usage=True).to(device)
        return cls(model, processor, generation)

    # ------------------------------------------------------------ device / dtype

    @property
    def device(self) -> torch.device:
        return self._embed.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self._embed.weight.dtype

    # --------------------------------------------------------------- preparation

    def prepare(self, image, question: str) -> PreparedInput:
        """Build the prompt inputs for (image, question) — same call as the baseline."""
        if self.processor is None:
            raise RuntimeError("prepare() needs a processor; use prepare_tensors() instead.")
        inp = self.processor(images=image, text=build_prompt(question), return_tensors="pt")
        return self.prepare_tensors(inp["input_ids"], inp["attention_mask"], inp["pixel_values"])

    def prepare_tensors(self, input_ids: Tensor, attention_mask: Tensor,
                        pixel_values: Tensor) -> PreparedInput:
        """Validate pre-tokenised inputs, move them to the model's device/dtype and remember
        them as the current prompt (used by ``generate_from_tokens`` by default)."""
        if input_ids.dim() != 2 or input_ids.shape[0] != 1:
            raise ValueError(f"input_ids must have shape (1, L); got {tuple(input_ids.shape)}")
        if attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask and input_ids must have the same shape")
        if pixel_values.dim() != 4 or pixel_values.shape[0] != 1:
            raise ValueError(f"pixel_values must have shape (1, C, H, W); got {tuple(pixel_values.shape)}")
        is_img = (input_ids[0] == self.image_token_index).nonzero(as_tuple=True)[0]
        n = int(is_img.numel())
        if n == 0:
            raise ValueError("The prompt contains no <image> placeholder tokens.")
        start = int(is_img[0])
        if int(is_img[-1]) - start + 1 != n:
            raise ValueError("The <image> placeholder tokens are not contiguous.")
        if self.image_seq_length and n != self.image_seq_length:
            raise ValueError(f"The prompt has {n} <image> tokens but the model expects "
                             f"{self.image_seq_length}; the processor did not expand the image "
                             "placeholder (patch_size / vision_feature_select_strategy missing?).")
        dev = self.device
        prepared = PreparedInput(
            input_ids=input_ids.to(dev), attention_mask=attention_mask.to(dev),
            pixel_values=pixel_values.to(dev, self.dtype), image_start=start, n_image_tokens=n)
        self._current = prepared
        return prepared

    @property
    def current_prompt(self) -> Optional[PreparedInput]:
        """The prepared prompt the runner currently holds (``None`` before the first ``prepare``).

        Read-only: there is no setter, so the runner's state can only change through
        ``prepare`` / ``prepare_tensors``.  The returned object is the very one those methods
        returned, so ``runner.current_prompt is prepared`` tells whether a prompt is still
        current.  Its tensors are shared with the runner and must not be modified in place.
        """
        return self._current

    def _resolve(self, prepared: Optional[PreparedInput]) -> PreparedInput:
        p = prepared if prepared is not None else self._current
        if p is None:
            raise RuntimeError("No prompt prepared: call prepare()/prepare_tensors() first.")
        return p

    # -------------------------------------------------------------- vision pass

    def _capture(self, cap: LlavaFeatureCapture) -> VisualFeatures:
        if cap.E is None or cap.T is None or cap.E_final is None:
            raise RuntimeError("Feature capture did not record E, T and X (no vision pass ran?).")
        if cap.n_calls != 1:
            raise RuntimeError(f"Expected exactly one vision pass, saw {cap.n_calls}.")
        return VisualFeatures(E=cap.E, T=cap.T, X=cap.E_final, H=cap.H)

    @torch.no_grad()
    def extract_features(self, prepared: Optional[PreparedInput] = None) -> VisualFeatures:
        """E, T and X for the prepared image from ONE vision-tower + projector pass.

        The LLM is not run.  Returned tensors are on the CPU in the model's dtype.
        """
        p = self._resolve(prepared)
        with LlavaFeatureCapture(self.model) as cap:
            self.model.get_image_features(
                pixel_values=p.pixel_values, vision_feature_layer=self._layer,
                vision_feature_select_strategy=self._strategy)
        return self._capture(cap)

    # ----------------------------------------------------------------- baseline

    def _decode(self, ids: Tensor) -> Optional[str]:
        if self.processor is None:
            return None
        return self.processor.decode(ids, skip_special_tokens=True).strip()

    @torch.no_grad()
    def generate_baseline(self, prepared: Optional[PreparedInput] = None,
                          capture_features: bool = False) -> GenerationResult:
        """The original LLaVA path: ``model.generate(**inputs, **GENERATION)``.

        With ``capture_features`` E, T, X are recorded from the vision pass that generation
        itself performs (no extra pass).  Behaviour of the generation is identical either way.
        """
        p = self._resolve(prepared)
        inputs = dict(input_ids=p.input_ids, attention_mask=p.attention_mask,
                      pixel_values=p.pixel_values)
        if capture_features:
            with LlavaFeatureCapture(self.model) as cap:
                out = self.model.generate(**inputs, **self.generation)
            feats = self._capture(cap)
        else:
            out = self.model.generate(**inputs, **self.generation)
            feats = None
        ids = out[0, p.prompt_len:]
        return GenerationResult(token_ids=ids.cpu(), text=self._decode(ids), features=feats)

    # -------------------------------------------------- modified visual tokens

    def _check_tokens(self, T_prime: Tensor) -> Tensor:
        if not torch.is_tensor(T_prime) or not T_prime.is_floating_point():
            raise TypeError("T_prime must be a floating-point tensor")
        if T_prime.dim() == 3 and T_prime.shape[0] == 1:
            T_prime = T_prime[0]
        if T_prime.dim() != 2:
            raise ValueError(f"T_prime must have shape (K, d) or (1, K, d); got {tuple(T_prime.shape)}")
        if T_prime.shape[0] < 1:
            raise ValueError("T_prime holds zero visual tokens; at least one is required")
        if T_prime.shape[1] != self.hidden_size:
            raise ValueError(f"T_prime has feature dimension {T_prime.shape[1]} but the language "
                             f"model's hidden size is {self.hidden_size}")
        if not torch.isfinite(T_prime).all():
            raise ValueError("T_prime contains NaN or Inf")
        return T_prime

    @torch.no_grad()
    def build_inputs_embeds(self, T_prime: Tensor, prepared: Optional[PreparedInput] = None):
        """``(inputs_embeds, attention_mask)`` with the image placeholders replaced by T_prime.

        Layout: ``[text before image] + T_prime (K rows, given order) + [text after image]``,
        so the sequence length is ``L - n_image_tokens + K``.  T_prime is moved to the
        language model's device and dtype.
        """
        p = self._resolve(prepared)
        T_prime = self._check_tokens(T_prime).detach().to(self.device, self.dtype)
        emb = self._embed(p.input_ids)                        # (1, L, d)
        s, n = p.image_start, p.n_image_tokens
        embeds = torch.cat([emb[:, :s], T_prime[None], emb[:, s + n:]], dim=1)
        am = p.attention_mask
        ones = torch.ones((1, T_prime.shape[0]), dtype=am.dtype, device=am.device)
        mask = torch.cat([am[:, :s], ones, am[:, s + n:]], dim=1)
        return embeds, mask

    @torch.no_grad()
    def generate_from_tokens(self, T_prime: Tensor,
                             prepared: Optional[PreparedInput] = None) -> GenerationResult:
        """Generate the answer from ``inputs_embeds`` built with ``T_prime`` as visual tokens.

        ``T_prime`` is ``(K, 4096)`` (or ``(1, K, 4096)``); pass the unmodified ``T`` (K = 576)
        to reproduce the baseline.  ``prepared`` defaults to the last prepared prompt.
        Uses the language model alone — the vision tower and projector are not run.
        """
        embeds, mask = self.build_inputs_embeds(T_prime, prepared)
        # Same generation config as the outer model's generate (eos / pad ids), not the
        # inner language model's own defaults.
        gen_cfg = copy.deepcopy(self.model.generation_config)
        out = self.language_model.generate(inputs_embeds=embeds, attention_mask=mask,
                                           generation_config=gen_cfg, **self.generation)
        ids = out[0]                      # generate(inputs_embeds=...) returns new tokens only
        return GenerationResult(token_ids=ids.cpu(), text=self._decode(ids))
