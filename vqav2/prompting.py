"""Selectable prompts and a ``LlavaRunner`` that uses one.  ``src.vqa_eval.PROMPT`` (VizWiz) is not touched."""
from __future__ import annotations

from src.llava_runner import LlavaRunner

PROMPTS = {"vqav2_short": "USER: <image>\n{q} Answer the question using a single word or phrase. ASSISTANT:"}


class PromptRunner(LlavaRunner):
    """``LlavaRunner`` whose ``prepare`` builds the prompt from ``self.prompt_name``; everything else is inherited."""

    prompt_name = "vqav2_short"

    def prepare(self, image, question: str):
        if self.processor is None:
            raise RuntimeError("prepare() needs a processor; use prepare_tensors() instead.")
        inp = self.processor(images=image, text=PROMPTS[self.prompt_name].format(q=question), return_tensors="pt")
        return self.prepare_tensors(inp["input_ids"], inp["attention_mask"], inp["pixel_values"])
