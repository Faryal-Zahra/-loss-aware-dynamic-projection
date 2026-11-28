"""
The OpenAI CLIP weights were trained with QuickGELU.  ``ViT-L-14-336`` (plain) builds the
tower with GELU (open_clip only warns: "QuickGELU mismatch"); ``ViT-L-14-336-quickgelu`` is the
matching architecture.  These tests pin that the relevance scorer uses the latter, loads without
the warning, refuses a mismatched model and gives the same text embedding as an independently
built QuickGELU reference.  The real-weights tests are skipped without the cached CLIP weights.
"""

import sys
import warnings
from pathlib import Path

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.relevance_scorer import CLIPRelevanceScorer  # noqa: E402

NAME = "ViT-L-14-336-quickgelu"
HF = Path.home() / ".cache" / "huggingface" / "hub" / "models--timm--vit_large_patch14_clip_336.openai"
needs_clip = pytest.mark.skipif(not HF.exists(), reason="needs the cached OpenAI CLIP ViT-L-14-336 weights")
QUESTIONS = ["What is in the image?", "What kind of spice is this?", "Is the light on?"]


@pytest.mark.parametrize("cfg", ["base_llava_vizwiz", "paper_10k_mlp3_paper", "pilot_mlp3_small"])
def test_configs_name_the_quickgelu_architecture(cfg):
    c = yaml.safe_load((ROOT / "configs" / f"{cfg}.yaml").read_text(encoding="utf8"))
    assert c["clip"]["name"] == NAME and c["clip"]["pretrained"] == "openai"


def test_defaults_name_the_quickgelu_architecture():
    import inspect
    assert inspect.signature(CLIPRelevanceScorer.__init__).parameters["clip_model_name"].default == NAME
    assert NAME in (ROOT / "src" / "score_engine.py").read_text(encoding="utf8")


@needs_clip
def test_loads_quickgelu_without_the_mismatch_warning():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sc = CLIPRelevanceScorer(device="cpu")
    assert not [x for x in w if "QuickGELU" in str(x.message)]
    assert type(sc._model.transformer.resblocks[0].mlp.gelu).__name__ == "QuickGELU"
    assert sc._device.type == "cpu" and sc.width == 1024 and sc.embed_dim == 768


@needs_clip
@pytest.mark.filterwarnings("ignore:QuickGELU mismatch:UserWarning")   # open_clip warns, then we refuse
def test_plain_name_with_openai_weights_is_refused():
    with pytest.raises(RuntimeError, match="QuickGELU"):
        CLIPRelevanceScorer(clip_model_name="ViT-L-14-336", pretrained="openai", device="cpu")


@needs_clip
def test_text_embeddings_equal_an_independent_quickgelu_reference():
    import open_clip
    # reference built a different way: plain architecture name with the activation forced
    ref, _, _ = open_clip.create_model_and_transforms("ViT-L-14-336", pretrained="openai", device="cpu",
                                                      force_quick_gelu=True)
    ref.eval()
    tok = open_clip.get_tokenizer("ViT-L-14-336")
    sc = CLIPRelevanceScorer(device="cpu")
    with torch.no_grad():
        want = torch.nn.functional.normalize(ref.encode_text(tok(QUESTIONS)).float(), dim=-1)
    got = torch.stack([sc.encode_question(q).float() for q in QUESTIONS])
    assert torch.allclose(got, want, atol=1e-6)
    assert torch.all((got * want).sum(-1) > 1 - 1e-6)
    # and the visual readout weights are the same tensors' values
    assert torch.equal(sc._visual_proj, ref.visual.proj) and torch.equal(sc._ln_post.weight, ref.visual.ln_post.weight)
