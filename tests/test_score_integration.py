"""
Tests for src/score_integration.py (runner features -> ScoreEngine).

* Tiny random LLaVA + the real LlavaRunner (CPU, bf16, optional CUDA): feature shapes, score
  shapes, finite values, device/dtype handling, one vision pass, runner usable afterwards.
* The 10k mlp3_paper config guard and the real 10k checkpoint (skipped if absent), with an
  injected stand-in CLIP scorer so no CLIP weights are loaded; a real CLIP-on-CPU test is
  skipped unless its weights are in the HF cache.

Nothing is trained and nothing is written.
"""

import sys
from pathlib import Path

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.llava_runner import LlavaRunner, VisualFeatures  # noqa: E402
from src.loss_estimator import LossEstimator, NormStats, ReconstructionNet  # noqa: E402
from src.relevance_scorer import CLIPRelevanceScorer  # noqa: E402
from src.score_engine import PatchScores, ScoreEngine  # noqa: E402
from src.score_integration import (DEFAULT_CONFIG, DEFAULT_RUN_NAME, RunnerScorer,  # noqa: E402
                                   ScoredImage)
from _tiny_llava import N_PATCHES, tiny_inputs, tiny_llava  # noqa: E402

DV, DT, D = 32, 48, 16            # tiny LLaVA: vision width, LLM width; CLIP joint dim (stand-in)
GEN = {"max_new_tokens": 4, "do_sample": False}


class _Text:
    """Deterministic fake CLIP text encoder that counts its calls."""
    def __init__(self):
        self.calls = []

    def __call__(self, question):
        self.calls.append(question)
        g = torch.Generator().manual_seed(sum(map(ord, question)))
        return torch.randn(D, generator=g)


def _scorer(width=DV, text=None):
    torch.manual_seed(1)
    ln = torch.nn.LayerNorm(width)
    return CLIPRelevanceScorer.from_components(ln, torch.randn(width, D), encode_text=text or _Text())


def _engine(text=None, dtype=torch.float32):
    torch.manual_seed(0)
    net = ReconstructionNet(d_in=DT, d_out=DV, hidden_dim=8, depth="mlp2", dropout=0.1).to(dtype).eval()
    g = torch.Generator().manual_seed(5)
    ns = NormStats(E_mean=torch.randn(DV, generator=g), E_std=torch.rand(DV, generator=g) + 0.5,
                   T_mean=torch.randn(DT, generator=g), T_std=torch.rand(DT, generator=g) + 0.5,
                   L_p5=0.4, L_p95=2.5)
    return ScoreEngine(LossEstimator(net, ns), _scorer(text=text))


def _runner(model=None):
    r = LlavaRunner(model if model is not None else tiny_llava(), processor=None, generation=GEN)
    ids, px = tiny_inputs()
    r.prepare_tensors(ids, torch.ones_like(ids), px)
    return r


class _Proc:
    """Stands in for the processor: the tiny prompt + image."""
    def __call__(self, images, text, return_tensors):
        from transformers import BatchFeature
        ids, px = tiny_inputs()
        return BatchFeature({"input_ids": ids, "attention_mask": torch.ones_like(ids), "pixel_values": px})

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(int(i)) for i in ids)


def _scorer_obj(text=None, model=None, dtype=torch.float32):
    r = LlavaRunner(model if model is not None else tiny_llava(), _Proc(), generation=GEN)
    return RunnerScorer(r, _engine(text, dtype)), r


# ---------------------------------------------------------------- shapes / finiteness

def test_feature_and_score_shapes_and_finite():
    rs, _ = _scorer_obj()
    out = rs.score(image=object(), question="What colour is it?")
    assert isinstance(out, ScoredImage) and isinstance(out.scores, PatchScores)
    assert out.E.shape == (N_PATCHES, DV) and out.T.shape == (N_PATCHES, DT) and out.X.shape == (N_PATCHES, DV)
    s = out.scores
    for name in ("L", "R", "L_bar", "R_bar", "S"):
        t = getattr(s, name)
        assert t.shape == (N_PATCHES,) and t.dtype == torch.float32 and t.device.type == "cpu", name
        assert torch.isfinite(t).all(), name
    assert (s.R.abs() <= 1 + 1e-5).all()
    for t in (s.L_bar, s.R_bar, s.S):
        assert (t >= 0).all() and (t <= 1 + 1e-6).all()


def test_scores_use_the_runner_features_and_the_actual_question():
    text = _Text()
    rs, runner = _scorer_obj(text)
    out = rs.score(object(), "What colour is it?")
    assert text.calls == ["What colour is it?"]                      # the real question reached CLIP
    ref = runner.extract_features()                                  # same image, same prompt
    for a, b in ((out.E, ref.E), (out.T, ref.T), (out.X, ref.X)):
        assert torch.equal(a, b)
    again = rs.engine.score(ref.E, ref.T, ref.X, "What colour is it?")
    for name in ("L", "R", "L_bar", "R_bar", "S"):
        assert torch.equal(getattr(out.scores, name), getattr(again, name))
    other = rs.score(object(), "How many are there?")                # question changes R, not L
    assert torch.equal(other.scores.L, out.scores.L)
    assert not torch.equal(other.scores.R, out.scores.R)


def test_one_vision_pass_per_score_and_runner_still_usable():
    rs, runner = _scorer_obj()
    calls = []
    runner.model.vision_tower.register_forward_hook(lambda *a: calls.append(1))
    out = rs.score(object(), "q")
    assert len(calls) == 1                                           # E, T, X from one pass
    res = runner.generate_from_tokens(out.T[::2])                    # prompt kept for the next stage
    assert 0 < res.token_ids.numel() <= GEN["max_new_tokens"]


# ---------------------------------------------------------------- device / dtype

def test_bf16_model_and_features_give_float32_cpu_scores():
    model = tiny_llava().to(torch.bfloat16)
    rs, _ = _scorer_obj(model=model)
    out = rs.score(object(), "q")
    assert out.T.dtype == torch.bfloat16 and out.T.device.type == "cpu"
    assert out.scores.S.dtype == torch.float32 and torch.isfinite(out.scores.S).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_model_and_cuda_g_phi_with_cpu_clip():
    runner = LlavaRunner(tiny_llava().half().cuda(), _Proc(), generation=GEN)
    eng = _engine()
    eng.loss_estimator.recon_net.cuda()
    eng.loss_estimator._device = torch.device("cuda")               # g_phi on the GPU
    rs = RunnerScorer(runner, eng)
    out = rs.score(object(), "q")
    assert out.E.device.type == "cpu" and out.E.dtype == torch.float16
    for t in (out.scores.L, out.scores.R, out.scores.S):
        assert t.device.type == "cpu" and t.dtype == torch.float32 and torch.isfinite(t).all()
    assert eng.relevance_scorer._device.type == "cpu"               # CLIP stays on the CPU


# ---------------------------------------------------------------- validation

def test_constructor_and_input_validation():
    runner = _runner()
    with pytest.raises(TypeError, match="prepare"):
        RunnerScorer(object(), _engine())
    with pytest.raises(TypeError, match="ScoreEngine"):
        RunnerScorer(runner, object())
    rs, _ = _scorer_obj()
    with pytest.raises(TypeError, match="question must be a str"):
        rs.score(object(), None)


def test_patch_count_mismatch_is_refused():
    class Short:
        image_seq_length = 576                                       # LLaVA-1.5 expects 576 patches
        def prepare(self, image, question): return None
        def extract_features(self, prepared):
            g = torch.Generator().manual_seed(0)
            return VisualFeatures(E=torch.randn(10, DV, generator=g), T=torch.randn(10, DT, generator=g),
                                  X=torch.randn(10, DV, generator=g))
    with pytest.raises(ValueError, match="expected 576 patches"):
        RunnerScorer(Short(), _engine()).score(object(), "q")


# ---------------------------------------------------------------- 10k mlp3_paper checkpoint

def test_default_config_is_the_10k_mlp3_paper_run(tmp_path):
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf8"))
    assert cfg["training"]["run_name"] == DEFAULT_RUN_NAME == "recon_paper_10k_mlp3_paper"
    assert cfg["loss"]["reconstructor"] == "mlp3_paper" and cfg["loss"]["expected_params"] == 27282432
    bad = tmp_path / "x.yaml"                                        # any other run is refused up front
    cfg["training"]["run_name"] = "recon_pilot"
    bad.write_text(yaml.safe_dump(cfg), encoding="utf8")
    with pytest.raises(ValueError, match="not the 10k mlp3_paper config"):
        RunnerScorer.from_default_config(_runner(), config_path=str(bad))
    cfg["training"]["run_name"], cfg["loss"]["reconstructor"] = DEFAULT_RUN_NAME, "mlp3_small"
    bad.write_text(yaml.safe_dump(cfg), encoding="utf8")
    with pytest.raises(ValueError, match="not the 10k mlp3_paper config"):
        RunnerScorer.from_default_config(_runner(), config_path=str(bad))


CK = ROOT / "checkpoints" / DEFAULT_RUN_NAME
CACHE0 = ROOT / "data" / "cache" / "coco_train" / "features_000000.pt"
_have_10k = (CK / "best.pt").exists() and (CK / "norm_stats.pt").exists() and CACHE0.exists()


class _CachedRunner:
    """Duck-typed runner that returns the cached E, T (and X = E) of COCO image 0."""
    image_seq_length = 576

    def prepare(self, image, question):
        return None

    def extract_features(self, prepared):
        d = torch.load(CACHE0, map_location="cpu", weights_only=True)
        return VisualFeatures(E=d["E"], T=d["T"], X=d["E"])


@pytest.mark.skipif(not _have_10k, reason="needs the 10k mlp3_paper checkpoint and cached image 0")
def test_real_10k_checkpoint_scores_576_patches_without_writing():
    before = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in CK.iterdir()}
    ln = torch.nn.LayerNorm(1024)
    clip_standin = CLIPRelevanceScorer.from_components(ln, torch.randn(1024, 768),
                                                       encode_text=lambda q: torch.randn(768))
    rs = RunnerScorer.from_default_config(_CachedRunner(), device="cpu", relevance_scorer=clip_standin)
    est = rs.engine.loss_estimator
    assert est.recon_net.param_count() == 27282432                   # the 10k mlp3_paper network
    ns = est.norm_stats
    assert ns.meta is not None and abs(ns.L_p5 - 0.0316816121339798) < 1e-9
    out = rs.score(None, "What is in the image?")
    assert out.E.shape == (576, 1024) and out.T.shape == (576, 4096) and out.X.shape == (576, 1024)
    for name in ("L", "R", "L_bar", "R_bar", "S"):
        t = getattr(out.scores, name)
        assert t.shape == (576,) and t.dtype == torch.float32 and torch.isfinite(t).all(), name
    assert 0.0 < float(out.scores.L.mean()) < 1.0
    assert {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in CK.iterdir()} == before   # read-only


HF = Path.home() / ".cache" / "huggingface" / "hub" / "models--timm--vit_large_patch14_clip_336.openai"


@pytest.mark.skipif(not (_have_10k and HF.exists()), reason="needs the 10k checkpoint and cached CLIP weights")
def test_real_clip_scorer_stays_on_cpu():
    rs = RunnerScorer.from_default_config(_CachedRunner(), device="cpu")          # clip_device defaults to cpu
    clip = rs.engine.relevance_scorer
    assert clip._device.type == "cpu" and clip.width == 1024 and clip.embed_dim == 768
    out = rs.score(None, "What is in the image?")
    assert torch.isfinite(out.scores.S).all() and out.scores.R.shape == (576,)
