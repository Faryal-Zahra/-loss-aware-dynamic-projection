"""
Tests for src/score_engine.py (CPU, tiny components; nothing outside tmp_path is written).

ScoreEngine only composes LossEstimator, CLIPRelevanceScorer, Normaliser and
PriorityModule, so most tests compare it with a hand-wired call of those modules.
Real-weights checks are skipped if the cache / checkpoints are absent.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import src  # noqa: E402
from src.config_paths import default_checkpoint_paths  # noqa: E402
from src.loss_estimator import (LossEstimator, NormStats, ReconstructionNet,  # noqa: E402
                                load_loss_estimator, norm_stats_meta)
from src.normaliser import Normaliser  # noqa: E402
from src.priority_module import PriorityModule  # noqa: E402
from src.relevance_scorer import CLIPRelevanceScorer  # noqa: E402
from src.score_engine import PatchScores, ScoreEngine  # noqa: E402

N, DV, DT, W, D = 24, 8, 12, 10, 6          # patches, E dim, T dim, X width, CLIP joint dim


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _net(seed=0):
    torch.manual_seed(seed)
    return ReconstructionNet(d_in=DT, d_out=DV, hidden_dim=6, depth="mlp2", dropout=0.1)


def _stats(net=None, p5=0.4, p95=2.5, with_meta=False):
    g = torch.Generator().manual_seed(5)
    return NormStats(E_mean=torch.randn(DV, generator=g), E_std=torch.rand(DV, generator=g) + 0.5,
                     T_mean=torch.randn(DT, generator=g), T_std=torch.rand(DT, generator=g) + 0.5,
                     L_p5=p5, L_p95=p95, meta=norm_stats_meta(net) if with_meta else None)


class _Text:
    """Deterministic fake CLIP text encoder that counts its calls."""
    def __init__(self):
        self.calls = 0

    def __call__(self, question):
        self.calls += 1
        g = torch.Generator().manual_seed(sum(map(ord, question)))
        return torch.randn(D, generator=g)


def _scorer(text=None):
    torch.manual_seed(1)
    ln = torch.nn.LayerNorm(W)
    with torch.no_grad():
        ln.weight.uniform_(0.5, 1.5)
        ln.bias.normal_(0, 0.1)
    return CLIPRelevanceScorer.from_components(ln, torch.randn(W, D), encode_text=text or _Text())


def _inputs(seed=3, n=N):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(n, DV, generator=g), torch.randn(n, DT, generator=g), torch.randn(n, W, generator=g))


def _engine(priority=None, loss_norm="robust", relevance_norm="minmax", text=None, **stats_kw):
    net = _net()
    est = LossEstimator(net.eval(), _stats(net, **stats_kw))
    return ScoreEngine(est, _scorer(text), Normaliser(), priority, loss_norm=loss_norm,
                       relevance_norm=relevance_norm)


# ---------------------------------------------------------------------------
# composition
# ---------------------------------------------------------------------------

class TestComposition:
    def test_shapes_ranges_and_types(self):
        E, T, X = _inputs()
        s = _engine().score(E, T, X, "what is this?")
        assert isinstance(s, PatchScores)
        for t in (s.L, s.R, s.L_bar, s.R_bar, s.S):
            assert t.shape == (N,) and t.dtype == torch.float32 and t.device.type == "cpu"
            assert torch.isfinite(t).all()
        assert (s.R >= -1 - 1e-6).all() and (s.R <= 1 + 1e-6).all()
        for t in (s.L_bar, s.R_bar, s.S):
            assert (t >= 0).all() and (t <= 1 + 1e-6).all()

    @pytest.mark.parametrize("loss_norm,relevance_norm", [("robust", "minmax"), ("per_image", "rank")])
    def test_equals_hand_wired_modules(self, loss_norm, relevance_norm):
        E, T, X = _inputs()
        eng = _engine(PriorityModule("additive", 0.3, 0.7), loss_norm, relevance_norm)
        s = eng.score(E, T, X, "a question")
        # the same four modules, called directly
        L = eng.loss_estimator.compute(E, T).cpu()
        L_bar = Normaliser().normalise_loss(L, eng.loss_estimator.norm_stats, mode=loss_norm)
        R = eng.relevance_scorer.compute(X, eng.relevance_scorer.encode_question("a question")).cpu()
        R_bar = Normaliser().normalise_relevance(R, mode=relevance_norm)
        S = PriorityModule("additive", 0.3, 0.7).forward(L_bar, R_bar)
        for got, want in ((s.L, L), (s.R, R), (s.L_bar, L_bar), (s.R_bar, R_bar), (s.S, S)):
            assert torch.allclose(got, want, atol=1e-6)

    def test_relevance_uses_X_and_loss_uses_E_T(self):
        E, T, X = _inputs()
        eng = _engine()
        base = eng.score(E, T, X, "q")
        other_E = eng.score(E + 1.0, T, X, "q")            # E changes: loss only
        assert not torch.allclose(base.L, other_E.L) and torch.allclose(base.R, other_E.R)
        # (a constant shift would be removed by ln_post, so perturb with noise)
        other_X = eng.score(E, T, X + torch.randn_like(X), "q")   # X changes: relevance only
        assert not torch.allclose(base.R, other_X.R) and torch.allclose(base.L, other_X.L)

    def test_priority_ablations_and_multiplicative(self):
        E, T, X = _inputs()
        loss_only = _engine(PriorityModule("additive", 1.0, 0.0)).score(E, T, X, "q")
        rel_only = _engine(PriorityModule("additive", 0.0, 1.0)).score(E, T, X, "q")
        mult = _engine(PriorityModule("multiplicative")).score(E, T, X, "q")
        assert torch.allclose(loss_only.S, loss_only.L_bar)
        assert torch.allclose(rel_only.S, rel_only.R_bar)
        assert torch.allclose(mult.S, mult.L_bar * mult.R_bar)

    def test_fp16_inputs_are_accepted(self):
        E, T, X = (t.half() for t in _inputs())
        s = _engine().score(E, T, X, "q")
        assert s.S.dtype == torch.float32 and torch.isfinite(s.S).all()

    def test_precomputed_question_embedding_skips_the_text_encoder(self):
        text = _Text()
        eng = _engine(text=text)
        E, T, X = _inputs()
        q = eng.relevance_scorer.encode_question("q")
        calls = text.calls
        a = eng.score(E, T, X, "ignored", q_clip=q)
        assert text.calls == calls
        assert torch.allclose(a.S, eng.score(E, T, X, "q").S)

    def test_meta_reports_clipping(self):
        E, T, X = _inputs()
        m = _engine(p5=0.0, p95=1e6).score(E, T, X, "q").meta        # nothing at either end (L > 0)
        assert m["frac_L_at_or_below_p5"] == 0.0 and m["frac_L_at_or_above_p95"] == 0.0
        m = _engine(p5=1e6, p95=2e6).score(E, T, X, "q").meta        # everything below p5
        assert m["frac_L_at_or_below_p5"] == 1.0
        m = _engine(loss_norm="per_image").score(E, T, X, "q").meta
        assert m["L_p5"] is None and m["frac_L_at_or_above_p95"] is None


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------

class TestValidation:
    def test_bad_shapes_and_question(self):
        E, T, X = _inputs()
        eng = _engine()
        with pytest.raises(ValueError, match="2-D"):
            eng.score(E[None], T, X, "q")
        with pytest.raises(ValueError, match="same number of patches"):
            eng.score(E, T, X[:-1], "q")
        with pytest.raises(TypeError, match="question"):
            eng.score(E, T, X, None)

    def test_unknown_norm_modes_fail_at_construction(self):
        with pytest.raises(ValueError, match="mode"):
            _engine(loss_norm="zscore")
        with pytest.raises(ValueError, match="mode"):
            _engine(relevance_norm="softmax")


# ---------------------------------------------------------------------------
# from_config
# ---------------------------------------------------------------------------

def _project(tmp_path, with_meta=True, **loss_extra):
    """A tiny project: <root>/configs/x.yaml and <root>/checkpoints/run/{best,norm_stats}.pt."""
    root = tmp_path / "proj"
    (root / "configs").mkdir(parents=True)
    run = root / "checkpoints" / "run"
    run.mkdir(parents=True)
    net = _net()
    torch.save(net.state_dict(), run / "best.pt")
    _stats(net, with_meta=with_meta).save(str(run / "norm_stats.pt"))
    cfg = {"model": {"device": "cpu"},
           "loss": {"reconstructor": "mlp2", "hidden_dim": 6, "dropout": 0.1, "distance": "mse",
                    "norm": "robust", **loss_extra},
           "relevance": {"scorer": "clip_cosine", "norm": "minmax", "centring": False},
           "priority": {"mode": "additive", "alpha": 0.5, "beta": 0.5},
           "training": {"run_name": "run"}, "checkpoints_dir": "checkpoints"}
    path = root / "configs" / "x.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return root, cfg, str(path)


class TestFromConfig:
    def test_builds_and_matches_a_hand_built_engine(self, tmp_path):
        _, cfg, path = _project(tmp_path)
        eng = ScoreEngine.from_config(cfg, path, relevance_scorer=_scorer())
        E, T, X = _inputs()
        got = eng.score(E, T, X, "q")
        want = _engine(p5=0.4, p95=2.5).score(E, T, X, "q")
        assert torch.allclose(got.S, want.S, atol=1e-6) and torch.allclose(got.L, want.L, atol=1e-6)
        assert eng.priority.alpha == 0.5 and eng.loss_norm == "robust" and eng.relevance_norm == "minmax"

    def test_default_checkpoint_paths(self, tmp_path):
        root, cfg, _ = _project(tmp_path)
        best, stats = default_checkpoint_paths(cfg, root)
        assert best == str(root / "checkpoints" / "run" / "best.pt")
        assert stats == str(root / "checkpoints" / "run" / "norm_stats.pt")

    def test_explicit_checkpoint_paths_override(self, tmp_path):
        root, cfg, path = _project(tmp_path)
        cfg = {**cfg, "training": {"run_name": "does_not_exist"}}
        run = root / "checkpoints" / "run"
        eng = ScoreEngine.from_config(cfg, path, recon_checkpoint=str(run / "best.pt"),
                                      norm_stats=str(run / "norm_stats.pt"), relevance_scorer=_scorer())
        assert eng.loss_estimator.norm_stats.L_p95 == 2.5

    def test_norm_stats_of_another_network_are_refused(self, tmp_path):
        root, cfg, path = _project(tmp_path)
        other = _net(seed=99)
        _stats(other, with_meta=True).save(str(root / "checkpoints" / "run" / "norm_stats.pt"))
        with pytest.raises(ValueError, match="does not belong"):
            ScoreEngine.from_config(cfg, path, relevance_scorer=_scorer())

    def test_calibration_replaces_only_the_robust_range(self, tmp_path):
        root, cfg, path = _project(tmp_path)
        (root / "cal.json").write_text(json.dumps({"L_p5": 0.1, "L_p95": 10.0, "source": "test"}))
        cfg = {**cfg, "loss": {**cfg["loss"], "norm_calibration": "cal.json"}}      # relative to the root
        plain = ScoreEngine.from_config(cfg | {"loss": {k: v for k, v in cfg["loss"].items()
                                                        if k != "norm_calibration"}}, path,
                                        relevance_scorer=_scorer())
        cal = ScoreEngine.from_config(cfg, path, relevance_scorer=_scorer())
        E, T, X = _inputs()
        a, b = plain.score(E, T, X, "q"), cal.score(E, T, X, "q")
        assert cal.loss_estimator.norm_stats.L_p95 == 10.0
        assert torch.allclose(a.L, b.L) and not torch.allclose(a.L_bar, b.L_bar)

    @pytest.mark.parametrize("change,err", [({"scorer": "llm_dot"}, "llm_dot"), ({"centring": True}, "centring")])
    def test_unsupported_relevance_settings_are_rejected(self, tmp_path, change, err):
        _, cfg, path = _project(tmp_path)
        cfg = {**cfg, "relevance": {**cfg["relevance"], **change}}
        with pytest.raises(NotImplementedError, match=err):
            ScoreEngine.from_config(cfg, path, relevance_scorer=_scorer())


# ---------------------------------------------------------------------------
# refactors that came with the engine
# ---------------------------------------------------------------------------

class TestBackwardCompatibility:
    def test_package_imports_are_lazy_and_complete(self):
        assert src.ScoreEngine is ScoreEngine and src.PatchScores is PatchScores
        assert src.NormStats is NormStats
        assert "ScoreEngine" in dir(src)
        with pytest.raises(AttributeError):
            src.does_not_exist  # noqa: B018

    def test_run_diagnostic_still_exposes_load_loss_estimator(self):
        spec = importlib.util.spec_from_file_location("run_diagnostic_t", ROOT / "scripts" / "run_diagnostic.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        # same function (moved, not copied), imported through the script's top-level module path
        assert mod.load_loss_estimator.__name__ == "load_loss_estimator"
        assert mod.load_loss_estimator.__code__.co_filename == load_loss_estimator.__code__.co_filename
        assert mod.load_loss_estimator.__module__ == "loss_estimator"

    def test_load_loss_estimator_returns_a_working_estimator(self, tmp_path):
        root, cfg, _ = _project(tmp_path)
        run = root / "checkpoints" / "run"
        est = load_loss_estimator(str(run / "best.pt"), str(run / "norm_stats.pt"), cfg, "cpu")
        E, T, _ = _inputs()
        assert est.compute(E, T).shape == (N,)


# ---------------------------------------------------------------------------
# real weights (skipped when the cache / checkpoint are absent)
# ---------------------------------------------------------------------------

def test_pilot_mean_patch_loss_matches_the_audit_value():
    feat = ROOT / "data" / "cache" / "coco_train" / "features_000000.pt"
    ck = ROOT / "checkpoints" / "recon_pilot"
    if not (feat.exists() and (ck / "best.pt").exists() and (ck / "norm_stats.pt").exists()):
        pytest.skip("cached image 0 or the pilot checkpoint is not present")
    d = torch.load(feat, weights_only=True)
    cfg = {"loss": {"reconstructor": "mlp3_small", "hidden_dim": 2048, "dropout": 0.1, "distance": "mse"}}
    est = load_loss_estimator(str(ck / "best.pt"), str(ck / "norm_stats.pt"), cfg, "cpu")
    eng = ScoreEngine(est, _scorer())
    s = eng.score(d["E"], d["T"], torch.randn(d["E"].shape[0], W), "What is in the image?")
    assert abs(float(s.L.mean()) - 0.0849) < 2e-3          # docs/AUDIT_full_codebase.md, finding C1


# ===========================================================================
# Stage 1: validation and an independent mathematical reference
# ===========================================================================

def _engine_with(ns=None, distance="mse", loss_norm="robust", relevance_norm="minmax", priority=None,
                 scorer=None):
    net = _net()
    est = LossEstimator(net.eval(), ns if ns is not None else _stats(net), distance=distance)
    return ScoreEngine(est, scorer or _scorer(), Normaliser(), priority, loss_norm=loss_norm,
                       relevance_norm=relevance_norm)


def _replace(ns, **kw):
    d = dict(E_mean=ns.E_mean, E_std=ns.E_std, T_mean=ns.T_mean, T_std=ns.T_std, L_p5=ns.L_p5, L_p95=ns.L_p95)
    d.update(kw)
    return NormStats(**d)


class TestIndependentReference:
    """Every formula recomputed with plain tensor arithmetic: no LossEstimator, Normaliser,
    PriorityModule or CLIPRelevanceScorer is used for the expected values."""

    @staticmethod
    def _fixture(seed=11, n=30):
        g = torch.Generator().manual_seed(seed)
        net = ReconstructionNet(d_in=DT, d_out=DV, depth="mlp1").eval()        # one Linear: y = x W^T + b
        with torch.no_grad():
            net.net[0].weight.copy_(torch.randn(DV, DT, generator=g) * 0.3)
            net.net[0].bias.copy_(torch.randn(DV, generator=g) * 0.1)
        ns = NormStats(E_mean=torch.randn(DV, generator=g), E_std=torch.rand(DV, generator=g) + 0.5,
                       T_mean=torch.randn(DT, generator=g), T_std=torch.rand(DT, generator=g) + 0.5,
                       L_p5=0.5, L_p95=3.0)
        ln = torch.nn.LayerNorm(W)
        with torch.no_grad():
            ln.weight.copy_(torch.rand(W, generator=g) + 0.5)
            ln.bias.copy_(torch.randn(W, generator=g) * 0.2)
        proj = torch.randn(W, D, generator=g)
        q_raw = torch.randn(D, generator=g)
        E, T, X = (torch.randn(n, DV, generator=g) * 2, torch.randn(n, DT, generator=g) * 2,
                   torch.randn(n, W, generator=g))
        return net, ns, ln, proj, q_raw, E, T, X

    @staticmethod
    def _reference(net, ns, ln, proj, q_raw, E, T, X, loss_norm, relevance_norm, mode, alpha, beta):
        d = torch.float64
        E, T, X = E.to(d), T.to(d), X.to(d)
        w, b = net.net[0].weight.detach().to(d), net.net[0].bias.detach().to(d)
        # loss: standardise, linear g_phi, mean squared error over the E dimensions
        Es = (E - ns.E_mean.to(d)) / (ns.E_std.to(d) + 1e-8)
        Ts = (T - ns.T_mean.to(d)) / (ns.T_std.to(d) + 1e-8)
        L = ((Es - (Ts @ w.T + b)) ** 2).mean(dim=1)
        if loss_norm == "robust":
            Lb = ((L - ns.L_p5) / (ns.L_p95 - ns.L_p5 + 1e-8)).clamp(0, 1)
        else:
            Lb = (L - L.min()) / (L.max() - L.min() + 1e-8)
        # relevance: LayerNorm by hand, projection, cosine with the question
        mu, var = X.mean(1, keepdim=True), X.var(1, unbiased=False, keepdim=True)
        Z = (X - mu) / torch.sqrt(var + ln.eps) * ln.weight.detach().to(d) + ln.bias.detach().to(d)
        P = Z @ proj.to(d)
        R = (P / P.norm(dim=1, keepdim=True)) @ (q_raw.to(d) / q_raw.to(d).norm())
        if relevance_norm == "minmax":
            Rb = (R - R.min()) / (R.max() - R.min() + 1e-8)
        else:                                       # rank 0..N-1 over distinct values, scaled to [0, 1]
            Rb = torch.stack([(R < r).sum() for r in R]).to(d) / (len(R) - 1)
        S = alpha * Lb + beta * Rb if mode == "additive" else Lb * Rb
        return L, R, Lb, Rb, S

    @pytest.mark.parametrize("loss_norm,relevance_norm", [("robust", "minmax"), ("per_image", "rank")])
    @pytest.mark.parametrize("mode,alpha,beta", [("additive", 0.5, 0.5), ("additive", 0.2, 0.8),
                                                 ("multiplicative", 0.5, 0.5)])
    def test_engine_matches_plain_arithmetic(self, loss_norm, relevance_norm, mode, alpha, beta):
        net, ns, ln, proj, q_raw, E, T, X = self._fixture()
        scorer = CLIPRelevanceScorer.from_components(ln, proj, encode_text=lambda q: q_raw)
        eng = ScoreEngine(LossEstimator(net, ns), scorer, Normaliser(), PriorityModule(mode, alpha, beta),
                          loss_norm=loss_norm, relevance_norm=relevance_norm)
        got = eng.score(E, T, X, "any question")
        ref = self._reference(net, ns, ln, proj, q_raw, E, T, X, loss_norm, relevance_norm, mode, alpha, beta)
        for name, a, b in zip(("L", "R", "L_bar", "R_bar", "S"), (got.L, got.R, got.L_bar, got.R_bar, got.S), ref):
            assert torch.allclose(a.double(), b, atol=2e-5, rtol=1e-4), name

    def test_hand_computed_golden_values(self):
        """Two patches whose every number can be derived by hand.

        g_phi = 0, so L = mean(E^2) = [(1+4)/2, (9+0)/2] = [2.5, 4.5]; p5, p95 = 2, 6
        -> L_bar = [0.5/4, 2.5/4] = [0.125, 0.625].  LayerNorm of [1, 3] / [3, 1] is ~[-1, 1] / [1, -1],
        identity projection, q = [0, 1]: R = [+0.7071, -0.7071] -> min-max R_bar = [1, 0].
        S = 0.5 L_bar + 0.5 R_bar = [0.5625, 0.3125].
        """
        net = ReconstructionNet(d_in=2, d_out=2, depth="mlp1").eval()
        with torch.no_grad():
            net.net[0].weight.zero_(); net.net[0].bias.zero_()
        ns = NormStats(torch.zeros(2), torch.ones(2), torch.zeros(2), torch.ones(2), L_p5=2.0, L_p95=6.0)
        ln = torch.nn.LayerNorm(2)
        scorer = CLIPRelevanceScorer.from_components(ln, torch.eye(2), encode_text=lambda q: torch.tensor([0.0, 1.0]))
        eng = ScoreEngine(LossEstimator(net, ns), scorer)
        s = eng.score(torch.tensor([[1.0, 2.0], [3.0, 0.0]]), torch.zeros(2, 2),
                      torch.tensor([[1.0, 3.0], [3.0, 1.0]]), "q")
        assert torch.allclose(s.L, torch.tensor([2.5, 4.5]), atol=1e-6)
        assert torch.allclose(s.L_bar, torch.tensor([0.125, 0.625]), atol=1e-6)
        assert torch.allclose(s.R, torch.tensor([0.70710678, -0.70710678]), atol=1e-4)
        assert torch.allclose(s.R_bar, torch.tensor([1.0, 0.0]), atol=1e-6)
        assert torch.allclose(s.S, torch.tensor([0.5625, 0.3125]), atol=1e-4)


class TestFiniteValidation:
    @pytest.mark.parametrize("which", ["E", "T", "X"])
    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
    def test_non_finite_inputs_are_rejected_with_a_clear_message(self, which, bad):
        E, T, X = _inputs()
        t = {"E": E, "T": T, "X": X}[which].clone()
        t[2, 1] = bad
        args = {"E": E, "T": T, "X": X, which: t}
        with pytest.raises(ValueError, match=rf"{which} contains 1 non-finite value\(s\)"):
            _engine().score(args["E"], args["T"], args["X"], "q")

    def test_counts_nan_and_inf_separately(self):
        E, T, X = _inputs()
        E[0, 0], E[1, 1] = float("nan"), float("inf")
        with pytest.raises(ValueError, match=r"2 non-finite value\(s\) \(NaN: 1, Inf: 1\)"):
            _engine().score(E, T, X, "q")

    def test_non_finite_question_embedding_is_rejected(self):
        E, T, X = _inputs()
        with pytest.raises(ValueError, match="q_clip"):
            _engine().score(E, T, X, "q", q_clip=torch.full((D,), float("nan")))
        bad_text = lambda q: torch.full((D,), float("inf"))                       # noqa: E731
        eng = _engine(text=bad_text)
        with pytest.raises(ValueError, match="question embedding"):
            eng.score(E, T, X, "q")

    def test_non_finite_computed_scores_are_rejected(self):
        E, T, X = _inputs()
        with pytest.raises(RuntimeError, match="computed loss L"):
            _engine().score(E * 1e30, T, X, "q")            # finite inputs, but (1e30)^2 overflows float32

    def test_non_float_inputs_are_rejected(self):
        E, T, X = _inputs()
        with pytest.raises(TypeError, match="floating-point"):
            _engine().score(E.long(), T, X, "q")
        with pytest.raises(TypeError, match="torch.Tensor"):
            _engine().score(E.numpy(), T, X, "q")


class TestNormStatsValidation:
    @pytest.mark.parametrize("kw,match", [
        ({"L_p5": 2.0, "L_p95": 1.0}, "p95 .* < p5"),
        ({"L_p5": 1.0, "L_p95": 1.0}, "p95 == p5"),
        ({"L_p5": float("nan")}, "finite"),
        ({"L_p95": float("inf")}, "finite"),
        ({"L_p5": -0.5}, "negative"),
    ])
    def test_invalid_robust_range_is_rejected(self, kw, match):
        with pytest.raises(ValueError, match=match):
            _engine_with(_replace(_stats(), **kw))

    @pytest.mark.parametrize("field", ["E_mean", "T_mean", "E_std", "T_std"])
    def test_non_finite_mean_or_std_is_rejected(self, field):
        ns = _stats()
        t = getattr(ns, field).clone()
        t[0] = float("nan")
        with pytest.raises(ValueError, match=f"NormStats.{field}"):
            _engine_with(_replace(ns, **{field: t}))

    @pytest.mark.parametrize("field", ["E_std", "T_std"])
    @pytest.mark.parametrize("value", [0.0, -1.0])
    def test_non_positive_std_is_rejected(self, field, value):
        ns = _stats()
        t = getattr(ns, field).clone()
        t[1] = value
        with pytest.raises(ValueError, match="strictly positive"):
            _engine_with(_replace(ns, **{field: t}))

    def test_shape_problems_are_rejected(self):
        ns = _stats()
        with pytest.raises(ValueError, match="1-D"):
            _engine_with(_replace(ns, E_mean=ns.E_mean[None]))
        with pytest.raises(ValueError, match="shapes differ"):
            _engine_with(_replace(ns, E_std=ns.E_std[:-1]))

    def test_stats_for_another_network_width_are_rejected(self):
        ns = _stats()
        with pytest.raises(ValueError, match="do not match"):
            _engine_with(_replace(ns, T_mean=torch.zeros(DT + 1), T_std=torch.ones(DT + 1)))

    def test_per_image_mode_does_not_use_p5_p95(self):
        ns = _replace(_stats(), L_p5=5.0, L_p95=1.0)             # inverted, but unused
        E, T, X = _inputs()
        s = _engine_with(ns, loss_norm="per_image").score(E, T, X, "q")
        assert torch.isfinite(s.S).all()
        with pytest.raises(ValueError, match="p95"):
            _engine_with(ns, loss_norm="robust")

    def test_valid_stats_still_pass(self):
        _engine_with(_stats())                                  # p5 = 0.4, p95 = 2.5


class TestDistanceGuard:
    @pytest.mark.parametrize("distance", ["cosine", "norm_relative"])
    def test_non_mse_distance_is_rejected_with_robust_normalisation(self, distance):
        with pytest.raises(ValueError, match="MSE"):
            _engine_with(distance=distance)

    @pytest.mark.parametrize("distance", ["cosine", "norm_relative"])
    def test_non_mse_distance_is_allowed_per_image(self, distance):
        E, T, X = _inputs()
        s = _engine_with(distance=distance, loss_norm="per_image").score(E, T, X, "q")
        assert (s.L_bar >= 0).all() and (s.L_bar <= 1 + 1e-6).all()

    def test_mse_is_accepted(self):
        _engine_with(distance="mse")

    def test_from_config_rejects_non_mse_distance(self, tmp_path):
        _, cfg, path = _project(tmp_path, distance="cosine")
        with pytest.raises(ValueError, match="MSE"):
            ScoreEngine.from_config(cfg, path, relevance_scorer=_scorer())


class TestDimensionValidation:
    def test_feature_dimensions_are_checked_against_g_phi_and_the_scorer(self):
        E, T, X = _inputs()
        eng = _engine()
        with pytest.raises(ValueError, match=rf"E has feature dimension {DV + 1} but .* expect {DV}"):
            eng.score(torch.randn(N, DV + 1), T, X, "q")
        with pytest.raises(ValueError, match=rf"T has feature dimension {DT + 1} but .* expect {DT}"):
            eng.score(E, torch.randn(N, DT + 1), X, "q")
        with pytest.raises(ValueError, match=rf"X has feature dimension {W + 1} but .* expects {W}"):
            eng.score(E, T, torch.randn(N, W + 1), "q")

    def test_zero_patches_are_rejected(self):
        with pytest.raises(ValueError, match="zero patches"):
            _engine().score(torch.zeros(0, DV), torch.zeros(0, DT), torch.zeros(0, W), "q")

    @pytest.mark.parametrize("shape_of", ["E", "T", "X"])
    @pytest.mark.parametrize("make", [lambda t: t[0], lambda t: t[None]])       # 1-D and 3-D
    def test_non_2d_inputs_are_rejected(self, shape_of, make):
        E, T, X = _inputs()
        args = {"E": E, "T": T, "X": X}
        args[shape_of] = make(args[shape_of])
        with pytest.raises(ValueError, match="2-D"):
            _engine().score(args["E"], args["T"], args["X"], "q")

    def test_patch_count_mismatch_is_rejected(self):
        E, T, X = _inputs()
        with pytest.raises(ValueError, match="same number of patches"):
            _engine().score(E, T[:-1], X, "q")


class TestEqualsXIsAllowed:
    """E == X is a valid configuration, not an error: with ``vision_feature_layer = -1`` the projector
    input is the last hidden state (HF CLIPEncoder: ``hidden_states[-1] is last_hidden_state``), so a
    LLaVA-style model configured that way feeds the same tensor to g_phi's target and to the scorer."""

    def test_identical_e_and_x_are_accepted_and_scored_from_x(self):
        torch.manual_seed(2)
        ln = torch.nn.LayerNorm(DV)
        scorer = CLIPRelevanceScorer.from_components(ln, torch.randn(DV, D), encode_text=_Text())
        eng = _engine_with(scorer=scorer)
        E, T, _ = _inputs()
        s = eng.score(E, T, E.clone(), "q")
        want = scorer.compute(E, scorer.encode_question("q")).cpu()
        assert torch.allclose(s.R, want, atol=1e-6) and torch.isfinite(s.S).all()


# ===========================================================================
# code-review fixes
# ===========================================================================

class TestReviewFixes:
    def test_pairing_is_checked_once_by_from_config_and_once_by_a_direct_build(self, tmp_path, monkeypatch):
        import src.loss_estimator as sle
        import src.score_engine as sse
        calls = []
        real = sle.check_norm_stats_pairing

        def counting(*a, **k):
            calls.append(1)
            return real(*a, **k)

        monkeypatch.setattr(sle, "check_norm_stats_pairing", counting)
        monkeypatch.setattr(sse, "check_norm_stats_pairing", counting)
        _, cfg, path = _project(tmp_path)
        ScoreEngine.from_config(cfg, path, relevance_scorer=_scorer())
        assert len(calls) == 1                              # only inside load_loss_estimator
        calls.clear()
        _engine()
        assert len(calls) == 1                              # direct build checks itself

    def test_direct_build_can_require_a_fingerprint(self):
        net = _net()
        est = LossEstimator(net.eval(), _stats(net, with_meta=False))
        ScoreEngine(est, _scorer())                         # legacy stats: warning only
        with pytest.raises(ValueError, match="no fingerprint"):
            ScoreEngine(est, _scorer(), require_fingerprint=True)

    def test_direct_build_rejects_stats_of_other_weights(self):
        net = _net()
        est = LossEstimator(net.eval(), _stats(_net(seed=7), with_meta=True))
        with pytest.raises(ValueError, match="does not belong"):
            ScoreEngine(est, _scorer())

    def test_null_config_values_fall_back_to_the_defaults(self, tmp_path):
        _, cfg, path = _project(tmp_path)
        cfg = {**cfg, "priority": {"mode": None, "alpha": None, "beta": None},
               "relevance": {"scorer": None, "norm": None, "centring": None},
               "loss": {**cfg["loss"], "norm": None, "distance": None}, "model": None, "clip": None}
        eng = ScoreEngine.from_config(cfg, path, relevance_scorer=_scorer())
        assert (eng.priority.mode, eng.priority.alpha, eng.priority.beta) == ("additive", 0.5, 0.5)
        assert eng.loss_norm == "robust" and eng.relevance_norm == "minmax"
        assert eng.loss_estimator.distance == "mse"

    def test_null_training_section_uses_the_default_run_name(self, tmp_path):
        best, stats = default_checkpoint_paths({"training": None}, tmp_path)
        assert best == str(tmp_path / "checkpoints" / "recon" / "best.pt")
        assert stats.endswith(str(Path("recon") / "norm_stats.pt"))

    @pytest.mark.skipif(torch.cuda.is_available(), reason="checks the fallback on a CPU-only machine")
    def test_cuda_requests_fall_back_to_cpu_without_cuda(self, tmp_path):
        from src.score_engine import _resolve_device
        assert _resolve_device("cuda", "x") == "cpu" and _resolve_device("cuda:0", "x") == "cpu"
        assert _resolve_device("cpu", "x") == "cpu"
        _, cfg, path = _project(tmp_path)
        eng = ScoreEngine.from_config(cfg, path, device="cuda", clip_device="cuda", relevance_scorer=_scorer())
        assert next(eng.loss_estimator.recon_net.parameters()).device.type == "cpu"

    def test_q_clip_shape_is_checked(self):
        E, T, X = _inputs()
        eng = _engine()
        with pytest.raises(ValueError, match="q_clip must have shape"):
            eng.score(E, T, X, "q", q_clip=torch.randn(2, D))
        with pytest.raises(ValueError, match="q_clip must have shape"):
            eng.score(E, T, X, "q", q_clip=torch.randn(1, 1, D))
        with pytest.raises(ValueError, match=f"relevance scorer expects {D}"):
            eng.score(E, T, X, "q", q_clip=torch.randn(D + 1))
        q = eng.relevance_scorer.encode_question("q")
        assert torch.allclose(eng.score(E, T, X, "x", q_clip=q[None]).S, eng.score(E, T, X, "q").S)
