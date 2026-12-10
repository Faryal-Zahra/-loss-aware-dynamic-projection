"""
score_engine.py — LADP
======================
The scoring half of the LADP pipeline: per-patch connector loss, question
relevance, their normalisation and the priority score S.

    E (N, dv)  projector input    ─┐
    T (N, dt)  projector output   ─┴─► g_phi ─► L_i ──► Normaliser (robust p5/p95) ─► L̄_i ─┐
    X (N, dv)  final-layer tokens ─► ln_post · W_proj ─┐                                    ├─► S_i
    question ─► CLIP text encoder ─► q_CLIP ───────────┴► R_i ─► Normaliser (min–max) ─► R̄_i ┘

``ScoreEngine`` only composes the existing modules and adds no new mathematics:

* ``LossEstimator.compute``                 raw per-patch loss L
* ``Normaliser.normalise_loss``             L̄  (robust p5/p95 of the g_phi NormStats, or per image)
* ``CLIPRelevanceScorer.encode_question`` / ``.compute``   raw relevance R, from X (not E)
* ``Normaliser.normalise_relevance``        R̄  (per-image min–max or rank)
* ``PriorityModule.forward``                S

Token selection and generation are *not* part of this module.

Devices
-------
``g_phi`` runs on ``device`` (GPU).  The CLIP scorer runs on ``clip_device``, CPU by
default, so LLaVA keeps the GPU memory (the scorer holds the whole CLIP model,
about 1.7 GB, but needs only ``ln_post``, the projection and the text tower).
Inputs may live on any device and be fp16; they are cast to float32 here.  The
returned ``PatchScores`` tensors are float32 on the CPU.

Both the raw maps (``L``, ``R``) and the normalised ones are returned: the robust
normalisation clips at p5 / p95, so patches beyond either end tie and cannot be
ranked by ``L̄`` alone.

Validation (nothing is silently repaired)
-----------------------------------------
* Inputs ``E``, ``T``, ``X`` and the question embedding must be finite floating-point
  tensors; ``E``, ``T``, ``X`` must be 2-D with the same, non-zero number of patches and
  the feature widths of ``g_phi`` / its NormStats / the relevance scorer.
* The NormStats must be valid (``validate_norm_stats``): finite means and strictly
  positive standard deviations; for the robust loss normalisation a finite, non-empty
  range ``0 <= p5 < p95``.
* The robust range is the p5 / p95 of the per-patch *MSE* (see
  ``ReconstructionTrainer._compute_norm_stats``), so the robust normalisation needs
  ``distance="mse"``; any other distance is rejected.
* Every computed map (``L``, ``R``, ``L̄``, ``R̄``, ``S``) is checked to be finite.

``E`` and ``X`` are *not* required to differ: with a vision tower configured to
``vision_feature_layer = -1`` the projector input ``E`` is the last hidden state ``X``
(``hidden_states[-1] is last_hidden_state`` in the HF CLIP encoder).  For LLaVA-1.5
(``-2``) they are different layers.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

import torch
from torch import Tensor

from .config_paths import default_checkpoint_paths, project_root_for, resolve_config_paths
from .loss_estimator import LossEstimator, NormStats, check_norm_stats_pairing, load_loss_estimator
from .normaliser import Normaliser
from .priority_module import PriorityModule

logger = logging.getLogger(__name__)


def _require_finite(t: Tensor, name: str, exc=ValueError) -> None:
    """Raise ``exc`` if ``t`` holds NaN or Inf, saying how many and of which kind."""
    ok = torch.isfinite(t)
    if not bool(ok.all()):
        n_nan = int(torch.isnan(t).sum())
        n_inf = int(torch.isinf(t).sum())
        raise exc(f"{name} contains {n_nan + n_inf} non-finite value(s) (NaN: {n_nan}, Inf: {n_inf}) "
                  f"out of {t.numel()}.")


def _require_float_tensor(t, name: str) -> None:
    if not isinstance(t, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor; got {type(t).__name__}")
    if not t.is_floating_point():
        raise TypeError(f"{name} must be a floating-point tensor; got dtype {t.dtype}")


def _cfg_value(section: Optional[dict], key: str, default):
    """``section[key]``, treating an absent key and an explicit ``null`` alike (-> ``default``)."""
    value = (section or {}).get(key)
    return default if value is None else value


def _resolve_device(requested, what: str) -> str:
    """``requested`` unless it asks for CUDA on a machine without CUDA (then ``"cpu"``, with a warning)."""
    dev = str(requested)
    if dev.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("CUDA requested for %s but not available; using the CPU.", what)
        return "cpu"
    return dev


def validate_norm_stats(ns: NormStats, loss_norm: str = "robust") -> None:
    """Check that NormStats can be used for scoring; raise ``ValueError`` otherwise.

    * ``E_mean/E_std/T_mean/T_std``: 1-D, matching lengths, finite, std strictly positive
      (the trainer clamps std to >= 1e-8, so a non-positive std is corrupt).
    * ``loss_norm == "robust"``: ``L_p5`` and ``L_p95`` finite with ``0 <= p5 < p95``.
      ``p95 == p5`` is rejected explicitly: the robust range would be empty and every
      patch would map to 0 or 1.  (A per-patch MSE is non-negative, so p5 < 0 is corrupt.)
    * ``loss_norm == "per_image"``: p5 / p95 are not used and are not checked.
    """
    for name in ("E_mean", "E_std", "T_mean", "T_std"):
        t = getattr(ns, name)
        if not isinstance(t, Tensor) or t.dim() != 1 or t.numel() == 0:
            raise ValueError(f"NormStats.{name} must be a non-empty 1-D tensor; got "
                             f"{tuple(t.shape) if isinstance(t, Tensor) else type(t).__name__}")
        _require_finite(t, f"NormStats.{name}")
    if ns.E_mean.shape != ns.E_std.shape or ns.T_mean.shape != ns.T_std.shape:
        raise ValueError("NormStats mean and std shapes differ: "
                         f"E {tuple(ns.E_mean.shape)}/{tuple(ns.E_std.shape)}, "
                         f"T {tuple(ns.T_mean.shape)}/{tuple(ns.T_std.shape)}")
    for name in ("E_std", "T_std"):
        t = getattr(ns, name)
        if not bool((t > 0).all()):
            raise ValueError(f"NormStats.{name} must be strictly positive; min = {float(t.min()):.3g}")
    if loss_norm == "robust":
        p5, p95 = float(ns.L_p5), float(ns.L_p95)
        if not (math.isfinite(p5) and math.isfinite(p95)):
            raise ValueError(f"NormStats p5/p95 must be finite; got p5={p5}, p95={p95}")
        if p5 < 0.0:
            raise ValueError(f"NormStats.L_p5 = {p5} is negative; a per-patch MSE percentile is >= 0")
        if p95 < p5:
            raise ValueError(f"NormStats p95 ({p95}) < p5 ({p5}); the robust range is inverted")
        if p95 == p5:
            raise ValueError(f"NormStats p95 == p5 ({p5}); the robust range is empty and every patch "
                             "would map to 0 or 1. Recompute the statistics or pass a calibration.")


@dataclass
class PatchScores:
    """Per-patch scores of one image–question pair (float32, CPU, shape ``(N,)``)."""

    L: Tensor          # raw connector loss
    R: Tensor          # raw relevance, cosine in [-1, 1]
    L_bar: Tensor      # normalised loss in [0, 1]
    R_bar: Tensor      # normalised relevance in [0, 1]
    S: Tensor          # priority score in [0, 1]
    meta: dict = field(default_factory=dict)
    # Alternative relevance variants computed in the SAME pass (config ``relevance.extra``): ``R_<name>``, ``R_bar_<name>``
    # and ``S_<name>`` (same L_bar, same priority formula).  Empty by default, so old code and old results are unaffected.
    extra: dict = field(default_factory=dict)


class ScoreEngine:
    """Compose loss estimation, relevance scoring, normalisation and priority.

    Parameters
    ----------
    loss_estimator : LossEstimator
        g_phi with its NormStats (see ``loss_estimator.load_loss_estimator``).
    relevance_scorer : CLIPRelevanceScorer
        Any object with ``encode_question(str) -> (d,)`` and
        ``compute(X, q) -> (N,)``.
    normaliser, priority : optional
        Default ``Normaliser()`` and ``PriorityModule()`` (additive, 0.5 / 0.5).
    loss_norm : {"robust", "per_image"}
    relevance_norm : {"minmax", "rank"}
    verify_pairing : bool
        Check that the NormStats belong to the g_phi weights (``check_norm_stats_pairing``).
        ``from_config`` turns it off because ``load_loss_estimator`` has already checked.
    require_fingerprint : bool
        Refuse NormStats without a weights fingerprint (e.g. the FYP-1 pilot's) instead of
        only warning.
    relevance_name : str
        Name of the primary relevance variant (``clip_cosine`` = the original dense CLIP map; ``clearclip`` / ``maskclip``
        = the repaired dense maps, which read ``H`` instead of ``X``).  Only used for ``meta``.
    extra_relevance : mapping name -> scorer, optional
        More relevance scorers evaluated in the same pass; their ``R``, ``R_bar`` and ``S`` go to ``PatchScores.extra``.
        ``S`` for the primary scorer is unchanged.
    """

    def __init__(
        self,
        loss_estimator: LossEstimator,
        relevance_scorer,
        normaliser: Optional[Normaliser] = None,
        priority: Optional[PriorityModule] = None,
        loss_norm: str = "robust",
        relevance_norm: str = "minmax",
        verify_pairing: bool = True,
        require_fingerprint: bool = False,
        relevance_name: str = "clip_cosine",
        extra_relevance: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.loss_estimator = loss_estimator
        self.relevance_scorer = relevance_scorer
        self.relevance_name = str(relevance_name)
        self.extra_relevance = dict(extra_relevance or {})
        for nm, sc in self.extra_relevance.items():
            if not isinstance(nm, str) or not nm.isidentifier():
                raise ValueError(f"extra relevance names must be identifiers; got {nm!r}")
            if nm == self.relevance_name:
                raise ValueError(f"extra relevance {nm!r} is the primary variant; list only the additional ones")
            if not (callable(getattr(sc, "compute", None)) and callable(getattr(sc, "encode_question", None))):
                raise TypeError(f"extra relevance {nm!r} must provide encode_question() and compute()")
        self.normaliser = normaliser if normaliser is not None else Normaliser()
        self.priority = priority if priority is not None else PriorityModule()
        self.loss_norm = loss_norm
        self.relevance_norm = relevance_norm
        # Fail now, not at the first example: the Normaliser validates the modes ...
        probe = torch.linspace(0.0, 1.0, 4)
        self.normaliser.normalise_loss(probe, loss_estimator.norm_stats, mode=loss_norm)
        self.normaliser.normalise_relevance(probe, mode=relevance_norm)
        # ... and the statistics and the loss distance they were fitted for.
        validate_norm_stats(loss_estimator.norm_stats, loss_norm)
        net = loss_estimator.recon_net
        if verify_pairing and hasattr(net, "d_in") and hasattr(net, "d_out"):
            # dimensions, and the weights' fingerprint when the stats carry one
            check_norm_stats_pairing(loss_estimator.norm_stats, net, require_meta=require_fingerprint)
        if loss_norm == "robust" and loss_estimator.distance != "mse":
            raise ValueError(
                f"loss distance {loss_estimator.distance!r} cannot be used with the robust "
                "normalisation: the NormStats p5/p95 are percentiles of the per-patch MSE. Use "
                "distance='mse', or loss_norm='per_image' (which does not use p5/p95).")

    # ------------------------------------------------------------------
    @classmethod
    def from_config(
        cls,
        cfg: dict,
        config_path: str,
        device: Optional[str] = None,
        clip_device: str = "cpu",
        recon_checkpoint: Optional[str] = None,
        norm_stats: Optional[str] = None,
        require_fingerprint: bool = False,
        relevance_scorer=None,
    ) -> "ScoreEngine":
        """Build the engine from a LADP config.

        Uses ``loss.*`` (architecture, distance, ``norm``, ``norm_calibration``),
        ``clip.*``, ``relevance.norm``, ``priority.*`` and ``training.run_name`` /
        ``checkpoints_dir`` (default g_phi checkpoint and NormStats; override with
        ``recon_checkpoint`` / ``norm_stats``).  Config paths resolve against the
        project root, as in the other scripts.

        ``relevance_scorer`` may be passed to reuse an existing scorer (the CLIP
        model is then not loaded).
        """
        rel = cfg.get("relevance") or {}
        kind = str(_cfg_value(rel, "scorer", "clip_cosine")).lower()
        from .relevance_scorer import DENSE_VARIANTS
        supported = ("clip_cosine",) + tuple(DENSE_VARIANTS)
        if kind not in supported:
            raise NotImplementedError(
                f"relevance.scorer={kind!r} is not supported by ScoreEngine; only {', '.join(repr(k) for k in supported)}. "
                "The LLM-space scorer is an ablation and needs the LLM's embedding table.")
        extra_names = rel.get("extra")
        extra_names = [] if extra_names is None else extra_names
        if not isinstance(extra_names, (list, tuple)) or not all(isinstance(x, str) for x in extra_names):
            raise ValueError(f"relevance.extra must be a list of variant names; got {extra_names!r}")
        extra_names = [x.lower() for x in extra_names]
        bad = [x for x in extra_names if x not in supported]
        if bad or len(set(extra_names)) != len(extra_names) or kind in extra_names:
            raise ValueError(f"relevance.extra must list distinct variants from {supported}, not the primary {kind!r}; got {extra_names}")
        if rel.get("centring"):
            raise NotImplementedError("relevance.centring is not implemented (it is read by no module).")

        root = project_root_for(config_path)
        rc = resolve_config_paths(cfg, root)
        default_ckpt, default_stats = default_checkpoint_paths(cfg, root)

        dev = _resolve_device(device or _cfg_value(cfg.get("model"), "device", "cpu"), "g_phi")
        clip_dev = _resolve_device(clip_device, "the CLIP relevance scorer")
        estimator = load_loss_estimator(
            recon_checkpoint or default_ckpt, norm_stats or default_stats, cfg, torch.device(dev),
            require_fingerprint=require_fingerprint,
            norm_calibration=(rc.get("loss") or {}).get("norm_calibration"))

        if relevance_scorer is None:
            from .relevance_scorer import CLIPRelevanceScorer
            clip = cfg.get("clip")
            relevance_scorer = CLIPRelevanceScorer(
                clip_model_name=str(_cfg_value(clip, "name", "ViT-L-14-336-quickgelu")),
                pretrained=str(_cfg_value(clip, "pretrained", "openai")), device=clip_dev)

        from .relevance_scorer import DenseRelevanceScorer
        make = lambda name: relevance_scorer if name == "clip_cosine" else DenseRelevanceScorer(relevance_scorer, name)
        # one CLIP model is shared by every variant, so the text side is identical
        primary = make(kind)
        extras = {name: make(name) for name in extra_names}

        pr = cfg.get("priority")
        priority = PriorityModule(mode=str(_cfg_value(pr, "mode", "additive")),
                                  alpha=float(_cfg_value(pr, "alpha", 0.5)),
                                  beta=float(_cfg_value(pr, "beta", 0.5)))
        return cls(estimator, primary, Normaliser(), priority,
                   loss_norm=str(_cfg_value(cfg.get("loss"), "norm", "robust")),
                   relevance_norm=str(_cfg_value(rel, "norm", "minmax")),
                   verify_pairing=False,          # load_loss_estimator has just checked the pairing
                   relevance_name=kind, extra_relevance=extras)

    # ------------------------------------------------------------------
    def _relevance_scorers(self):
        return [self.relevance_scorer] + list(self.extra_relevance.values())

    @property
    def needs_pre_last_block(self) -> bool:
        """True if any relevance variant reads ``H`` (the dense ClearCLIP / MaskCLIP maps)."""
        return any(getattr(sc, "needs_pre_last_block", False) for sc in self._relevance_scorers())

    def bind_vision_tower(self, tower_or_runner) -> None:
        """Give every dense relevance variant LLaVA's own last vision block (copied once to float32 on the CPU).

        Accepts a vision tower, a LLaVA model or a ``LlavaRunner`` (anything with ``.model``).  Variants that are already bound are left alone.
        """
        pending = [sc for sc in self._relevance_scorers()
                   if getattr(sc, "needs_pre_last_block", False) and getattr(sc, "block", None) is None]
        if not pending:
            return
        from .relevance_scorer import LastVisionBlock
        obj = tower_or_runner
        if hasattr(obj, "model") and not hasattr(obj, "vision_model"):
            from .feature_capture import _vision_and_projector
            obj = _vision_and_projector(obj.model)[0]
        elif hasattr(obj, "vision_tower") or hasattr(getattr(obj, "model", None), "vision_tower"):
            from .feature_capture import _vision_and_projector
            obj = _vision_and_projector(obj)[0]
        block = LastVisionBlock.from_vision_tower(obj)
        for sc in pending:
            sc.bind(block)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def score(self, E: Tensor, T: Tensor, X: Tensor, question: str,
              q_clip: Optional[Tensor] = None, H: Optional[Tensor] = None) -> PatchScores:
        """Score the patches of one image for one question.

        Parameters
        ----------
        E : (N, dv)  projector input (layer −2, CLS removed) — g_phi's target.
        T : (N, dt)  projector output — g_phi's input.
        X : (N, dx)  final-layer (layer 24) CLIP patch tokens, CLS removed, before
            ``ln_post`` — the relevance scorer's input (``LlavaFeatureCapture.E_final``).
        question : the VQA question.
        q_clip : optional precomputed question embedding (skips the text encoder).
        H : (N + 1, dx) tower ``hidden_states[-2]`` WITH the CLS token (``LlavaFeatureCapture.H``): required only if a dense
            relevance variant (ClearCLIP / MaskCLIP) is configured; ignored otherwise.
        """
        for name, t in (("E", E), ("T", T), ("X", X)):
            _require_float_tensor(t, name)
            if t.dim() != 2:
                raise ValueError(f"{name} must be 2-D (N, d); got shape {tuple(t.shape)}")
        if not (E.shape[0] == T.shape[0] == X.shape[0]):
            raise ValueError("E, T and X must have the same number of patches; got "
                             f"{E.shape[0]}, {T.shape[0]} and {X.shape[0]}")
        if E.shape[0] == 0:
            raise ValueError("E, T and X hold zero patches; at least one patch is required")
        ns = self.loss_estimator.norm_stats
        dv, dt = ns.E_mean.numel(), ns.T_mean.numel()
        if E.shape[1] != dv:
            raise ValueError(f"E has feature dimension {E.shape[1]} but g_phi / NormStats expect {dv}")
        if T.shape[1] != dt:
            raise ValueError(f"T has feature dimension {T.shape[1]} but g_phi / NormStats expect {dt}")
        width = getattr(self.relevance_scorer, "width", None)
        if width is not None and X.shape[1] != width:
            raise ValueError(f"X has feature dimension {X.shape[1]} but the relevance scorer expects {width}")
        for name, t in (("E", E), ("T", T), ("X", X)):
            _require_finite(t, name)
        if q_clip is None and not isinstance(question, str):
            raise TypeError(f"question must be a str; got {type(question).__name__}")
        if q_clip is not None:
            _require_float_tensor(q_clip, "q_clip")
            embed_dim = getattr(self.relevance_scorer, "embed_dim", None)
            if q_clip.dim() > 2 or (q_clip.dim() == 2 and q_clip.shape[0] != 1):
                raise ValueError(f"q_clip must have shape (d,) or (1, d); got {tuple(q_clip.shape)}")
            if embed_dim is not None and q_clip.numel() != embed_dim:
                raise ValueError(f"q_clip has {q_clip.numel()} values but the relevance scorer expects {embed_dim}")
            _require_finite(q_clip, "q_clip")

        # loss
        L = self.loss_estimator.compute(E.float(), T.float()).detach().float().cpu()
        _require_finite(L, "computed loss L", RuntimeError)
        L_bar = self.normaliser.normalise_loss(L, ns, mode=self.loss_norm)

        # relevance (from X, not E; the dense variants read H, the input of the last vision block)
        if self.needs_pre_last_block:
            if H is None:
                raise ValueError("a dense relevance variant (clearclip / maskclip) is configured and needs H = hidden_states[-2] with the CLS "
                                 "token (LlavaFeatureCapture.H / VisualFeatures.H); it was not provided")
            _require_float_tensor(H, "H")
            if H.dim() != 2 or H.shape[0] != X.shape[0] + 1 or H.shape[1] != X.shape[1]:
                raise ValueError(f"H must have shape ({X.shape[0] + 1}, {X.shape[1]}) = (1 + N, width); got {tuple(H.shape)}")
            _require_finite(H, "H")
        q = q_clip if q_clip is not None else self.relevance_scorer.encode_question(question)
        _require_finite(q, "question embedding")
        feed = lambda sc: H if getattr(sc, "needs_pre_last_block", False) else X
        R = self.relevance_scorer.compute(feed(self.relevance_scorer).float(), q).detach().float().cpu()
        _require_finite(R, "computed relevance R", RuntimeError)
        R_bar = self.normaliser.normalise_relevance(R, mode=self.relevance_norm)

        S = self.priority.forward(L_bar, R_bar)
        extra = {}
        for name in sorted(self.extra_relevance):
            sc = self.extra_relevance[name]
            Rx = sc.compute(feed(sc).float(), q).detach().float().cpu()
            _require_finite(Rx, f"computed relevance R[{name}]", RuntimeError)
            Rx_bar = self.normaliser.normalise_relevance(Rx, mode=self.relevance_norm)
            Sx = self.priority.forward(L_bar, Rx_bar)
            _require_finite(Sx, f"computed score S[{name}]", RuntimeError)
            extra[f"R_{name}"], extra[f"R_bar_{name}"], extra[f"S_{name}"] = Rx, Rx_bar, Sx
        for name, t in (("L_bar", L_bar), ("R_bar", R_bar), ("S", S)):
            _require_finite(t, f"computed score {name}", RuntimeError)

        robust = self.loss_norm == "robust"
        meta = {
            "loss_norm": self.loss_norm, "relevance_norm": self.relevance_norm,
            "priority_mode": self.priority.mode, "alpha": self.priority.alpha, "beta": self.priority.beta,
            "L_p5": ns.L_p5 if robust else None, "L_p95": ns.L_p95 if robust else None,
            # share of patches at / beyond the robust range (these tie after clipping)
            "frac_L_at_or_below_p5": float((L <= ns.L_p5).float().mean()) if robust else None,
            "frac_L_at_or_above_p95": float((L >= ns.L_p95).float().mean()) if robust else None,
            "relevance_variant": self.relevance_name, "relevance_extra": sorted(self.extra_relevance),
        }
        return PatchScores(L=L, R=R, L_bar=L_bar, R_bar=R_bar, S=S, meta=meta, extra=extra)
