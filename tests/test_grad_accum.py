"""
Tests for gradient accumulation in ReconstructionTrainer (training.grad_accum_steps).

Accumulating k equal micro-batches must give the same update as one batch k times
larger (mean reduction: gradient of the mean; sum reduction: gradient of the sum),
with clipping and the lr scheduler acting once per optimiser step, and a final
incomplete group still stepped.  Nothing outside pytest's tmp_path is written.
"""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from loss_estimator import ReconstructionNet, ReconstructionTrainer  # noqa: E402
from tests.test_audit_fixes import _cache, _cfg, _trainer  # noqa: E402

DV, DT = 8, 12


def _trainer_plain(accum, reduction="mean", grad_clip=None, optimizer="adam", **kw):
    torch.manual_seed(0)
    net = ReconstructionNet(d_in=DT, d_out=DV, hidden_dim=10, depth="mlp1")   # deterministic (no dropout)
    cfg = {"checkpoints_dir": "unused",
           "training": {"lr": 1e-2, "batch_size": 16, "optimizer": optimizer, "grad_clip": grad_clip,
                        "loss_reduction": reduction, "grad_accum_steps": accum, **kw}}
    t = ReconstructionTrainer(net, cfg)
    # identity standardisation
    t._E_mean, t._E_std_v = torch.zeros(DV), torch.ones(DV)
    t._T_mean, t._T_std_v = torch.zeros(DT), torch.ones(DT)
    return t


def _batches(n_batches, size, seed=1):
    g = torch.Generator().manual_seed(seed)
    return [(torch.randn(size, DV, generator=g), torch.randn(size, DT, generator=g)) for _ in range(n_batches)]


def _run(t, batches):
    opt = t._make_optimizer()
    t._train_epoch(batches, opt)
    return [p.detach().clone() for p in t.recon_net.parameters()], t._last_epoch_steps


def _merge(batches):
    return (torch.cat([b[0] for b in batches]), torch.cat([b[1] for b in batches]))


@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize("grad_clip", [None, 0.5])
def test_accumulated_equals_larger_batch(reduction, grad_clip):
    micro = _batches(8, 16)
    big = [_merge(micro[:4]), _merge(micro[4:])]
    w_acc, steps_acc = _run(_trainer_plain(4, reduction, grad_clip), micro)
    w_big, steps_big = _run(_trainer_plain(1, reduction, grad_clip), big)
    assert steps_acc == steps_big == 2
    for a, b in zip(w_acc, w_big):
        assert torch.allclose(a, b, atol=1e-5)


def test_incomplete_last_group_is_stepped_and_rescaled():
    micro = _batches(6, 16)                  # 4 + 2
    big = [_merge(micro[:4]), _merge(micro[4:])]
    w_acc, steps = _run(_trainer_plain(4, "mean"), micro)
    w_big, _ = _run(_trainer_plain(1, "mean"), big)
    assert steps == 2
    for a, b in zip(w_acc, w_big):
        assert torch.allclose(a, b, atol=1e-5)


def test_accum_one_steps_every_batch():
    _, steps = _run(_trainer_plain(1), _batches(5, 16))
    assert steps == 5


def test_scheduler_steps_once_per_optimiser_step():
    t = _trainer_plain(4, scheduler="warmup_cosine", warmup_steps=1, min_lr_ratio=0.1)
    opt = t._make_optimizer()
    t._scheduler = t._make_scheduler(opt, total_steps=3)
    t._train_epoch(_batches(8, 16), opt)
    assert t._last_epoch_steps == 2
    assert t._scheduler.last_epoch == 2


def test_gradients_do_not_leak_between_epochs():
    t = _trainer_plain(4, "mean")
    opt = t._make_optimizer()
    t._train_epoch(_batches(6, 16), opt)     # ends with an incomplete group
    w1 = [p.detach().clone() for p in t.recon_net.parameters()]
    t2 = _trainer_plain(4, "mean")
    opt2 = t2._make_optimizer()
    t2._train_epoch(_batches(6, 16), opt2)
    for a, b in zip(w1, [p.detach() for p in t2.recon_net.parameters()]):
        assert torch.equal(a, b)             # deterministic: same result both times


def test_invalid_value_is_rejected():
    with pytest.raises(ValueError, match="grad_accum_steps"):
        _trainer_plain(0)


def test_fit_counts_steps_in_optimiser_steps(tmp_path):
    cache = _cache(tmp_path / "c", 8, 8)
    t1 = _trainer(tmp_path / "ck1", epochs=1, batch_size=8)
    t1.fit(str(cache))
    t2 = _trainer(tmp_path / "ck2", epochs=1, batch_size=8, grad_accum_steps=2)
    t2.fit(str(cache))
    assert t2._last_epoch_steps == -(-t1._last_epoch_steps // 2)


def test_resume_with_different_accumulation_is_refused(tmp_path):
    cache = _cache(tmp_path / "c", 8, 8)
    _trainer(tmp_path / "ck", epochs=2, grad_accum_steps=2).fit(str(cache))
    last = str(tmp_path / "ck" / "recon" / "last.pt")
    t = _trainer(tmp_path / "ck", epochs=4, grad_accum_steps=1)
    with pytest.raises(ValueError, match="grad_accum_steps"):
        t.fit(str(cache), resume_from=last)


# ---------------------------------------------------------------------------
# settings of the official Lost in Embeddings script
# ---------------------------------------------------------------------------

def test_drop_remainder_discards_incomplete_group():
    micro = _batches(6, 16)                  # 4 + 2
    w_drop, steps = _run(_trainer_plain(4, "mean", grad_accum_remainder="drop"), micro)
    w_ref, _ = _run(_trainer_plain(1, "mean"), [_merge(micro[:4])])
    assert steps == 1
    for a, b in zip(w_drop, w_ref):
        assert torch.allclose(a, b, atol=1e-5)


def test_drop_remainder_no_gradient_leaks_into_next_epoch():
    t = _trainer_plain(4, "mean", grad_accum_remainder="drop")
    opt = t._make_optimizer()
    t._train_epoch(_batches(6, 16), opt)     # 2 micro-batches dropped
    w_after_e1 = [p.detach().clone() for p in t.recon_net.parameters()]
    t._train_epoch(_batches(4, 16, seed=9), opt)
    t2 = _trainer_plain(4, "mean", grad_accum_remainder="drop")
    opt2 = t2._make_optimizer()
    t2._train_epoch(_batches(6, 16), opt2)
    for a, b in zip(w_after_e1, [p.detach() for p in t2.recon_net.parameters()]):
        assert torch.equal(a, b)
    # second epoch starts from clean gradients: same as a fresh optimiser state continuing
    t2._train_epoch(_batches(4, 16, seed=9), opt2)
    for a, b in zip(t.recon_net.parameters(), t2.recon_net.parameters()):
        assert torch.equal(a, b)


def test_invalid_remainder_and_horizon_are_rejected():
    with pytest.raises(ValueError, match="grad_accum_remainder"):
        _trainer_plain(2, grad_accum_remainder="keep")
    with pytest.raises(ValueError, match="lr_schedule_horizon"):
        _trainer_plain(2, lr_schedule_horizon="epochs")


def test_mixed_precision_requires_cuda():
    with pytest.raises(ValueError, match="CUDA"):
        _trainer_plain(2, mixed_precision=True)


def test_lr_horizon_micro_batches_matches_the_official_script(tmp_path):
    cache = _cache(tmp_path / "c", 8, 8)
    t0 = _trainer(tmp_path / "ck0", epochs=2, batch_size=8)
    t0.fit(str(cache))
    micro = t0._last_epoch_steps                                  # accum 1: steps == micro-batches
    t = _trainer(tmp_path / "ck1", epochs=2, batch_size=8, grad_accum_steps=2,
                 grad_accum_remainder="drop", lr_schedule_horizon="micro_batches")
    t.fit(str(cache))
    assert t._last_epoch_steps == micro // 2                      # floor: remainder dropped
    assert t._schedule["total_steps"] == 2 * micro                # T counted in micro-batches
    t2 = _trainer(tmp_path / "ck2", epochs=2, batch_size=8, grad_accum_steps=2)
    t2.fit(str(cache))
    assert t2._schedule["total_steps"] == 2 * (-(-micro // 2))    # default: real optimiser steps


@pytest.mark.parametrize("change,key", [
    ({"grad_accum_remainder": "drop"}, "grad_accum_remainder"),
    ({"lr_schedule_horizon": "micro_batches"}, "lr_schedule_horizon"),
])
def test_resume_with_different_official_settings_is_refused(tmp_path, change, key):
    cache = _cache(tmp_path / "c", 8, 8)
    _trainer(tmp_path / "ck", epochs=2, grad_accum_steps=2).fit(str(cache))
    last = str(tmp_path / "ck" / "recon" / "last.pt")
    t = _trainer(tmp_path / "ck", epochs=4, grad_accum_steps=2, **change)
    with pytest.raises(ValueError, match=key):
        t.fit(str(cache), resume_from=last)
