"""
eval_metadata.py — LADP
=======================
Everything a reader needs to reproduce an evaluation run, collected once and stored in ``metadata.json`` (Stage 2C).

* ``environment_info``   Python version AND implementation (RandomSelect's seed is only reproducible within one Python version), package versions,
                         OS, CPU count, the environment variables that change behaviour.
* ``hardware_info``      GPU name, VRAM, driver, CUDA runtime, compute capability (``None`` without CUDA).
* ``git_info``           commit, branch, whether TRACKED files are modified, the untracked files.
* ``checkpoint_info``    file sha256 of ``best.pt`` and ``norm_stats.pt`` plus the NormStats meta (weights fingerprint, depth, parameter count, p5 / p95).
* ``dataset_info``       annotation file sha256, record counts, the held-out boundary, the selection spec and a hash of the selected indices.

Nothing here runs a model, downloads anything or modifies a file.
"""

from __future__ import annotations

import hashlib
import importlib
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .eval_store import sha256_file

PACKAGES = ("torch", "transformers", "numpy", "PIL", "yaml", "open_clip", "timm", "accelerate", "safetensors", "tokenizers",
            "huggingface_hub", "packaging")
# package versions whose change makes results non-comparable: a resume across them is refused
FINGERPRINT_PACKAGES = ("torch", "transformers", "numpy", "PIL", "open_clip", "timm")
ENV_VARS = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "CUDA_VISIBLE_DEVICES", "HF_HOME", "PYTHONHASHSEED")


def package_versions(names: Sequence[str] = PACKAGES) -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {}
    for n in names:
        try:
            out[n] = str(getattr(importlib.import_module(n), "__version__", "unknown"))
        except Exception:                                   # not installed / not importable
            out[n] = None
    return out


def environment_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "python_version": sys.version.split()[0], "python_version_full": sys.version, "python_implementation": platform.python_implementation(),
        "python_executable": sys.executable, "platform": platform.platform(), "machine": platform.machine(), "cpu_count": os.cpu_count(),
        "packages": package_versions(), "env": {k: os.environ.get(k) for k in ENV_VARS}}
    try:
        import torch
        info["torch"] = {"version": torch.__version__, "cuda_runtime": torch.version.cuda, "cuda_available": bool(torch.cuda.is_available()),
                         "cudnn": torch.backends.cudnn.version(), "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
                         "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32)}
    except Exception:
        info["torch"] = None
    return info


def hardware_info() -> Optional[Dict[str, Any]]:
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        p = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info()
        info = {"name": p.name, "compute_capability": f"{p.major}.{p.minor}", "total_memory_mib": round(p.total_memory / 2 ** 20, 1),
                "free_memory_mib_at_start": round(free / 2 ** 20, 1), "device_count": torch.cuda.device_count(), "cuda_runtime": torch.version.cuda}
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
            info["driver_version"] = out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else None
        except Exception:
            info["driver_version"] = None
        return info
    except Exception:
        return None


def _git(root: Path, *args: str) -> Optional[str]:
    try:
        out = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=30)
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:
        return None


def git_info(root: os.PathLike) -> Dict[str, Any]:
    root = Path(root)
    commit = _git(root, "rev-parse", "HEAD")
    if commit is None:
        return {"available": False}
    status = _git(root, "status", "--porcelain") or ""
    lines = [ln for ln in status.splitlines() if ln.strip()]
    return {"available": True, "commit": commit, "branch": _git(root, "rev-parse", "--abbrev-ref", "HEAD"),
            "tracked_modified": sorted(ln[3:] for ln in lines if not ln.startswith("??")),
            "untracked": sorted(ln[3:] for ln in lines if ln.startswith("??"))}


def checkpoint_info(best_path: os.PathLike, norm_stats_path: os.PathLike) -> Dict[str, Any]:
    """File hashes plus the NormStats meta.  Loads ``norm_stats.pt`` only (a few KB); the weights file is hashed, not loaded."""
    info: Dict[str, Any] = {"best_path": str(best_path), "norm_stats_path": str(norm_stats_path),
                            "best_sha256": sha256_file(best_path), "best_bytes": Path(best_path).stat().st_size,
                            "norm_stats_sha256": sha256_file(norm_stats_path)}
    from .loss_estimator import NormStats
    ns = NormStats.load(str(norm_stats_path))
    info["norm_stats_meta"] = {k: (v if isinstance(v, (str, int, float, bool)) or v is None else str(v)) for k, v in (ns.meta or {}).items()}
    info["norm_stats_L_p5"], info["norm_stats_L_p95"] = float(ns.L_p5), float(ns.L_p95)
    return info


def indices_hash(indices: Sequence[int]) -> str:
    return hashlib.sha256(",".join(str(int(i)) for i in indices).encode("ascii")).hexdigest()


def dataset_info(annotations_path: os.PathLike, images_dir: os.PathLike, n_total: int, heldout_start: int, selection: Dict[str, Any],
                 indices: Sequence[int]) -> Dict[str, Any]:
    return {"annotations_path": str(annotations_path), "annotations_sha256": sha256_file(annotations_path), "images_dir": str(images_dir),
            "n_records_in_file": int(n_total), "heldout_start": int(heldout_start), "split": "tuning", "selection": selection,
            "n_selected": len(indices), "first_index": int(indices[0]) if indices else None, "last_index": int(indices[-1]) if indices else None,
            "indices_sha256": indices_hash(indices), "max_selected_index_below_heldout": bool(not indices or max(indices) < heldout_start)}


def model_info(runner: Any, base_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """LLaVA / CLIP identity as far as the loaded objects know it (no network)."""
    cfg = getattr(getattr(runner, "model", None), "config", None)
    return {"llava": {"name": (base_cfg.get("model") or {}).get("name"), "precision": (base_cfg.get("model") or {}).get("precision"),
                      "name_or_path": getattr(cfg, "_name_or_path", None), "commit_hash": getattr(cfg, "_commit_hash", None),
                      "dtype": str(getattr(runner, "dtype", None))},
            "clip": {"name": (base_cfg.get("clip") or {}).get("name"), "pretrained": (base_cfg.get("clip") or {}).get("pretrained")}}
