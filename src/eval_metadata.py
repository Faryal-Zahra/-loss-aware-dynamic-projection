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
* ``source_hashes``      sha256 of every source file that can change a result (LF-normalised, so Windows and Linux checkouts agree) and their combined
                         ``code_sha256``: the code identity of a run, independent of Git.
* ``runtime_provenance`` the path-free provenance block that a NEW run writes into its own ``summary.json``.
* evidence labels        every section of a provenance block says HOW its content is known: VERIFIED_NOW, RECORDED_BY_ORIGINAL_RUN, ASSERTED_NOT_PROVEN or
                         UNKNOWN_UNVERIFIABLE (``build_evidence`` / ``validate_evidence``).

Nothing here runs a model, downloads anything or modifies a file.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .eval_store import sha256_file

PACKAGES = ("torch", "transformers", "numpy", "PIL", "yaml", "open_clip", "timm", "accelerate", "safetensors", "tokenizers",
            "huggingface_hub", "packaging")
# package versions whose change makes results non-comparable: a resume across them is refused
FINGERPRINT_PACKAGES = ("torch", "transformers", "numpy", "PIL", "open_clip", "timm")
ENV_VARS = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "CUDA_VISIBLE_DEVICES", "HF_HOME", "PYTHONHASHSEED")
PROVENANCE_VERSION = 2
CLI_SCRIPT = "scripts/run_ladp_eval.py"

# How a statement in a provenance block is known.  A section may carry several statements, each with its own label.
VERIFIED_NOW = "VERIFIED_NOW"
RECORDED_BY_ORIGINAL_RUN = "RECORDED_BY_ORIGINAL_RUN"
ASSERTED_NOT_PROVEN = "ASSERTED_NOT_PROVEN"
UNKNOWN_UNVERIFIABLE = "UNKNOWN_UNVERIFIABLE"
EVIDENCE_LABELS = (VERIFIED_NOW, RECORDED_BY_ORIGINAL_RUN, ASSERTED_NOT_PROVEN, UNKNOWN_UNVERIFIABLE)
EVIDENCE_LEGEND = {
    VERIFIED_NOW: "checked or computed at annotation time against the actual artifact (a file that exists now); says nothing about the past beyond what the comparison shows",
    RECORDED_BY_ORIGINAL_RUN: "written by the run itself into its own metadata; it can be compared with artifacts but was not independently observed",
    ASSERTED_NOT_PROVEN: "stated by whoever annotates; the artifacts of the run neither prove nor contradict it",
    UNKNOWN_UNVERIFIABLE: "not known and not establishable from the available artifacts"}
# The hashing rules, written into every provenance block so that a hash can be reproduced on any platform
HASH_RULES = {
    "source_and_config_files": "sha256 of the file content after converting CRLF line endings to LF (identical on a Windows and a Linux checkout)",
    "data_and_model_files": "sha256 of the raw bytes (annotation file, checkpoint files)",
    "code_sha256": "sha256 of the JSON {path: sha256} of the sorted source files, compact separators, sorted keys",
    "note_on_earlier_runs": "the config-file hashes recorded by the first runs are sha256 of the RAW bytes of the checkout they ran in; compare them with the "
                            "'matched_as' field, which says whether the raw, the LF-normalised or the CRLF-normalised content of the current file reproduces them"}
PROVENANCE_META_KEYS = frozenset({"kind", "provenance_version", "annotation_script_version", "note", "evidence"})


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


# ============================================================================ code identity
def source_files(root: os.PathLike) -> List[Path]:
    """Every file whose content can change a result: all ``src/**/*.py`` (never ``__pycache__``) and the evaluation CLI, sorted by relative path."""
    root = Path(root)
    files = [p for p in (root / "src").rglob("*.py") if "__pycache__" not in p.parts]
    cli = root / CLI_SCRIPT
    if cli.is_file():
        files.append(cli)
    return sorted(files, key=lambda p: p.relative_to(root).as_posix())


def normalised_sha256(path: os.PathLike) -> str:
    """sha256 of the file with CRLF turned into LF, so a Windows (autocrlf) checkout and a Linux one give the same hash."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def config_file_sha256(path: os.PathLike) -> str:
    """The hash of a configuration file: the SAME rule as the source files (CRLF turned into LF), so the hash does not depend on the platform's line endings."""
    return normalised_sha256(path)


def line_ending_variants(path: os.PathLike) -> Dict[str, str]:
    """sha256 of the file as it is, with CRLF turned into LF, and with every line ending turned into CRLF."""
    raw = Path(path).read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    return {"raw": hashlib.sha256(raw).hexdigest(), "lf_normalised": hashlib.sha256(lf).hexdigest(),
            "crlf_normalised": hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest()}


def compare_config_file(path: Optional[os.PathLike], recorded: Optional[str]) -> Dict[str, Any]:
    """Whether the config file at ``path`` is the one whose hash was ``recorded``, tolerating a change of line endings only.  ``checked`` is False when the file
    is not there (nothing can be said).  ``lf_normalised_sha256_now`` is the reproducible hash under the rule in ``HASH_RULES``."""
    if path is None or not Path(path).is_file():
        return {"checked": False, "reason": "the file was not found, so nothing can be verified", "recorded_sha256": recorded}
    v = line_ending_variants(path)
    matched = next((k for k in ("raw", "lf_normalised", "crlf_normalised") if recorded is not None and v[k] == recorded), None)
    return {"checked": True, "recorded_sha256": recorded, "matches_recorded": matched is not None, "matched_as": matched, "lf_normalised_sha256_now": v["lf_normalised"],
            "rule": HASH_RULES["source_and_config_files"]}


def compare_raw_file(path: Optional[os.PathLike], recorded: Optional[str]) -> Dict[str, Any]:
    """The same for a data or model file, hashed as raw bytes."""
    if path is None or not Path(path).is_file():
        return {"checked": False, "reason": "the file was not found, so nothing can be verified", "recorded_sha256": recorded}
    return {"checked": True, "recorded_sha256": recorded, "matches_recorded": sha256_file(path) == recorded, "rule": HASH_RULES["data_and_model_files"]}


def source_hashes(root: os.PathLike) -> Dict[str, str]:
    """``{relative posix path: sha256}`` of the source files (see ``source_files``).  Refuses an empty result: no code, no identity."""
    root = Path(root)
    out = {p.relative_to(root).as_posix(): normalised_sha256(p) for p in source_files(root)}
    if not out:
        raise ValueError(f"no source files found under {root}: the code identity of a run cannot be recorded")
    return out


def source_hashes_at_revision(root: os.PathLike, rev: str) -> Dict[str, str]:
    """The same ``{path: sha256}`` for the sources as they are in the Git revision ``rev`` (read with ``git show``; nothing is checked out).  Used to tie an
    earlier run to a COMMITTED version of the code that anybody can re-hash, instead of to a working tree that may have changed since."""
    root = Path(root)
    names = _git(root, "ls-tree", "-r", "--name-only", rev, "--", "src", CLI_SCRIPT)
    if names is None:
        raise ValueError(f"git cannot list the sources of revision {rev!r} under {root}")
    out: Dict[str, str] = {}
    for name in names.splitlines():
        if name.endswith(".py") and "__pycache__" not in name.split("/"):
            blob = subprocess.run(["git", "-C", str(root), "show", f"{rev}:{name}"], capture_output=True, timeout=60)
            if blob.returncode != 0:
                raise ValueError(f"git cannot read {name} at revision {rev!r}")
            out[name] = hashlib.sha256(blob.stdout.replace(b"\r\n", b"\n")).hexdigest()
    if not out:
        raise ValueError(f"revision {rev!r} holds no source files under src/ or {CLI_SCRIPT}")
    return out


def resolve_revision(root: os.PathLike, rev: str) -> str:
    """The full commit hash of ``rev`` (``ValueError`` if it is not a commit)."""
    full = _git(Path(root), "rev-parse", "--verify", f"{rev}^{{commit}}")
    if not full:
        raise ValueError(f"{rev!r} is not a commit of the repository under {root}")
    return full


def revision_has_file(root: os.PathLike, rev: str, path: str) -> bool:
    """Whether ``path`` exists in the commit ``rev``."""
    try:
        return subprocess.run(["git", "-C", str(root), "cat-file", "-e", f"{rev}:{path}"], capture_output=True, timeout=30).returncode == 0
    except Exception:
        return False


def code_sha256(hashes: Mapping[str, str]) -> str:
    """One hash over the per-file hashes (sorted by path), so any added, removed, renamed or edited file changes it."""
    return hashlib.sha256(json.dumps(dict(sorted(hashes.items())), separators=(",", ":"), sort_keys=True).encode("utf-8")).hexdigest()


# ============================================================================ no local paths in anything that is committed
# a drive letter (not preceded by a letter or digit, so ``http://`` does not match), a UNC share, or a /Users /home ... style absolute path
_LOCAL_PATH = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]|\\\\[^\\\s]+\\|(?:^|[\s\"'=])/(?:Users|home|mnt|root|tmp|var)/")


def find_local_paths(obj: Any, where: str = "$") -> List[str]:
    """Locations (JSON-path style) of strings that look like an absolute local path."""
    found: List[str] = []
    if isinstance(obj, str):
        if _LOCAL_PATH.search(obj):
            found.append(where)
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            found += find_local_paths(v, f"{where}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            found += find_local_paths(v, f"{where}[{i}]")
    return found


def assert_no_local_paths(obj: Any, what: str = "provenance") -> None:
    bad = find_local_paths(obj)
    if bad:
        raise ValueError(f"{what} would contain local machine paths at {bad[:5]}; refusing to write it")


# ============================================================================ the provenance a new run writes into its summary
def checkpoint_provenance(ckpt: Mapping[str, Any]) -> Dict[str, Any]:
    """Hashes and NormStats meta of the checkpoint, WITHOUT its file paths."""
    meta = ckpt.get("norm_stats_meta") or {}
    return {"best_sha256": ckpt.get("best_sha256"), "norm_stats_sha256": ckpt.get("norm_stats_sha256"), "weights_fingerprint": meta.get("model_sha256"),
            "depth": meta.get("depth"), "param_count": meta.get("param_count"), "run_name": meta.get("run_name"),
            "L_p5": ckpt.get("norm_stats_L_p5"), "L_p95": ckpt.get("norm_stats_L_p95")}


def environment_provenance(environment: Mapping[str, Any]) -> Dict[str, Any]:
    pk = environment.get("packages") or {}
    tc = environment.get("torch")
    return {"python_version": environment.get("python_version"), "python_implementation": environment.get("python_implementation"),
            "platform": environment.get("platform"), "packages": {k: pk.get(k) for k in FINGERPRINT_PACKAGES},
            "torch_cuda_runtime": tc.get("cuda_runtime") if isinstance(tc, Mapping) else None}


def hardware_provenance(hardware: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    if not hardware:
        return None
    return {k: hardware.get(k) for k in ("name", "compute_capability", "total_memory_mib", "driver_version", "cuda_runtime")}


# ============================================================================ evidence labels
def evidence_entry(label: str, basis: str) -> Dict[str, str]:
    if label not in EVIDENCE_LABELS:
        raise ValueError(f"evidence label must be one of {EVIDENCE_LABELS}; got {label!r}")
    if not isinstance(basis, str) or not basis.strip():
        raise ValueError("an evidence entry needs a basis: say how the statement is known")
    return {"label": label, "basis": basis}


def build_evidence(sections: Mapping[str, Mapping[str, Mapping[str, str]]], unknown_unverifiable: Sequence[str] = ()) -> Dict[str, Any]:
    """The ``evidence`` block of a provenance block: the legend and hash rules, ``{section: {statement: {label, basis}}}`` and the list of things that are
    UNKNOWN_UNVERIFIABLE."""
    return {"legend": dict(EVIDENCE_LEGEND), "hash_rules": dict(HASH_RULES),
            "sections": {s: {a: evidence_entry(e["label"], e["basis"]) for a, e in aspects.items()} for s, aspects in sections.items()},
            "unknown_unverifiable": list(unknown_unverifiable)}


def validate_evidence(block: Mapping[str, Any]) -> None:
    """Every section of the block (every key that is not a meta key) must have at least one labelled statement, every label must be one of the four, and
    nothing may be labelled that is not a section.  ``ValueError`` otherwise."""
    ev = block.get("evidence")
    if not isinstance(ev, Mapping) or not isinstance(ev.get("sections"), Mapping):
        raise ValueError("the provenance block has no evidence labels")
    sections = {k for k in block if k not in PROVENANCE_META_KEYS}
    labelled = set(ev["sections"])
    if sections - labelled or labelled - sections:
        raise ValueError(f"evidence labels and sections differ: unlabelled {sorted(sections - labelled)}, labelled but absent {sorted(labelled - sections)}")
    for section, aspects in ev["sections"].items():
        if not isinstance(aspects, Mapping) or not aspects:
            raise ValueError(f"section {section!r} has no labelled statement")
        for aspect, entry in aspects.items():
            if not isinstance(entry, Mapping) or entry.get("label") not in EVIDENCE_LABELS or not str(entry.get("basis", "")).strip():
                raise ValueError(f"{section}.{aspect}: needs a label from {EVIDENCE_LABELS} and a basis")


def runtime_provenance(*, fingerprint: str, fingerprint_scheme: int, code_files: Mapping[str, str], checkpoint: Mapping[str, Any],
                       environment: Mapping[str, Any], hardware: Optional[Mapping[str, Any]], git: Mapping[str, Any], configuration: Mapping[str, Any],
                       dataset: Mapping[str, Any]) -> Dict[str, Any]:
    """The provenance block of a NEW run: which code, model, data and settings produced the numbers, with no local path in it.
    ``git`` is informational only: it is NOT part of the run fingerprint (the code identity is ``code.sha256``).  Everything in it was computed or observed by
    the run itself at start-up, so every section is RECORDED_BY_ORIGINAL_RUN."""
    block = {
        "kind": "run_provenance", "provenance_version": PROVENANCE_VERSION, "run_fingerprint": fingerprint, "fingerprint_scheme": int(fingerprint_scheme),
        "code": {"identity_recorded_at_run_time": True, "sha256": code_sha256(code_files), "files": dict(sorted(code_files.items()))},
        "checkpoint": checkpoint_provenance(checkpoint), "environment": environment_provenance(environment), "hardware": hardware_provenance(hardware),
        "configuration": dict(configuration), "dataset": dict(dataset),
        "git_informational": {"commit": git.get("commit"), "branch": git.get("branch"), "tracked_modified": list(git.get("tracked_modified") or []),
                              "untracked_count": len(git.get("untracked") or []), "note": "not part of the fingerprint; the code identity is code.sha256"}}
    rec = lambda basis: {"label": RECORDED_BY_ORIGINAL_RUN, "basis": basis}
    block["evidence"] = build_evidence({
        "run_fingerprint": {"value": rec("hash of the fingerprint inputs, computed by the run at start-up")},
        "fingerprint_scheme": {"number": rec("the scheme this run used")},
        "code": {"source_hashes": rec("sha256 of every source file, computed by the run at start-up (identity_recorded_at_run_time)")},
        "checkpoint": {"hashes_and_normstats": rec("sha256 of the checkpoint files and the NormStats meta, computed/read by the run at start-up")},
        "environment": {"versions_and_platform": rec("read from the running interpreter")},
        "hardware": {"gpu": rec("read from the CUDA runtime and nvidia-smi")},
        "configuration": {"settings_and_hashes": rec("the parsed configuration of the run; config-file hashes follow HASH_RULES (CRLF normalised to LF)")},
        "dataset": {"selection_and_hashes": rec("annotation-file hash, indices hash and counts, computed by the run")},
        "git_informational": {"commit_and_tree_state": rec("read from git at start-up; informational only, NOT part of the fingerprint")}})
    validate_evidence(block)
    assert_no_local_paths(block, "the run provenance")
    return block
