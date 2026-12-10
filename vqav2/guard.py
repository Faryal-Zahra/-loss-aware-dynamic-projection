"""The VQAv2 final-set guard (independent of, and not touching, the VizWiz index-3800 guard).

A final run starts only with a freeze file that names the EXACT run fingerprint.  The fingerprint covers the code, configuration, analysis plan,
exclusion list, data hashes, checkpoint, prompt and package versions, so changing any of them invalidates the approval.
``--dry-run`` prints the fingerprint without a freeze file.  The freeze file is written by the person approving the run, never by the code.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional


class FinalSetLocked(RuntimeError):
    """The final split may not be evaluated."""


def check(split: str, fingerprint: str, freeze: Optional[Path]) -> Optional[dict]:
    if split == "dev":
        if freeze is not None:
            raise FinalSetLocked("--freeze is only meaningful for the final split")
        return None
    if split != "final":
        raise FinalSetLocked(f"unknown split {split!r}")
    if freeze is None:
        raise FinalSetLocked("the final split is locked: pass --freeze <file> naming this run's fingerprint (see --dry-run)")
    try:
        d = json.loads(Path(freeze).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise FinalSetLocked(f"unreadable freeze file: {e}") from None
    if not isinstance(d, dict) or d.get("split") != "final" or not str(d.get("approved_by") or "").strip() or not str(d.get("approved_on") or "").strip():
        raise FinalSetLocked("the freeze file needs split 'final', approved_by and approved_on")
    if d.get("run_fingerprint") != fingerprint:
        raise FinalSetLocked("the freeze file approves another fingerprint: code, configuration, data or environment changed since the freeze")
    return d
