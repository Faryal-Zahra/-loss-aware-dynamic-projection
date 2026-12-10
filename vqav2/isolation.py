"""Development data isolation: a Python audit hook that refuses to open protected files while a policy is active.

Deny by default inside the protected locations (the VQAv2 data folder, the COCO images and their zips, the split manifests, the final exclusion
list): only the development record file, the two development CSVs and the selected development images are readable.  Paths are made absolute,
links are resolved and case is folded (on Windows) before they are compared.

THIS IS A SAFETY NET AGAINST MISTAKES IN OUR OWN PYTHON CODE, NOT AN OPERATING-SYSTEM SECURITY BOUNDARY.  It does not see reads made by native
libraries, by other processes (git, a shell, a search tool) or through a hard link outside the protected locations, it does not block listing or
stat calls, and code in the same process can simply leave the policy.  Enforcement would need file permissions.
"""
from __future__ import annotations

import os
import sys
import threading
from contextlib import contextmanager
from typing import Iterable, List

# audit event -> positions of its path arguments ("open" covers open(), io.open() and os.open(); "os.rename" also os.replace())
_EVENTS = {"open": (0,), "os.rename": (0, 1), "os.link": (0, 1), "os.symlink": (0, 1)}
_active: List["Policy"] = []
_local = threading.local()
_installed = False


class IsolationError(RuntimeError):
    """A protected file was requested."""


def _norm(path) -> str:
    return os.path.normcase(os.path.realpath(os.path.abspath(os.fsdecode(path))))


class Policy:
    def __init__(self, protected: Iterable, allowed: Iterable = ()) -> None:
        self.protected = tuple(_norm(p) for p in protected)
        if not self.protected:
            raise IsolationError("a policy without protected locations would protect nothing")
        self.allowed = {_norm(p) for p in allowed}
        self.refused: List[str] = []

    def allow(self, paths: Iterable) -> None:
        self.allowed.update(_norm(p) for p in paths)

    def blocks(self, path) -> bool:
        p = _norm(path)
        return p not in self.allowed and any(p == d or p.startswith(d.rstrip(os.sep) + os.sep) for d in self.protected)


def _hook(event: str, args) -> None:
    if not _active or event not in _EVENTS or getattr(_local, "busy", False):
        return
    _local.busy = True
    try:
        for i in _EVENTS[event]:
            path = args[i]
            if not isinstance(path, (str, bytes, os.PathLike)):          # an already open file descriptor
                continue
            for policy in _active:
                if policy.blocks(path):
                    policy.refused.append(_norm(path))
                    raise IsolationError(f"development may not open {os.fsdecode(path)}")
    finally:
        _local.busy = False


@contextmanager
def active(policy: Policy):
    """Enforce ``policy`` inside the block (all threads).  The hook is installed once and does nothing while no policy is active."""
    global _installed
    if not _installed:
        sys.addaudithook(_hook)
        _installed = True
    _active.append(policy)
    try:
        yield policy
    finally:
        _active.remove(policy)
