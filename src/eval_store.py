"""
eval_store.py — LADP
====================
Crash-safe storage for an evaluation run (Stage 2C): an append-only JSONL of result rows, atomic JSON / text files, a lock file and a
resume that can never duplicate or half-write a sample.

Layout of a run directory::

    metadata.json    written FIRST and atomically; holds the run fingerprint and the inputs it was computed from
    results.jsonl    the source of truth: one JSON object per line = one (sample, strategy id) result
    summary.json, results.csv, samples.csv, progress.json   derived / informational, written atomically
    .lock            present while a process owns the directory
    DONE             written when the run finished all its samples

Rules enforced here
-------------------
* ``run_key = "<idx>|<strategy_id>"`` is unique: a duplicate in the file, or an attempt to append one, is an error.
* A SAMPLE is complete when it has a row for every expected strategy id (and, with ``retry_errors``, all of them have ``status == "ok"``: a sample
  with a recorded failure is then never complete, so a resume always tries it again instead of moving past it).  All rows of a sample are written with ONE ``write`` followed by flush +
  ``fsync``, so a crash leaves either none of them or (at worst) a truncated final line.
* On resume the file is read line by line.  A truncated final line is dropped; rows of incomplete samples are dropped (the whole sample is run
  again: re-scoring can differ slightly on a GPU, so mixing rows of two scorings in one sample is refused); a corrupt line in the MIDDLE of the
  file is refused, never repaired.  Whenever something is dropped the old file is first copied to ``results.jsonl.bak-<utc>``.
* A resume must present the same fingerprint as the original run, otherwise ``ResumeMismatch`` names what differs.  Rows with ``status`` other than
  ``"ok"`` count as complete unless ``retry_errors`` is set.
* One process per directory (``RunLock``).

Nothing here knows about models, GPUs or datasets.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

SCHEMA_VERSION = 1
RESULTS = "results.jsonl"
METADATA = "metadata.json"
LOCK = ".lock"
DONE = "DONE"
_ID = re.compile(r"^[A-Za-z0-9_.\-]+$")


class StoreError(RuntimeError):
    """A problem with the run directory that must not be repaired silently."""


class StoreCorrupt(StoreError):
    """``results.jsonl`` is damaged somewhere other than a truncated last line."""


class ResumeMismatch(StoreError):
    """The run asked to resume does not match the run that wrote the directory."""


class RunLocked(StoreError):
    """Another process (or a crashed one) holds the directory."""


# ---------------------------------------------------------------------------- atomic files, hashes
def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def atomic_write_bytes(path: os.PathLike, data: bytes) -> None:
    """``path`` is either its old content or ``data``, never a mixture: temp file in the same folder, flush, fsync, ``os.replace``."""
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".tmp-")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def atomic_write_text(path: os.PathLike, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def dumps_json(obj: Any, indent: Optional[int] = None) -> str:
    """JSON that is valid JSON: ``NaN`` / ``Infinity`` are refused (``allow_nan=False``)."""
    return json.dumps(obj, indent=indent, allow_nan=False, ensure_ascii=False)


def atomic_write_json(path: os.PathLike, obj: Any) -> None:
    atomic_write_text(path, dumps_json(obj, indent=2) + "\n")


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False)


def fingerprint_of(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def sha256_file(path: os.PathLike, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def check_strategy_ids(ids: Sequence[str]) -> Tuple[str, ...]:
    ids = tuple(ids)
    if not ids:
        raise ValueError("at least one strategy id is required")
    for i in ids:
        if not isinstance(i, str) or not _ID.match(i):
            raise ValueError(f"invalid strategy id {i!r}: use letters, digits, '_', '.', '-' only")
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate strategy ids: {sorted({i for i in ids if ids.count(i) > 1})}")
    return ids


def run_key(idx: int, strategy_id: str) -> str:
    return f"{int(idx)}|{strategy_id}"


# ---------------------------------------------------------------------------- lock
class RunLock:
    """``.lock`` created with ``O_EXCL``; removed on release.  A lock left by a crashed process is NOT removed automatically: the message names it."""

    def __init__(self, directory: os.PathLike) -> None:
        self.path = Path(directory) / LOCK
        self._held = False

    def acquire(self) -> None:
        try:
            fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                info = self.path.read_text(encoding="utf-8")
            except OSError:
                info = "(unreadable)"
            raise RunLocked(f"{self.path.parent} is locked by another run: {info.strip()}. If that process is gone, delete {self.path} and resume.")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(dumps_json({"pid": os.getpid(), "started_utc": utc_now()}))
        self._held = True

    def release(self) -> None:
        if self._held:
            try:
                self.path.unlink()
            except OSError:
                pass
            self._held = False


# ---------------------------------------------------------------------------- the store
class ResultStore:
    """One evaluation run directory.  Use as a context manager: ``with ResultStore(dir) as s: s.open(...)``."""

    def __init__(self, directory: os.PathLike) -> None:
        self.dir = Path(directory)
        self._lock = RunLock(self.dir)
        self._fh = None
        self.expected_ids: Tuple[str, ...] = ()
        self.complete: Set[int] = set()
        self.keys: Set[str] = set()
        self.report: Dict[str, Any] = {}
        self._retry_errors = False

    # ---- lifecycle
    def __enter__(self) -> "ResultStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.flush()
                os.fsync(self._fh.fileno())
            except (OSError, ValueError):
                pass
            self._fh.close()
            self._fh = None
        self._lock.release()

    def path(self, name: str) -> Path:
        return self.dir / name

    @property
    def retries_errors(self) -> bool:
        """Whether a sample with a failure counts as INCOMPLETE (and is therefore run again on resume)."""
        return self._retry_errors

    # ---- open
    def open(self, metadata: Mapping[str, Any], fingerprint: str, expected_ids: Sequence[str], *, resume: bool = False,
             retry_errors: bool = False) -> Dict[str, Any]:
        """Lock the directory, then start a fresh run or resume the one that wrote it.

        ``metadata`` is stored as ``metadata.json`` (it must hold ``fingerprint`` and ``fingerprint_inputs``).  Returns a report of what the
        recovery found and dropped."""
        self.expected_ids = check_strategy_ids(expected_ids)
        self._retry_errors = bool(retry_errors)
        existing = (self.dir / METADATA).exists()
        if existing and not resume:
            raise StoreError(f"{self.dir} already holds a run (metadata.json). Pass resume to continue it, or choose another output directory.")
        if resume and not existing:
            raise StoreError(f"cannot resume: {self.dir} has no metadata.json")
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock.acquire()
        try:
            if existing:
                old = json.loads((self.dir / METADATA).read_text(encoding="utf-8"))
                self._check_resume(old, metadata, fingerprint)
                self.report = self._recover()
                self._update_metadata(old, {"status": "running", "resumed_utc": [*old.get("resumed_utc", []), utc_now()]})
            else:
                if (self.dir / RESULTS).exists() and (self.dir / RESULTS).stat().st_size:
                    raise StoreError(f"{self.dir / RESULTS} exists without metadata.json: refusing to start over it")
                atomic_write_json(self.dir / METADATA, {**metadata, "schema_version": SCHEMA_VERSION, "fingerprint": fingerprint,
                                                         "status": "running", "created_utc": utc_now()})
                (self.dir / RESULTS).touch()
                self.report = {"resumed": False, "n_rows": 0, "n_complete": 0, "dropped_incomplete_samples": [], "dropped_truncated_tail": False,
                               "backup": None}
            self._fh = open(self.dir / RESULTS, "ab")
        except BaseException:
            self._lock.release()
            raise
        return self.report

    @staticmethod
    def _check_resume(old: Mapping[str, Any], metadata: Mapping[str, Any], fingerprint: str) -> None:
        if old.get("schema_version") != SCHEMA_VERSION:
            raise ResumeMismatch(f"the directory was written with schema_version {old.get('schema_version')!r}, this code writes {SCHEMA_VERSION}")
        if old.get("fingerprint") != fingerprint:
            a, b = old.get("fingerprint_inputs") or {}, metadata.get("fingerprint_inputs") or {}
            diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
            raise ResumeMismatch("this run does not match the one that wrote the directory (fingerprint differs); changed: "
                                 f"{diff or 'unknown (older metadata)'}. Start a new output directory instead of mixing results.")

    def _update_metadata(self, old: Mapping[str, Any], changes: Mapping[str, Any]) -> None:
        atomic_write_json(self.dir / METADATA, {**old, **changes})

    # ---- recovery
    def _recover(self) -> Dict[str, Any]:
        path = self.dir / RESULTS
        raw = path.read_bytes() if path.exists() else b""
        lines = raw.split(b"\n")
        truncated = lines[-1] != b""                       # no newline at the end: the last write was cut
        tail = lines.pop()                                  # the (possibly empty) segment after the last newline
        parsed: List[Tuple[bytes, Dict[str, Any]]] = []
        seen: Set[str] = set()
        for n, line in enumerate(lines, 1):
            try:
                row = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as e:
                raise StoreCorrupt(f"{path}: line {n} is not valid JSON ({e}); a damaged line in the middle of the file is never repaired automatically")
            if not isinstance(row, dict) or not isinstance(row.get("idx"), int) or isinstance(row.get("idx"), bool) \
                    or not isinstance(row.get("strategy_id"), str):
                raise StoreCorrupt(f"{path}: line {n} is not a result row (needs integer 'idx' and string 'strategy_id')")
            if row.get("schema_version") != SCHEMA_VERSION:
                raise StoreCorrupt(f"{path}: line {n} has schema_version {row.get('schema_version')!r}, expected {SCHEMA_VERSION}")
            if row.get("run_key") != run_key(row["idx"], row["strategy_id"]):
                raise StoreCorrupt(f"{path}: line {n} has run_key {row.get('run_key')!r} but idx/strategy_id give {run_key(row['idx'], row['strategy_id'])!r}")
            if row["strategy_id"] not in self.expected_ids:
                raise StoreCorrupt(f"{path}: line {n} has the strategy id {row['strategy_id']!r}, which this run does not evaluate")
            if row["run_key"] in seen:
                raise StoreCorrupt(f"{path}: duplicate run_key {row['run_key']!r} (line {n})")
            seen.add(row["run_key"])
            parsed.append((line, row))
        by_idx: Dict[int, List[Dict[str, Any]]] = {}
        for _, row in parsed:
            by_idx.setdefault(row["idx"], []).append(row)
        complete = set()
        for idx, rows in by_idx.items():
            if {r["strategy_id"] for r in rows} != set(self.expected_ids):
                continue
            if self._retry_errors and any(r.get("status") != "ok" for r in rows):
                continue
            complete.add(idx)
        dropped = sorted(set(by_idx) - complete)
        report = {"resumed": True, "n_rows": len(parsed), "n_complete": len(complete), "dropped_incomplete_samples": dropped,
                  "dropped_truncated_tail": bool(truncated and tail), "backup": None}
        if dropped or (truncated and tail) or truncated:
            backup = path.with_name(f"{RESULTS}.bak-{_dt.datetime.now(_dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}")
            backup.write_bytes(raw)
            keep = b"".join(line + b"\n" for line, row in parsed if row["idx"] in complete)
            atomic_write_bytes(path, keep)
            report["backup"] = str(backup.name)
        self.complete = complete
        self.keys = {r["run_key"] for _, r in parsed if r["idx"] in complete}
        report["n_rows_kept"] = len(self.keys)
        return report

    # ---- appending
    def append_sample(self, idx: int, rows: Sequence[Mapping[str, Any]]) -> bool:
        """Write all ``rows`` of sample ``idx`` in ONE write, then flush and fsync.  Returns ``True`` when the sample is now complete
        (a row for every expected id), ``False`` when it is a partial sample (e.g. a run that stops on an error)."""
        if self._fh is None:
            raise StoreError("the store is not open")
        if not rows:
            raise ValueError("no rows to append")
        if idx in self.complete:
            raise StoreError(f"sample {idx} is already complete in this run")
        ids = []
        for r in rows:
            if r.get("idx") != idx or r.get("run_key") != run_key(idx, r.get("strategy_id")):
                raise ValueError(f"row {r.get('run_key')!r} does not belong to sample {idx}")
            if r["strategy_id"] not in self.expected_ids:
                raise ValueError(f"unknown strategy id {r['strategy_id']!r}")
            if r.get("schema_version") != SCHEMA_VERSION:
                raise ValueError("row without the current schema_version")
            if r["run_key"] in self.keys or r["strategy_id"] in ids:
                raise StoreError(f"duplicate run_key {r['run_key']!r}: refusing to write it twice")
            ids.append(r["strategy_id"])
        blob = "".join(dumps_json(r) + "\n" for r in rows).encode("utf-8")      # serialise everything BEFORE touching the file
        self._fh.write(blob)
        self._fh.flush()
        os.fsync(self._fh.fileno())
        self.keys.update(r["run_key"] for r in rows)
        done = set(ids) == set(self.expected_ids) and not (self._retry_errors and any(r.get("status") != "ok" for r in rows))
        if done:
            self.complete.add(idx)
        return done

    # ---- reading
    def iter_rows(self) -> Iterator[Dict[str, Any]]:
        """Every complete row currently in the file (streams; the file is not held in memory)."""
        if self._fh is not None:
            self._fh.flush()
        with open(self.dir / RESULTS, "rb") as fh:
            for line in fh:
                if line.endswith(b"\n") and line.strip():
                    yield json.loads(line.decode("utf-8"))

    # ---- derived files
    def write_json(self, name: str, obj: Any) -> None:
        atomic_write_json(self.dir / name, obj)

    def write_text(self, name: str, text: str) -> None:
        atomic_write_text(self.dir / name, text)

    def set_status(self, status: str, **extra: Any) -> None:
        old = json.loads((self.dir / METADATA).read_text(encoding="utf-8"))
        self._update_metadata(old, {"status": status, **extra, **({"completed_utc": utc_now()} if status == "complete" else {})})

    def mark_done(self) -> None:
        atomic_write_text(self.dir / DONE, utc_now() + "\n")
