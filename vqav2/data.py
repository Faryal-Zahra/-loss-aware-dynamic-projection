"""VQAv2 adapter: ONE split's record file -> the harness's ``{image, question, answers, answer_type}`` records.

A run uses a ``SplitSource``, which knows the files of its own split only.  Its record file and two CSVs are checked against pinned sha256
values and cross-checked with each other.  A record's index is its position in the file (the order of ``<split>_questions.csv``).

The combined VQAv2 files are read only by the one-time builder (``scripts/build_vqav2_splits.py``), through ``Source``.
Disjointness of the two splits was verified by that builder for exactly the pinned bytes (``vqav2/split_attestation.json``).
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SPLITS = ("dev", "final")
_SELECT_TAG = "ladp-vqav2-select-v1"
MANIFEST_FILES = ("dev_images.csv", "dev_questions.csv", "final_images.csv", "final_questions.csv")
PINNED = {
    "dev_images.csv": "3f1063d6abbae9d921ff046cd3f4edf15a24272a6ac6a99ff6b5ec1dc2681095",
    "dev_questions.csv": "9ec32d6ca6e9e432333c8c6929077e68abacbee6d5ea181baaad75936aaf1779",
    "final_images.csv": "37dd5ec36aaf09e9123a6f63eb9c5600e3d5aed51e41baad22dc59bcc45ef335",
    "final_questions.csv": "dc34807760e7c9ffcfa668d0a0f961b32244cd516719f4b5c355a33b810e6db3",
    "questions": "f34d9c9909dea76700d361baddd63dd47b4494945097459b542d9fe840244811",
    "annotations": "0564650e712b34c246e4ad142894692bf2e45dee8e9cc6ebb2cedbe85731c4bf",
}


class DataError(ValueError):
    """The VQAv2 inputs are not the approved ones or are inconsistent."""


@dataclass(frozen=True)
class Source:
    """The COMBINED inputs (they hold final records).  For the one-time builder only; a run never uses this."""

    split_dir: Path
    questions: Path
    annotations: Path
    images_dir: Path
    exclusions: Path
    pinned: Mapping[str, str] = field(default_factory=lambda: dict(PINNED))

    @classmethod
    def default(cls, root: Path) -> "Source":
        d = root / "data" / "vqav2"
        return cls(root / "research" / "vqav2_split_manifest", d / "v2_OpenEnded_mscoco_val2014_questions.json",
                   d / "v2_mscoco_val2014_annotations.json", root / "data" / "coco" / "train2017", root / "vqav2" / "final_exclusions.json")

    def files(self) -> Dict[str, Path]:
        return {**{n: self.split_dir / n for n in MANIFEST_FILES}, "questions": self.questions, "annotations": self.annotations}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_files(src: Source) -> Dict[str, str]:
    got = {name: sha256(path) for name, path in src.files().items()}
    bad = sorted(n for n, h in got.items() if src.pinned.get(n) != h)
    if bad:
        raise DataError(f"these inputs differ from the approved ones (sha256): {bad}")
    return got


def _csv(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# what a run expects of each split; the same values as vqav2/split_attestation.json (a test keeps them equal)
SPLIT_PINS = {
    "dev": {"sha256": {"records": "07ad96f41230a8cd70a3f18209d95abbf559444fbe440c3827b20c24ba1bccd0",
                       "images_csv": PINNED["dev_images.csv"], "questions_csv": PINNED["dev_questions.csv"]},
            "n_images": 500, "n_questions": 2665,
            "indices_sha256": {"all": "b278c1e2d361fb6e54f6bb5b5aafb24a727746d651caf29ad4e147fdbb4cbcdb",
                               "one_per_image": "da5d84b7cce168cdf87f0302b76cb6c0ebf330ff163976100a73f966b394593c"}},
    "final": {"sha256": {"records": "92dbf672959cec987c196d797364c665fc09ee710967512713391153900c2086",
                         "images_csv": PINNED["final_images.csv"], "questions_csv": PINNED["final_questions.csv"]},
              "n_images": 2417, "n_questions": 12697,
              "indices_sha256": {"all": "fa00d916872f32c282cf751b5940d8083296b12dd6daf22c7bd010901dc6d9b4",
                                 "one_per_image": "4c0d760fa9af063f46d86cf199dd3631ce7817cee5909f61933ff08c47dc6700"}},
}


@dataclass(frozen=True)
class SplitSource:
    """The files of ONE split.  A development source has no exclusion list and names no final file as readable."""
    split: str
    records: Path
    images_csv: Path
    questions_csv: Path
    images_dir: Path
    exclusions: Optional[Path]                  # final only
    sha256: Mapping[str, str]                   # of records, images_csv, questions_csv
    n_images: int
    n_questions: int
    indices_sha256: Mapping[str, str]           # for the selections "all" and "one_per_image"
    protected: Tuple[Path, ...] = ()            # development only: where nothing but ``readable()`` and selected images may be opened

    @classmethod
    def default(cls, root: Path, split: str, pins: Optional[Mapping[str, Any]] = None) -> "SplitSource":
        if split not in SPLITS:
            raise DataError(f"split must be one of {SPLITS}; got {split!r}")
        pins = SPLIT_PINS[split] if pins is None else pins
        manifest, vq = root / "research" / "vqav2_split_manifest", root / "data" / "vqav2"
        exclusions = root / "vqav2" / "final_exclusions.json"
        protected = (vq, root / "data" / "coco", root / "data" / "_zips", manifest, exclusions) if split == "dev" else ()
        return cls(split, vq / "splits" / split / "records.json", manifest / f"{split}_images.csv", manifest / f"{split}_questions.csv",
                   root / "data" / "coco" / "train2017", exclusions if split == "final" else None, dict(pins["sha256"]), pins["n_images"],
                   pins["n_questions"], dict(pins["indices_sha256"]), protected)

    def readable(self) -> Tuple[Path, ...]:
        return (self.records, self.images_csv, self.questions_csv)


def load_split(src: SplitSource) -> List[Dict[str, Any]]:
    """The records of ``src``'s split.  Opens ``src.readable()`` and nothing else."""
    files = {"records": src.records, "images_csv": src.images_csv, "questions_csv": src.questions_csv}
    bad = sorted(n for n, p in files.items() if sha256(p) != src.sha256.get(n))
    if bad:
        raise DataError(f"{src.split}: these files differ from the approved ones (sha256): {bad}")
    records = json.loads(src.records.read_text(encoding="utf-8"))
    images, rows = _csv(src.images_csv), _csv(src.questions_csv)
    ids = [int(r["image_id"]) for r in images]
    if len(set(ids)) != len(ids) or len(ids) != src.n_images or len(records) != src.n_questions or len(rows) != len(records):
        raise DataError(f"{src.split}: image or question counts differ from the expected ones")
    if len({r["question_id"] for r in records}) != len(records):
        raise DataError(f"{src.split}: a question is repeated")
    for r, row in zip(records, rows):
        if (r["question_id"], r["image_id"]) != (int(row["question_id"]), int(row["image_id"])) or r["image"] != f"{r['image_id']:012d}.jpg" \
                or len(r["answers"]) != 10 or ("answer_type" in row and row["answer_type"] != r["answer_type"]):
            raise DataError(f"{src.split}: a record is inconsistent with the split manifest")
    per_image = Counter(r["image_id"] for r in records)
    if set(per_image) != set(ids) or any("n_questions" in m and int(m["n_questions"]) != per_image[int(m["image_id"])] for m in images):
        raise DataError(f"{src.split}: the records do not hold all questions of exactly the split's images")
    return records


def _key(qid: int) -> str:
    return hashlib.sha256(f"{_SELECT_TAG}:{qid}".encode()).hexdigest()


def select(records: Sequence[Mapping[str, Any]], spec: Any, split: str) -> Tuple[int, ...]:
    """``"all"``, ``"one_per_image"`` (one question per image, by sha256) or ``{"images": N}`` (dev only: one question of each of the
    first N images of the split)."""
    if spec == "all":
        return tuple(range(len(records)))
    n: Optional[int] = None
    if isinstance(spec, Mapping):
        if split != "dev" or set(spec) != {"images"} or type(spec["images"]) is not int or spec["images"] < 1:
            raise DataError("{images: N} is a development-only selection with a positive integer N")
        n = spec["images"]
    elif spec != "one_per_image":
        raise DataError(f"select must be 'all', 'one_per_image' or {{images: N}}; got {spec!r}")
    best: Dict[int, int] = {}
    for i, r in enumerate(records):
        j = best.get(r["image_id"])
        if j is None or _key(r["question_id"]) < _key(records[j]["question_id"]):
            best[r["image_id"]] = i
    chosen = list(best.values())                       # in the split's image order
    if n is not None:
        if n > len(chosen):
            raise DataError(f"the split has only {len(chosen)} images")
        chosen = chosen[:n]
    return tuple(sorted(chosen))


def load_exclusions(src: SplitSource) -> Tuple[int, ...]:
    """The images left out of the primary FINAL analysis.  Final source only: development has no exclusion list."""
    if src.split != "final" or src.exclusions is None:
        raise DataError("the exclusion list belongs to the final split")
    d = json.loads(src.exclusions.read_text(encoding="utf-8"))
    ids = d.get("image_ids")
    if d.get("split") != "final" or not isinstance(ids, list) or not ids or any(type(i) is not int for i in ids) or len(set(ids)) != len(ids):
        raise DataError(f"{src.exclusions}: needs split 'final' and a list of unique integer image_ids")
    if not set(ids) <= {int(r["image_id"]) for r in _csv(src.images_csv)}:
        raise DataError("an excluded image is not in the final split")
    return tuple(ids)


def type_counts(records: Sequence[Mapping[str, Any]], indices: Sequence[int]) -> Dict[str, int]:
    return dict(Counter(records[i]["answer_type"] for i in indices))
