"""A synthetic VQAv2-like project (6 dev + 12 final images, 2-3 questions each), laid out like the real one, for the CPU tests.

Combined files and CSVs are generated; the split record files are made by the real one-time builder.  Every final question carries a marker."""
import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _eval_helpers import photo  # noqa: E402
from vqav2 import data  # noqa: E402

_spec = importlib.util.spec_from_file_location("build_vqav2_splits", ROOT / "scripts" / "build_vqav2_splits.py")
builder = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(builder)

DEV, FINAL = list(range(101, 107)), list(range(201, 213))
EXCLUDED = [201, 202]
MARKER = "FINAL-SENTINEL"


@dataclass
class Project:
    root: Path
    pins: dict

    def source(self, split: str) -> data.SplitSource:
        return data.SplitSource.default(self.root, split, self.pins[split])

    def repin(self) -> None:
        for split in data.SPLITS:
            s = self.source(split)
            self.pins[split]["sha256"] = {"records": data.sha256(s.records), "images_csv": data.sha256(s.images_csv),
                                          "questions_csv": data.sha256(s.questions_csv)}

    def combined(self):
        d = self.root / "data" / "vqav2"
        return [d / "q.json", d / "a.json"]

    def final_files(self):
        s = self.source("final")
        return [s.records, s.images_csv, s.questions_csv, s.exclusions, *self.combined()]


def make_project(tmp: Path) -> Project:
    d, img, man = tmp / "data" / "vqav2", tmp / "data" / "coco" / "train2017", tmp / "research" / "vqav2_split_manifest"
    for p in (d, img, man, tmp / "vqav2"):
        p.mkdir(parents=True, exist_ok=True)
    questions, annotations, n = [], [], {}
    for split, ids in (("dev", DEV), ("final", FINAL)):
        rows = []
        for i in ids:
            photo(i).save(img / f"{i:012d}.jpg")
            for k in range(2 + i % 2):
                q = i * 100 + k
                questions.append({"question_id": q, "image_id": i, "question": f"how many {MARKER if split == 'final' else ''}{q}?"})
                annotations.append({"question_id": q, "image_id": i, "answer_type": ["yes/no", "number", "other"][q % 3],
                                    "answers": [{"answer": "yes", "answer_id": j} for j in range(1, 11)]})
                rows.append((q, i))
        n[split] = {"images": len(ids), "questions": len(rows)}
        (man / f"{split}_images.csv").write_text("image_id\n" + "".join(f"{i}\n" for i in ids), encoding="utf-8")
        (man / f"{split}_questions.csv").write_text("question_id,image_id\n" + "".join(f"{q},{i}\n" for q, i in rows), encoding="utf-8")
    (d / "q.json").write_text(json.dumps({"questions": questions}), encoding="utf-8")
    (d / "a.json").write_text(json.dumps({"annotations": annotations}), encoding="utf-8")
    (tmp / "vqav2" / "final_exclusions.json").write_text(json.dumps({"split": "final", "image_ids": EXCLUDED}), encoding="utf-8")
    src = data.Source(man, d / "q.json", d / "a.json", img, tmp / "vqav2" / "final_exclusions.json", {})
    src = data.Source(man, src.questions, src.annotations, img, src.exclusions, {k: data.sha256(p) for k, p in src.files().items()})
    doc = builder.build(src, d / "splits", tmp / "vqav2" / "split_attestation.json", n)
    project = Project(tmp, {s: {"sha256": {}, "n_images": n[s]["images"], "n_questions": n[s]["questions"],
                                "indices_sha256": doc["outputs"][s]["indices_sha256"]} for s in data.SPLITS})
    project.repin()
    return project
