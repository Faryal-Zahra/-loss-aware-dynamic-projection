"""One-time builder: separate development and final VQAv2 record files from the combined validation files.  CPU, standard library only.

    python scripts/build_vqav2_splits.py

Reads the four split CSVs and the two combined VQAv2 files (this includes final records).  Writes, never overwriting:

    data/vqav2/splits/dev/records.json
    data/vqav2/splits/final/records.json
    vqav2/split_attestation.json          hashes, counts and check results only: no question text, answers or ids

Everything is checked before anything is written.  Nothing printed or attested contains a question, an answer or an id: a failure names the
check and how many records broke it.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vqav2 import data  # noqa: E402

SPLITS = data.SPLITS
EXPECTED = {"dev": {"images": 500, "questions": 2665}, "final": {"images": 2417, "questions": 12697}}


class CheckFailed(RuntimeError):
    """A verification failed.  The message holds no record content."""


class Checks:
    def __init__(self) -> None:
        self.passed = []

    def __call__(self, name: str, n_bad: int) -> None:
        if n_bad:
            raise CheckFailed(f"check failed: {name} ({n_bad} case(s))")
        self.passed.append(name)


def _read_csv(path: Path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _by_question(path: Path, key: str, check: Checks):
    items = json.loads(path.read_text(encoding="utf-8"))[key]
    out = {x["question_id"]: x for x in items}
    check(f"{key}: question ids unique in the combined file", len(items) - len(out))
    return out


def _dump(records) -> bytes:
    return (json.dumps(records, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def build(source: data.Source, out_dir: Path, attestation: Path, expected=EXPECTED) -> dict:
    outputs = {s: out_dir / s / "records.json" for s in SPLITS}
    existing = [p for p in (out_dir, *outputs.values(), attestation) if p.exists()]
    if existing:
        raise CheckFailed(f"refusing to overwrite: {', '.join(str(p) for p in existing)}")

    check = Checks()
    inputs = {n: data.sha256(p) for n, p in source.files().items()}
    check("inputs match the pinned sha256", sum(source.pinned.get(n) != h for n, h in inputs.items()))

    questions = _by_question(source.questions, "questions", check)
    annotations = _by_question(source.annotations, "annotations", check)
    check("every question has exactly one annotation", len(set(questions) ^ set(annotations)))

    images, rows = {}, {}
    for s in SPLITS:
        image_rows = _read_csv(source.split_dir / f"{s}_images.csv")
        images[s] = {int(r["image_id"]): r for r in image_rows}
        check(f"{s}: image ids unique", len(image_rows) - len(images[s]))
        rows[s] = _read_csv(source.split_dir / f"{s}_questions.csv")
        check(f"{s}: question ids unique", len(rows[s]) - len({r["question_id"] for r in rows[s]}))
    check("splits share no image", len(set(images["dev"]) & set(images["final"])))
    check("splits share no question", len({r["question_id"] for r in rows["dev"]} & {r["question_id"] for r in rows["final"]}))

    records = {}
    for s in SPLITS:
        out, bad_assign, bad_answers, bad_type = [], 0, 0, 0
        for r in rows[s]:
            qid, iid = int(r["question_id"]), int(r["image_id"])
            q, a = questions.get(qid), annotations.get(qid)
            if q is None or a is None or iid not in images[s] or q["image_id"] != iid or a["image_id"] != iid:
                bad_assign += 1
                continue
            answers = [x.get("answer") for x in a["answers"]]
            bad_answers += len(answers) != 10 or not all(isinstance(x, str) and x.strip() for x in answers) or not str(q["question"]).strip()
            bad_type += "answer_type" in r and r["answer_type"] != a["answer_type"]
            out.append({"image": f"{iid:012d}.jpg", "image_id": iid, "question_id": qid, "question": q["question"], "answers": answers,
                        "answer_type": a["answer_type"]})
        check(f"{s}: every listed question belongs to its image and to this split", bad_assign)
        check(f"{s}: every record has a question and 10 non-empty answers", bad_answers)
        check(f"{s}: answer types match the manifest", bad_type)
        # completeness is decided from the COMBINED file: all questions of a split image, and only those
        of_images = {qid for qid, q in questions.items() if q["image_id"] in images[s]}
        check(f"{s}: all questions of its images are present, no other", len(of_images ^ {r["question_id"] for r in out}))
        per_image = Counter(r["image_id"] for r in out)
        check(f"{s}: every image has at least one question", len(set(images[s]) - set(per_image)))
        check(f"{s}: per-image question counts match the manifest",
              sum("n_questions" in m and int(m["n_questions"]) != per_image[i] for i, m in images[s].items()))
        check(f"{s}: expected image and question counts",
              int(len(images[s]) != expected[s]["images"]) + int(len(out) != expected[s]["questions"]))
        records[s] = out

    out_dir.mkdir(parents=True)
    for s in SPLITS:
        outputs[s].parent.mkdir()
        with open(outputs[s], "xb") as fh:
            fh.write(_dump(records[s]))

    # read back what is on disk and verify it again, independently of the objects used to write it
    back = {s: json.loads(outputs[s].read_text(encoding="utf-8")) for s in SPLITS}
    for s in SPLITS:
        check(f"{s}: file read back keeps the manifest order",
              int([(r["question_id"], r["image_id"]) for r in back[s]] != [(int(r["question_id"]), int(r["image_id"])) for r in rows[s]]))
        check(f"{s}: file read back equals the combined source, field by field",
              sum(r["question"] != questions[r["question_id"]]["question"]
                  or r["answers"] != [x["answer"] for x in annotations[r["question_id"]]["answers"]]
                  or r["answer_type"] != annotations[r["question_id"]]["answer_type"]
                  or r["image"] != f"{questions[r['question_id']]['image_id']:012d}.jpg" for r in back[s]))
    check("files read back share no image", len({r["image_id"] for r in back["dev"]} & {r["image_id"] for r in back["final"]}))
    check("files read back share no question", len({r["question_id"] for r in back["dev"]} & {r["question_id"] for r in back["final"]}))
    check("inputs unchanged after building", sum(data.sha256(p) != inputs[n] for n, p in source.files().items()))

    doc = {
        "builder": "scripts/build_vqav2_splits.py", "builder_sha256": data.sha256(Path(__file__)),
        "inputs_sha256": inputs,
        "outputs": {s: {
            "file": f"splits/{s}/records.json", "sha256": data.sha256(outputs[s]), "bytes": outputs[s].stat().st_size,
            "images": len({r["image_id"] for r in back[s]}), "questions": len(back[s]),
            "answers": sum(len(r["answers"]) for r in back[s]),
            "answer_types": dict(sorted(Counter(r["answer_type"] for r in back[s]).items())),
            # hashes of record POSITIONS (as in src.eval_metadata.indices_hash), not of ids
            "indices_sha256": {k: hashlib.sha256(",".join(map(str, data.select(back[s], k, s))).encode("ascii")).hexdigest()
                               for k in ("all", "one_per_image")},
        } for s in SPLITS},
        "combined_questions": len(questions), "combined_questions_in_neither_split": len(questions) - sum(len(back[s]) for s in SPLITS),
        "checks_passed": check.passed,
    }
    with open(attestation, "x", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, indent=2)
        fh.write("\n")
    return doc


def main(argv=None) -> int:
    argparse.ArgumentParser(description=__doc__.split("\n\n")[0]).parse_args(argv)
    try:
        doc = build(data.Source.default(ROOT), ROOT / "data" / "vqav2" / "splits", ROOT / "vqav2" / "split_attestation.json")
    except CheckFailed as e:
        print(e, file=sys.stderr)
        return 1
    except Exception as e:                      # the message or traceback of an unexpected error could quote a record
        print(f"unexpected {type(e).__name__} (details withheld)", file=sys.stderr)
        return 2
    for s, o in doc["outputs"].items():
        print(f"{s}: {o['images']} images, {o['questions']} questions, {o['answers']} answers, types {o['answer_types']}, "
              f"{o['bytes']} bytes, sha256 {o['sha256']}")
    print(f"combined questions {doc['combined_questions']}, in neither split {doc['combined_questions_in_neither_split']}")
    print(f"checks passed: {len(doc['checks_passed'])}")
    for c in doc["checks_passed"]:
        print(f"  PASS {c}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
