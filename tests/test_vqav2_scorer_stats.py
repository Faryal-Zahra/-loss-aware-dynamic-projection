"""CPU tests: VQAv2 normalisation and soft accuracy (expected values are those of the official vqaEval.py), and the paired image-level statistics."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _vqav2_helpers  # noqa: F401  (sys.path)
from vqav2 import scorer as s
from vqav2 import stats


@pytest.mark.parametrize("raw, expected", [
    # punctuation: deleted next to a space, otherwise replaced by a space
    ("yes, it is", "yes it is"), ("t-shirt", "t shirt"), ("(red)", "red"), ("Stop!", "stop"), ("3:30", "3:30"), ("50%", "50%"),
    # periods and numbers
    ("Yes.", "yes"), ("5.", "5"), ("2.5", "2.5"), ("1,000", "1000"), ("two dogs", "2 dogs"), ("None", "0"), ("ten", "10"), ("eleven", "eleven"),
    # articles and whitespace
    ("The cat", "cat"), ("a an the", ""), ("an apple\n", "apple"), ("theater", "theater"),
    # contractions (the capitalised keys of the official table never match lower-cased text)
    ("dont know", "don't know"), ("Isnt it", "isn't it"), ("youre", "you're"), ("Im", "im"), ("somebody'd", "somebodyd"),
])
def test_normalisation(raw, expected):
    assert s.normalise(raw) == expected


@pytest.mark.parametrize("n, acc", [(0, 0.0), (1, 0.3), (2, 0.6), (3, 0.9), (4, 1.0), (10, 1.0)])
def test_soft_accuracy(n, acc):
    answers = ["cat"] * n + [f"other{i}" for i in range(10 - n)]
    assert s.accuracy("cat", answers) == pytest.approx(acc)
    if len(set(answers)) > 1:
        assert s.official_accuracy("cat", answers) == pytest.approx(acc)


def test_unanimous_answers_are_compared_raw_by_the_strict_official_score():
    ten = ["yes"] * 10
    assert s.official_accuracy("Yes", ten) == 0.0 and s.official_accuracy("yes", ten) == 1.0 and s.accuracy("Yes.", ten) == 1.0
    assert s.official_accuracy("Yes", ["yes"] * 9 + ["no"]) == 1.0


def test_exactly_ten_answers_are_required():
    with pytest.raises(ValueError):
        s.accuracy("x", ["x"] * 9)


def _rows(scores, images, seeds=(None,)):
    out = []
    for arm, vals in scores.items():
        for seed in (seeds if arm == "random" else (None,)):
            for q, v in enumerate(vals):
                sid = arm if seed is None else f"{arm}_s{seed}"
                out.append({"strategy_id": sid, "seed": seed, "status": "ok", "run_key": f"{q}|{sid}", "question_id": q, "image_id": images[q],
                            "answer_type": "other", "vqa_acc": v + (0.1 * seed if seed is not None else 0.0)})
    return out


PLAN = {"n_resamples": 2000, "seed": 1, "alpha": 0.05, "primary": {"a": "S", "b": "random"}, "secondary": [{"a": "S", "b": "L"}]}


def test_seeds_are_averaged_and_excluded_images_are_removed_whole():
    images = [1, 1, 2, 2, 3, 3]
    rows = _rows({"S": [1] * 6, "L": [0] * 6, "random": [0] * 6}, images, seeds=(0, 1, 2))
    scores, _, _ = stats.per_arm(rows)
    assert set(scores) == {"S", "L", "random"} and scores["random"][0] == pytest.approx(0.1)
    out = stats.analyse(rows, PLAN, excluded_images=[1])
    assert (out["n_questions"], out["n_images"]) == (4, 2) and out["primary"]["difference"] == pytest.approx(0.9)
    assert out["secondary_holm"][0]["p_holm"] == out["secondary_holm"][0]["p"]


def test_pairs_must_be_complete():
    rows = _rows({"S": [1, 1], "L": [0, 0], "random": [0, 0]}, [1, 2])
    with pytest.raises(stats.AnalysisError):
        stats.per_arm(rows[:-1])
    rows[0]["status"] = "oom"
    with pytest.raises(stats.AnalysisError):
        stats.per_arm(rows)


def test_resampling_keeps_the_questions_of_an_image_together():
    # 20 images x 10 identical questions: the evidence is 20 images, not 200 questions
    rng = np.random.default_rng(0)
    per_image = rng.integers(0, 2, 20)
    a = {q: float(per_image[q // 10]) for q in range(200)}
    b = {q: 0.0 for q in a}
    kw = dict(n_resamples=3000, seed=3)
    clustered = stats.paired(a, b, {q: q // 10 for q in a}, **kw)
    independent = stats.paired(a, b, {q: q for q in a}, **kw)
    assert clustered["n_images"] == 20 and clustered["difference"] == independent["difference"]
    assert clustered["ci_high"] - clustered["ci_low"] > 2 * (independent["ci_high"] - independent["ci_low"])


def test_no_difference_and_clear_difference():
    image = {q: q for q in range(40)}
    zero = {q: 0.0 for q in image}
    one = {q: 1.0 for q in image}
    same = stats.paired(zero, zero, image, n_resamples=500, seed=0)
    assert (same["difference"], same["ci_low"], same["ci_high"], same["p"]) == (0.0, 0.0, 0.0, 1.0)
    clear = stats.paired(one, zero, image, n_resamples=2000, seed=0)
    assert clear["p"] < 0.01 and clear["ci_low"] == 1.0
    assert clear == stats.paired(one, zero, image, n_resamples=2000, seed=0)          # reproducible


def test_holm():
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.holm([0.9, 0.8]) == [1.0, 1.0]
