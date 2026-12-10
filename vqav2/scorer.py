"""VQAv2 answer normalisation and soft accuracy.

Port of ``PythonEvaluationTools/vqaEvaluation/vqaEval.py`` from https://github.com/GT-Vision-Lab/VQA (Python 2), including its quirks.
Copyright (c) 2014, Aishwarya Agrawal.  All rights reserved.  Redistributed under the Simplified BSD License of that repository
(redistributions must retain this notice; the software is provided "as is", without warranty of any kind).

Two scores are provided:

* ``accuracy``         PRIMARY.  The official normalisation applied to EVERY question.
* ``official_accuracy``  exactly what ``vqaEval.py`` does: normalisation only when the 10 human answers differ; otherwise the raw strings are
  compared (case-sensitive), so e.g. "Yes" scores 0 against ten times "yes".
"""
from __future__ import annotations

import re
from typing import List, Sequence

CONTRACTIONS = {
    'aint': "ain't", 'arent': "aren't", 'cant': "can't", 'couldve': "could've", 'couldnt': "couldn't", "couldn'tve": "couldn't've",
    "couldnt've": "couldn't've", 'didnt': "didn't", 'doesnt': "doesn't", 'dont': "don't", 'hadnt': "hadn't", "hadnt've": "hadn't've",
    "hadn'tve": "hadn't've", 'hasnt': "hasn't", 'havent': "haven't", 'hed': "he'd", "hed've": "he'd've", "he'dve": "he'd've", 'hes': "he's",
    'howd': "how'd", 'howll': "how'll", 'hows': "how's", "Id've": "I'd've", "I'dve": "I'd've", 'Im': "I'm", 'Ive': "I've", 'isnt': "isn't",
    'itd': "it'd", "itd've": "it'd've", "it'dve": "it'd've", 'itll': "it'll", "let's": "let's", 'maam': "ma'am", 'mightnt': "mightn't",
    "mightnt've": "mightn't've", "mightn'tve": "mightn't've", 'mightve': "might've", 'mustnt': "mustn't", 'mustve': "must've",
    'neednt': "needn't", 'notve': "not've", 'oclock': "o'clock", 'oughtnt': "oughtn't", "ow's'at": "'ow's'at", "'ows'at": "'ow's'at",
    "'ow'sat": "'ow's'at", 'shant': "shan't", "shed've": "she'd've", "she'dve": "she'd've", "she's": "she's", 'shouldve': "should've",
    'shouldnt': "shouldn't", "shouldnt've": "shouldn't've", "shouldn'tve": "shouldn't've", "somebody'd": 'somebodyd',
    "somebodyd've": "somebody'd've", "somebody'dve": "somebody'd've", 'somebodyll': "somebody'll", 'somebodys': "somebody's",
    'someoned': "someone'd", "someoned've": "someone'd've", "someone'dve": "someone'd've", 'someonell': "someone'll",
    'someones': "someone's", 'somethingd': "something'd", "somethingd've": "something'd've", "something'dve": "something'd've",
    'somethingll': "something'll", 'thats': "that's", 'thered': "there'd", "thered've": "there'd've", "there'dve": "there'd've",
    'therere': "there're", 'theres': "there's", 'theyd': "they'd", "theyd've": "they'd've", "they'dve": "they'd've", 'theyll': "they'll",
    'theyre': "they're", 'theyve': "they've", 'twas': "'twas", 'wasnt': "wasn't", "wed've": "we'd've", "we'dve": "we'd've", 'weve': "we've",
    'werent': "weren't", 'whatll': "what'll", 'whatre': "what're", 'whats': "what's", 'whatve': "what've", 'whens': "when's",
    'whered': "where'd", 'wheres': "where's", 'whereve': "where've", 'whod': "who'd", "whod've": "who'd've", "who'dve": "who'd've",
    'wholl': "who'll", 'whos': "who's", 'whove': "who've", 'whyll': "why'll", 'whyre': "why're", 'whys': "why's", 'wont': "won't",
    'wouldve': "would've", 'wouldnt': "wouldn't", "wouldnt've": "wouldn't've", "wouldn'tve": "wouldn't've", 'yall': "y'all",
    "yall'll": "y'all'll", "y'allll": "y'all'll", "yall'd've": "y'all'd've", "y'alld've": "y'all'd've", "y'all'dve": "y'all'd've",
    'youd': "you'd", "youd've": "you'd've", "you'dve": "you'd've", 'youll': "you'll", 'youre': "you're", 'youve': "you've",}
NUMBERS = {"none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8",
           "nine": "9", "ten": "10"}
ARTICLES = ("a", "an", "the")
# "(?!<=\d)" is the official expression as written (a lookahead, not the lookbehind it resembles); kept for fidelity
_PERIOD = re.compile(r"(?!<=\d)(\.)(?!\d)")
_COMMA = re.compile(r"(\d)(\,)(\d)")
PUNCT = (";", "/", "[", "]", '"', "{", "}", "(", ")", "=", "+", "\\", "_", "-", ">", "<", "@", "`", ",", "?", "!")


def clean(text: str) -> str:
    return text.replace("\n", " ").replace("\t", " ").strip()


def process_punctuation(text: str) -> str:
    out = text
    for p in PUNCT:
        if (p + " " in text or " " + p in text) or _COMMA.search(text) is not None:
            out = out.replace(p, "")
        else:
            out = out.replace(p, " ")
    # the official code passes re.UNICODE in the position of ``count``, so at most 32 periods are removed
    return _PERIOD.sub("", out, count=int(re.UNICODE))


def process_digit_article(text: str) -> str:
    words = [NUMBERS.get(w, w) for w in text.lower().split()]
    return " ".join(CONTRACTIONS.get(w, w) for w in words if w not in ARTICLES)


def normalise(text: str) -> str:
    return process_digit_article(process_punctuation(clean(text)))


def _soft(pred: str, answers: Sequence[str]) -> float:
    """Mean over the leave-one-annotator-out subsets of min(1, matches / 3)."""
    n = len(answers)
    total = sum(answers[j] == pred for j in range(n))
    return sum(min(1.0, (total - (answers[i] == pred)) / 3.0) for i in range(n)) / n


def _check(answers: Sequence[str]) -> List[str]:
    if len(answers) != 10 or not all(isinstance(a, str) for a in answers):
        raise ValueError(f"VQAv2 scoring needs exactly 10 answer strings; got {len(answers)}")
    return [clean(a) for a in answers]


def accuracy(pred: str, answers: Sequence[str]) -> float:
    gts = _check(answers)
    return _soft(normalise(pred), [normalise(a) for a in gts])


def official_accuracy(pred: str, answers: Sequence[str]) -> float:
    gts, p = _check(answers), clean(pred)
    if len(set(gts)) > 1:
        gts, p = [normalise(a) for a in gts], normalise(p)
    return _soft(p, gts)


def any_match(pred: str, answers: Sequence[str]) -> bool:
    p = normalise(pred)
    return any(normalise(a) == p for a in answers)
