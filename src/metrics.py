import re
import string

from common import squash

ABSTAIN = re.compile(
    r"insufficient|not (?:provide )?enough|cannot be determined|can't be determined|"
    r"not (?:provided|mentioned|specified)", re.I)


def normalize(text):
    text = text.lower().replace("’", "'").replace("-", " ")
    text = re.sub(r"'s\b", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    return [t for t in text.split() if t not in {"a", "an", "the"}]


def abstained(prediction):
    return bool(ABSTAIN.search(prediction)) and not re.match(r"\W*(yes|no)\b", prediction, re.I)


def verdict(prediction):
    match = re.search(r"\b(yes|no)\b", prediction.lower())
    return match and match.group(1)


def is_correct(prediction, gold, qtype):
    if qtype == "null_query":
        return abstained(prediction)
    if abstained(prediction):
        return False
    if gold in ("Yes", "No"):
        return verdict(prediction) == gold.lower()
    predicted, expected = set(normalize(prediction)), set(normalize(gold))
    return bool(predicted) and (expected <= predicted or predicted <= expected)


def contains(chunk, evidence):
    return chunk["url"] == evidence["url"] and squash(evidence["fact"]) in squash(chunk["text"])


def evidence_hits(chunks, evidence):
    return [any(contains(c, e) for c in chunks) for e in evidence]
