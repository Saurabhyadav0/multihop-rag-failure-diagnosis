import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from decomposition import interleave, parse_plan
from metrics import abstained, evidence_hits, is_correct
from prompts import question_form
from run_experiment import final_answer


@pytest.mark.parametrize("prediction, gold, qtype, expected", [
    ("Yes, both do.", "Yes", "comparison_query", True),
    ("No", "Yes", "comparison_query", False),
    ("Insufficient Information", "No", "temporal_query", False),
    ("Bankman-Fried", "Sam Bankman-Fried", "inference_query", True),
    ("Sam Altman", "Sam Bankman-Fried", "inference_query", False),
    ("The company is Google.", "Google", "inference_query", True),
    ("Insufficient Information.", "Insufficient information.", "null_query", True),
    ("Google", "Insufficient information.", "null_query", False),
    ("", "Insufficient information.", "null_query", False),
])
def test_is_correct(prediction, gold, qtype, expected):
    assert is_correct(prediction, gold, qtype) is expected


def test_explained_no_is_not_an_abstention():
    assert not abstained("No, this is not mentioned in either article")


def test_evidence_must_come_from_the_right_article():
    evidence = [{"url": "a", "fact": "Sales rose  10%."}]
    assert evidence_hits([{"url": "a", "text": "Intro. Sales rose 10%. End."}], evidence) == [True]
    assert evidence_hits([{"url": "b", "text": "Sales rose 10%."}], evidence) == [False]


def test_plan_stops_at_blank_line():
    plan = parse_plan("Wired | ANY | layoffs\nReuters | 2023-01-02 | revenue\n\nBloomberg | ANY | invented")
    assert [p["source"] for p in plan] == ["Wired", "Reuters"]


def test_interleave_is_balanced_and_unique():
    assert interleave([[1, 2, 3], [1, 4, 5]], 4) == [1, 2, 4, 3]


def test_question_form():
    assert question_form("Which company, as reported by Wired, is fined?") == "entity"
    assert question_form("After the Wired report, did the policy change?") == "yes_no"


def test_final_answer():
    assert final_answer("Step 1. [1] x\nFinal answer: Yes\n") == "Yes"
