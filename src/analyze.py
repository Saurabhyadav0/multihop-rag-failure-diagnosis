"""Compute metrics, paired tests and failure attribution from the question-level results."""
import argparse
import csv
from collections import Counter

import numpy as np
from scipy.stats import binomtest

from common import CONFIG, RESULTS, ROOT, TYPES, read_json, write_json
from metrics import normalize, verdict

ANSWERABLE = TYPES[:3]
PAIRS = [
    ("baseline", "oracle"),
    ("baseline", "gold_in_context"),
    ("gold_in_context", "oracle"),
    ("baseline", "decomposition_only"),
    ("baseline", "evidence_check_only"),
    ("baseline", "improved"),
    ("evidence_check_only", "improved"),
    ("oracle", "oracle_evidence_check"),
    ("gold_removed", "gold_removed_evidence_check"),
    ("gold_removed", "baseline"),
    ("gold_removed_evidence_check", "evidence_check_only"),
    ("baseline", "source_indexed"),
    ("source_indexed", "improved"),
    ("evidence_check_only", "source_indexed_evidence_check"),
    ("source_indexed_evidence_check", "improved"),
]


def mean(values):
    values = list(values)
    return round(float(np.mean(values)), 6) if values else None


def interval(values, draws=10000):
    values = np.array(list(values), dtype=float)
    rng = np.random.default_rng(CONFIG["seed"])
    samples = values[rng.integers(0, len(values), (draws, len(values)))].mean(axis=1)
    return [round(float(x), 6) for x in np.percentile(samples, [2.5, 97.5])]


def complete(row):
    return bool(row["evidence_hits"]) and all(row["evidence_hits"])


def yes_no_answered(rows, qtype):
    """Among questions given a Yes or No, how many are right; guessing gives half."""
    answered = [r["correct"] for r in rows if r["type"] == qtype and not r["abstained"] and verdict(r["prediction"])]
    return {"correct": sum(answered), "answered": len(answered)}


def outcome(row):
    if row["correct"]:
        return "correct"
    if row["abstained"]:
        return "refused"
    if row["gold_answer"] in ("Yes", "No"):
        return "wrong verdict" if verdict(row["prediction"]) else "no verdict"
    return "wrong name"


def accept_missing_verdicts(rows):
    """Best case for a condition: count every yes/no question answered with neither word as correct."""
    return [{**r, "correct": r["correct"] or outcome(r) == "no verdict"} for r in rows]


def singular_words(text):
    return {word.removesuffix("s") for word in normalize(text.replace("/", " "))}


def accept_plural_variants(rows):
    """Also accept a name that differs from the reference only by a plural or a slash, such as Sportsbook."""
    out = []
    for r in rows:
        correct = r["correct"]
        if r["type"] == "inference_query" and not r["abstained"]:
            predicted, expected = singular_words(r["prediction"]), singular_words(r["gold_answer"])
            correct = correct or bool(predicted) and (expected <= predicted or predicted <= expected)
        out.append({**r, "correct": correct})
    return out


def missing_final_answers(rows):
    """Evidence-check outputs that hit the token limit before the final answer."""
    cut = [r["correct"] for r in rows if "Final answer:" not in r["reasoning"]]
    return {"n": len(cut), "correct": sum(cut)}


def new_article_accuracy(results):
    """Evaluation accuracy on the questions whose evidence articles never occur in development."""
    dev, evaluation = (read_json(ROOT / "data" / f"{split}.json") for split in ("dev", "eval"))
    seen = {e["url"] for q in dev for e in q["evidence"]}
    new = {q["id"] for q in evaluation if not any(e["url"] in seen for e in q["evidence"])}
    out = {}
    for name, rows in results.items():
        correct = [r["correct"] for r in rows if r["id"] in new]
        out[name] = {"n": len(correct), "accuracy": mean(correct)}
    return out


def summarize(rows):
    answerable = [r for r in rows if r["type"] in ANSWERABLE]
    null = [r for r in rows if r["type"] == "null_query"]
    required = sum(r["evidence_required"] for r in answerable)
    return {
        "n": len(rows),
        "accuracy": mean(r["correct"] for r in rows),
        "accuracy_ci95": interval(r["correct"] for r in rows),
        "accuracy_answerable": mean(r["correct"] for r in answerable),
        "accuracy_by_type": {t: mean(r["correct"] for r in rows if r["type"] == t) for t in TYPES},
        "yes_no_answered": {t: yes_no_answered(rows, t) for t in ("comparison_query", "temporal_query")},
        "evidence_recall": round(sum(sum(r["evidence_hits"]) for r in answerable) / required, 6),
        "evidence_completeness": mean(complete(r) for r in answerable),
        "completeness_by_type": {t: mean(complete(r) for r in answerable if r["type"] == t) for t in ANSWERABLE},
        "accuracy_when_complete": mean(r["correct"] for r in answerable if complete(r)),
        "accuracy_when_incomplete": mean(r["correct"] for r in answerable if not complete(r)),
        "null_abstention": mean(r["abstained"] for r in null),
        "false_abstention": mean(r["abstained"] for r in answerable),
        "false_abstention_by_type": {t: mean(r["abstained"] for r in answerable if r["type"] == t) for t in ANSWERABLE},
    }


def paired(first, second):
    a, b = ({r["id"]: r["correct"] for r in rows} for rows in (first, second))
    ids = sorted(a.keys() & b.keys())
    gained = sum(b[i] and not a[i] for i in ids)
    lost = sum(a[i] and not b[i] for i in ids)
    p = binomtest(gained, gained + lost, 0.5).pvalue if gained + lost else 1.0
    delta = [b[i] - a[i] for i in ids]
    return {"n": len(ids), "gained": gained, "lost": lost, "difference": mean(delta),
            "difference_ci95": interval(delta), "mcnemar_p": round(float(p), 5)}


def compare(results, types):
    """Paired tests on the given question types, for every pair whose conditions both cover them."""
    out = {}
    for first, second in PAIRS:
        a, b = ([r for r in results.get(name, []) if r["type"] in types] for name in (first, second))
        if a and b:
            out[f"{first} -> {second}"] = paired(a, b)
    return out


def attribute(row, oracle, gold_in_context):
    """Name the first repair that turns a wrong baseline answer into a correct one."""
    if row["type"] == "null_query":
        return "unsupported answer"
    if not oracle[row["id"]]["correct"]:
        return "generation"
    if gold_in_context[row["id"]]["correct"]:
        return "retrieval"
    return "interaction"


def failure_table(results):
    oracle = {r["id"]: r for r in results["oracle"]}
    in_context = {r["id"]: r for r in results["gold_in_context"]}
    improved = {r["id"]: r for r in results["improved"]}
    rows = []
    for r in results["baseline"]:
        if r["correct"]:
            continue
        rows.append({
            "id": r["id"], "type": r["type"], "category": attribute(r, oracle, in_context),
            "evidence_complete": complete(r), "abstained": r["abstained"],
            "gold_answer": r["gold_answer"], "baseline": r["prediction"],
            "oracle": oracle[r["id"]]["prediction"] if r["id"] in oracle else None,
            "gold_in_context": in_context[r["id"]]["prediction"] if r["id"] in in_context else None,
            "improved": improved[r["id"]]["prediction"],
            "fixed_by_improved": improved[r["id"]]["correct"],
        })
    return rows


def count_failures(failures):
    def by_category(rows):
        return dict(Counter(f["category"] for f in rows))

    return {
        "total": len(failures),
        "by_category": by_category(failures),
        "by_type": {t: by_category(f for f in failures if f["type"] == t) for t in TYPES},
        "fixed_by_category": by_category(f for f in failures if f["fixed_by_improved"]),
        "incomplete_evidence": by_category(f for f in failures if not f["evidence_complete"]),
    }


def generation_outcomes(results, failures):
    ids = {f["id"] for f in failures if f["category"] == "generation"}
    return {name: dict(Counter(outcome(r) for r in results[name] if r["id"] in ids))
            for name in ("oracle", "oracle_evidence_check")}


def export_csv(results, path):
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["condition", "id", "type", "question", "gold_answer", "prediction", "correct", "abstained",
                         "evidence_required", "evidence_retrieved", "evidence_complete", "retrieved_chunks"])
        for condition, rows in results.items():
            for r in rows:
                writer.writerow([condition, r["id"], r["type"], r["question"], r["gold_answer"], r["prediction"],
                                 r["correct"], r["abstained"], r["evidence_required"], sum(r["evidence_hits"]),
                                 complete(r), " ".join(p["id"] for p in r["passages"])])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "eval"], required=True)
    split = parser.parse_args().split
    folder = RESULTS / split
    results = {p.stem: read_json(p) for p in sorted((folder / "conditions").glob("*.json"))}
    failures = failure_table(results)
    summary = {
        "conditions": {name: summarize(rows) for name, rows in results.items()},
        "paired": compare(results, TYPES),
        "paired_answerable": compare(results, ANSWERABLE),
        "paired_null": compare(results, ["null_query"]),
        "baseline_missing_verdicts_accepted -> improved": paired(
            accept_missing_verdicts(results["baseline"]), results["improved"]),
        "plural_variants_accepted": {
            "correct": {name: sum(r["correct"] for r in accept_plural_variants(results[name]))
                        for name in ("baseline", "improved")},
            "baseline -> improved": paired(*(accept_plural_variants(results[c]) for c in ("baseline", "improved")))},
        "missing_final_answers": {
            name: missing_final_answers(rows) for name, rows in results.items() if "reasoning" in rows[0]},
        "generation_failure_outcomes": generation_outcomes(results, failures),
        "failures": count_failures(failures),
    }
    if split == "eval":
        summary["accuracy_new_articles_only"] = new_article_accuracy(results)
    write_json(folder / "summary.json", summary)
    write_json(folder / "failures.json", failures)
    export_csv(results, folder / "question_level_results.csv")
    for name, s in summary["conditions"].items():
        print(f"{name:28s} acc {s['accuracy']:.3f} {s['accuracy_ci95']} types {list(s['accuracy_by_type'].values())} "
              f"R {s['evidence_recall']} C {s['evidence_completeness']} null-abst {s['null_abstention']} "
              f"false-abst {s['false_abstention']}")
    for key in ("paired", "paired_answerable", "paired_null"):
        for name, row in summary[key].items():
            print(key, name, row)
    print(summary["failures"])


if __name__ == "__main__":
    main()
