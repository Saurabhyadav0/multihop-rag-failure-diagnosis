"""Run one or more experimental conditions on a question split and store question-level results."""
import argparse

from common import CONFIG, RESULTS, ROOT, read_json, write_json
from decomposition import decomposed_search
from llm import LLM
from metrics import abstained, evidence_hits, is_correct
from prompts import BASELINE, evidence_check, format_context
from retrieval import Retriever, contains

K = CONFIG["retrieval"]["top_k"]
CONDITIONS = [
    "no_context", "baseline", "oracle", "gold_in_context",
    "decomposition_only", "evidence_check_only", "improved", "oracle_evidence_check",
    "gold_removed", "gold_removed_evidence_check",
]
NEEDS_GOLD = {"oracle", "gold_in_context", "oracle_evidence_check", "gold_removed", "gold_removed_evidence_check"}


def gold_facts(question):
    return [{**e, "text": e["fact"], "id": f"gold-{i}"} for i, e in enumerate(question["evidence"])]


def insert_gold(passages, question, chunks):
    """Replace the lowest-ranked distractors with the gold chunks that retrieval missed."""
    passages = list(passages)
    for evidence in question["evidence"]:
        if any(contains(p, evidence) for p in passages):
            continue
        gold = next(c for c in chunks if contains(c, evidence))
        slot = max(i for i, p in enumerate(passages)
                   if not any(contains(p, e) for e in question["evidence"]))
        passages[slot] = gold
    return passages


def final_answer(text):
    marker = text.lower().rfind("final answer:")
    lines = (text[marker + len("final answer:"):] if marker >= 0 else text).strip().splitlines()
    if not lines:
        return ""
    return lines[0].strip() if marker >= 0 else lines[-1].strip()


class Pipeline:
    def __init__(self):
        self.retriever = Retriever()
        self.llm = LLM()
        self.decomposed = {}

    def retrieve(self, question, condition):
        text = question["question"]
        if condition == "no_context":
            return [], {}
        if condition in ("oracle", "oracle_evidence_check"):
            return gold_facts(question), {}
        if condition in ("improved", "decomposition_only"):
            if question["id"] not in self.decomposed:
                self.decomposed[question["id"]] = decomposed_search(text, self.llm, self.retriever, K)
            passages, plan = self.decomposed[question["id"]]
            return passages, {"plan": plan}
        method = CONFIG["retrieval"]["baseline_method"]
        if condition in ("gold_removed", "gold_removed_evidence_check"):
            ranked = self.retriever.search(text, CONFIG["retrieval"]["candidates"], method)
            return [p for p in ranked if not any(contains(p, e) for e in question["evidence"])][:K], {}
        passages = self.retriever.search(text, K, method)
        if condition == "gold_in_context":
            passages = insert_gold(passages, question, self.retriever.chunks)
        return passages, {}

    def run(self, question, condition):
        passages, trace = self.retrieve(question, condition)
        context = format_context(passages)
        if condition in ("improved", "evidence_check_only", "oracle_evidence_check", "gold_removed_evidence_check"):
            output = self.llm(evidence_check(question["question"], context),
                              CONFIG["generation"]["max_tokens_evidence_check"])
            return passages, final_answer(output), {**trace, "reasoning": output}
        return passages, self.llm(BASELINE.format(question=question["question"], context=context)), trace


def record(question, passages, prediction, trace):
    hits = evidence_hits(passages, question["evidence"])
    return {
        "id": question["id"],
        "type": question["type"],
        "question": question["question"],
        "gold_answer": question["answer"],
        "prediction": prediction,
        "correct": is_correct(prediction, question["answer"], question["type"]),
        "abstained": abstained(prediction),
        "evidence_required": len(hits),
        "evidence_hits": hits,
        "passages": [{k: p[k] for k in ("id", "source", "date", "title", "url")} for p in passages],
        **trace,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "eval"], required=True)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=CONDITIONS)
    args = parser.parse_args()
    questions = read_json(ROOT / "data" / f"{args.split}.json")
    pipeline = Pipeline()
    for condition in args.conditions:
        path = RESULTS / args.split / "conditions" / f"{condition}.json"
        rows = read_json(path) if path.exists() else []
        done = {r["id"] for r in rows}
        for q in questions:
            if q["id"] in done or (condition in NEEDS_GOLD and not q["evidence"]):
                continue
            rows.append(record(q, *pipeline.run(q, condition)))
            if len(rows) % 20 == 0:
                write_json(path, rows)
        write_json(path, rows)
        print(f"{condition}: {sum(r['correct'] for r in rows)}/{len(rows)} correct", flush=True)


if __name__ == "__main__":
    main()
