"""Run one or more experimental conditions on a question split and store question-level results."""
import argparse

from common import CONFIG, RESULTS, ROOT, read_json, write_json
from decomposition import decomposed_search
from llm import LLM
from metrics import abstained, contains, evidence_hits, is_correct
from prompts import BASELINE, evidence_check, format_context
from retrieval import Retriever

TOP_K = CONFIG["retrieval"]["top_k"]
LIMITS = CONFIG["generation"]["max_tokens"]
CONDITIONS = {
    "baseline": ("bm25", "direct"),
    "oracle": ("gold", "direct"),
    "gold_in_context": ("bm25_plus_gold", "direct"),
    "decomposition_only": ("decomposed", "direct"),
    "evidence_check_only": ("bm25", "evidence_check"),
    "improved": ("decomposed", "evidence_check"),
    "oracle_evidence_check": ("gold", "evidence_check"),
    "gold_removed": ("bm25_minus_gold", "direct"),
    "gold_removed_evidence_check": ("bm25_minus_gold", "evidence_check"),
    "no_context": ("none", "direct"),
    "source_indexed": ("bm25_source", "direct"),
    "source_indexed_evidence_check": ("bm25_source", "evidence_check"),
}


def gold_facts(question):
    return [{**e, "text": e["fact"], "id": f"gold-{i}"} for i, e in enumerate(question["evidence"])]


def is_gold(passage, question):
    return any(contains(passage, e) for e in question["evidence"])


def insert_gold(passages, question, chunks):
    """Swap in the gold chunks that retrieval missed, replacing the lowest-ranked distractors."""
    passages = list(passages)
    for evidence in question["evidence"]:
        if not any(contains(p, evidence) for p in passages):
            slot = max(i for i, p in enumerate(passages) if not is_gold(p, question))
            passages[slot] = next(c for c in chunks if contains(c, evidence))
    return passages


def final_answer(text):
    _, marker, tail = text.rpartition("Final answer:")
    lines = tail.strip().splitlines() or [""]
    return lines[0 if marker else -1].strip()


class Pipeline:
    def __init__(self, top_k):
        self.top_k = top_k
        self.retriever = Retriever()
        self.source_retriever = Retriever(self.retriever.chunks, index_source=True)
        self.llm = LLM()
        self.decomposed = {}

    def retrieve(self, question, retrieval):
        """Return the passages for a question and, for decomposition, the search plan."""
        if retrieval == "none":
            return [], None
        if retrieval == "gold":
            return gold_facts(question), None
        if retrieval == "decomposed":
            if question["id"] not in self.decomposed:
                self.decomposed[question["id"]] = decomposed_search(
                    question["question"], self.llm, self.retriever, self.top_k)
            return self.decomposed[question["id"]]
        retriever = self.source_retriever if retrieval == "bm25_source" else self.retriever
        ranked = retriever.search(question["question"], CONFIG["retrieval"]["candidates"])
        if retrieval == "bm25_minus_gold":
            ranked = [p for p in ranked if not is_gold(p, question)]
        if retrieval == "bm25_plus_gold":
            return insert_gold(ranked[:self.top_k], question, self.retriever.chunks), None
        return ranked[:self.top_k], None

    def run(self, question, condition):
        retrieval, prompt = CONDITIONS[condition]
        passages, plan = self.retrieve(question, retrieval)
        context = format_context(passages)
        if prompt == "direct":
            output = self.llm(BASELINE.format(question=question["question"], context=context), LIMITS["direct"])
            return record(question, passages, output, plan=plan)
        output = self.llm(evidence_check(question["question"], context), LIMITS["evidence_check"])
        return record(question, passages, final_answer(output), plan=plan, reasoning=output)


def record(question, passages, prediction, **trace):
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
        **{k: v for k, v in trace.items() if v is not None},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "eval"], required=True)
    parser.add_argument("--conditions", nargs="+", choices=list(CONDITIONS), default=list(CONDITIONS))
    parser.add_argument("--top-k", type=int, default=TOP_K)
    args = parser.parse_args()
    questions = read_json(ROOT / "data" / f"{args.split}.json")
    pipeline = Pipeline(args.top_k)
    suffix = "" if args.top_k == TOP_K else f"_k{args.top_k}"
    for condition in args.conditions:
        path = RESULTS / args.split / "conditions" / f"{condition}{suffix}.json"
        rows = read_json(path) if path.exists() else []
        done = {r["id"] for r in rows}
        for q in questions:
            if q["id"] in done or ("gold" in CONDITIONS[condition][0] and not q["evidence"]):
                continue
            rows.append(pipeline.run(q, condition))
            if len(rows) % 20 == 0:
                write_json(path, rows)
        write_json(path, rows)
        print(f"{condition}{suffix}: {sum(r['correct'] for r in rows)}/{len(rows)} correct", flush=True)


if __name__ == "__main__":
    main()
