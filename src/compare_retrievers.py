"""Development-set comparison used to choose the baseline retriever and the decomposition variant."""
from common import RESULTS, ROOT, read_json, write_json
from decomposition import interleave, source_mask
from metrics import evidence_hits
from retrieval import Retriever

DEPTHS = (4, 6, 8, 10)


def scores(ranked, questions):
    out = {}
    for k in DEPTHS:
        hits = [evidence_hits(ranked[q["id"]][:k], q["evidence"]) for q in questions]
        out[f"recall@{k}"] = round(sum(map(sum, hits)) / sum(map(len, hits)), 4)
        out[f"completeness@{k}"] = round(sum(map(all, hits)) / len(hits), 4)
    return out


def main():
    questions = [q for q in read_json(ROOT / "data" / "dev.json") if q["evidence"]]
    plans = {r["id"]: r["plan"] for r in read_json(RESULTS / "dev" / "conditions" / "improved.json")}
    retriever = Retriever()
    k = max(DEPTHS)
    table = {}
    for method in ("bm25", "dense", "hybrid"):
        table[method] = scores({q["id"]: retriever.search(q["question"], k, method) for q in questions}, questions)
    for method in ("bm25", "hybrid"):
        for use_source in (False, True):
            ranked = {}
            for q in questions:
                rankings = []
                for step in plans[q["id"]]:
                    date = step["date"] if step["date"][:2] == "20" else ""
                    mask = source_mask(step["source"], retriever.sources) if use_source else None
                    rankings.append(retriever.rank(f"{step['query']} {date}".strip(), method, mask))
                rankings.append(retriever.rank(q["question"], method))
                ranked[q["id"]] = [retriever.chunks[i] for i in interleave(rankings, k)]
            name = f"decomposition+{method}" + ("+publisher filter" if use_source else "")
            table[name] = scores(ranked, questions)
    write_json(RESULTS / "dev" / "retriever_comparison.json", table)
    for name, row in table.items():
        print(name, row)


if __name__ == "__main__":
    main()
