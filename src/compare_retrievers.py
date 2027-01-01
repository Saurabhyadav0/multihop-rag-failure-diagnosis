"""Development-set checks behind the retriever, top-K, chunk-size and decomposition choices."""
from common import RESULTS, ROOT, read_json, write_json
from decomposition import interleave, rank_plan
from metrics import evidence_hits
from prepare_data import RAW, build_chunks
from retrieval import Retriever

DEPTHS = (4, 6, 8, 10)


def score(questions, search):
    ranked = [search(q) for q in questions]
    out = {}
    for k in DEPTHS:
        hits = [evidence_hits(r[:k], q["evidence"]) for q, r in zip(questions, ranked)]
        out[f"recall@{k}"] = round(sum(map(sum, hits)) / sum(map(len, hits)), 6)
        out[f"completeness@{k}"] = round(sum(map(all, hits)) / len(hits), 6)
    return out


def main():
    questions = [q for q in read_json(ROOT / "data" / "dev.json") if q["evidence"]]
    plans = {r["id"]: r["plan"] for r in read_json(RESULTS / "dev" / "conditions" / "improved.json")}
    retriever = Retriever()
    depth = max(DEPTHS)
    table = {}
    for method in ("bm25", "dense", "hybrid"):
        table[method] = score(questions, lambda q: retriever.search(q["question"], depth, method))
    with_source = Retriever(retriever.chunks, index_source=True)
    table["bm25, publisher indexed"] = score(questions, lambda q: with_source.search(q["question"], depth))
    for method in ("bm25", "hybrid"):
        for use_publisher in (False, True):
            name = f"decomposition+{method}" + ("+publisher filter" if use_publisher else "")
            table[name] = score(questions, lambda q: [retriever.chunks[i] for i in interleave(
                rank_plan(q["question"], plans[q["id"]], retriever, method, use_publisher), depth)])
    corpus = read_json(RAW / "corpus.json")
    for words in (100, 180, 260):
        for overlap in (0, 2):
            chunks = build_chunks(corpus, words, overlap)
            variant = Retriever(chunks)
            table[f"bm25, {words}-word chunks, overlap {overlap}"] = {
                "chunks": len(chunks),
                **score(questions, lambda q: variant.search(q["question"], depth)),
            }
    write_json(RESULTS / "dev" / "retriever_comparison.json", table)
    for name, row in table.items():
        print(name, row)


if __name__ == "__main__":
    main()
