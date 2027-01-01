"""Download MultiHop-RAG, chunk the corpus and build disjoint dev/eval question sets."""
import random
import re
import urllib.request
from collections import Counter

from common import CONFIG, ROOT, TYPES, read_json, squash, write_json

REVISION = "71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82"
URL = "https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/{}/{}"
RAW = ROOT / "data" / "raw"


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    for name in ("MultiHopRAG.json", "corpus.json"):
        if not (RAW / name).exists():
            urllib.request.urlretrieve(URL.format(REVISION, name), RAW / name)


def split_sentences(body):
    parts = []
    for paragraph in re.split(r"\n+", body):
        parts += re.split(r"(?<=[.!?])\s+(?=[\"'“‘A-Z0-9])", squash(paragraph))
    return [p for p in parts if p]


def chunk_article(sentences, max_words, overlap):
    chunks, current = [], []
    for sentence in sentences:
        if current and sum(len(s.split()) for s in current) + len(sentence.split()) > max_words:
            chunks.append(" ".join(current))
            current = current[max(0, len(current) - overlap):]
        current.append(sentence)
    if current:
        chunks.append(" ".join(current))
    return chunks


def build_chunks(corpus, max_words=CONFIG["chunking"]["max_words"], overlap=CONFIG["chunking"]["overlap_sentences"]):
    chunks = []
    for doc_id, doc in enumerate(corpus):
        pieces = chunk_article(split_sentences(doc["body"]), max_words, overlap)
        for i, text in enumerate(pieces):
            chunks.append({
                "id": f"{doc_id}-{i}",
                "url": doc["url"],
                "title": doc["title"],
                "source": doc["source"],
                "date": doc["published_at"][:10],
                "text": text,
            })
    return chunks


def clean_answer(question):
    """The reference answer, or None for a comparison or temporal question that is not answered Yes or No."""
    if question["question_type"] in ("comparison_query", "temporal_query"):
        return {"yes": "Yes", "no": "No"}.get(question["answer"].strip().lower())
    return question["answer"]


def answer_limit(qtype, quota, cap):
    if qtype == "null_query":
        return quota
    if qtype == "inference_query":
        return cap
    return quota // 2


def sample(questions):
    cfg = CONFIG["data"]
    rng = random.Random(CONFIG["seed"])
    splits = {"dev": [], "eval": []}
    used, owner = set(), {}
    for qtype in TYPES:
        pool = [q for q in questions if q["question_type"] == qtype and clean_answer(q)]
        rng.shuffle(pool)
        for split, quota, cap in (
            ("eval", cfg["eval_per_type"], cfg["max_same_answer_eval"]),
            ("dev", cfg["dev_per_type"], cfg["max_same_answer_dev"]),
        ):
            limit = answer_limit(qtype, quota, cap)
            taken, counts = [], Counter()
            for q in pool:
                if len(taken) == quota:
                    break
                facts = [e["fact"] for e in q["evidence_list"]]
                if q["source_index"] in used or any(owner.get(f, split) != split for f in facts):
                    continue
                answer = clean_answer(q).lower()
                if counts[answer] >= limit:
                    continue
                counts[answer] += 1
                used.add(q["source_index"])
                owner.update({f: split for f in facts})
                taken.append(q)
            assert len(taken) == quota, (qtype, split, len(taken))
            splits[split] += taken
    return splits


def main():
    download()
    corpus = read_json(RAW / "corpus.json")
    questions = read_json(RAW / "MultiHopRAG.json")
    for i, q in enumerate(questions):
        q["source_index"] = i
    chunks = build_chunks(corpus)
    write_json(ROOT / "data" / "cache" / "chunks.json", chunks)
    for split, items in sample(questions).items():
        rows = [{
            "id": f"q{q['source_index']:04d}",
            "type": q["question_type"],
            "question": q["query"],
            "answer": clean_answer(q),
            "evidence": [{
                "fact": squash(e["fact"]), "title": e["title"], "source": e["source"],
                "date": e["published_at"][:10], "url": e["url"],
            } for e in q["evidence_list"]],
        } for q in items]
        write_json(ROOT / "data" / f"{split}.json", rows)
        hops = Counter(len(r["evidence"]) for r in rows)
        print(split, len(rows), "evidence per question:", dict(sorted(hops.items())))
    print("chunks", len(chunks))


if __name__ == "__main__":
    main()
