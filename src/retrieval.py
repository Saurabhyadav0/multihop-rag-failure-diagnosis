import re
from functools import cached_property

import numpy as np
from rank_bm25 import BM25Okapi

from common import CONFIG, ROOT, read_json, squash

CFG = CONFIG["retrieval"]


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def rank_fusion(rankings, k):
    scores = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=lambda item: -scores[item])


class Retriever:
    def __init__(self, chunks=None):
        self.chunks = chunks or read_json(ROOT / "data" / "cache" / "chunks.json")
        self.sources = np.array([c["source"] for c in self.chunks])
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])

    @cached_property
    def encoder(self):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(CFG["embedding_model"], revision=CFG["embedding_revision"], device="cpu")

    @cached_property
    def vectors(self):
        cache = ROOT / "data" / "cache" / "embeddings.npy"
        if not cache.exists():
            np.save(cache, self.encoder.encode(
                ["passage: " + c["text"] for c in self.chunks], normalize_embeddings=True))
        return np.load(cache)

    def rank(self, query, method="bm25", mask=None):
        def top(scores):
            if mask is not None:
                scores = np.where(mask, scores, -np.inf)
            order = np.argsort(-scores, kind="stable")[:CFG["candidates"]]
            return [int(i) for i in order if np.isfinite(scores[i])]

        rankings = []
        if method in ("bm25", "hybrid"):
            rankings.append(top(self.bm25.get_scores(tokenize(query))))
        if method in ("dense", "hybrid"):
            vector = self.encoder.encode("query: " + query, normalize_embeddings=True)
            rankings.append(top(self.vectors @ vector))
        return rank_fusion(rankings, CFG["rrf_k"])

    def search(self, query, k, method="bm25"):
        return [self.chunks[i] for i in self.rank(query, method)[:k]]


def contains(chunk, evidence):
    return chunk["url"] == evidence["url"] and squash(evidence["fact"]) in squash(chunk["text"])
