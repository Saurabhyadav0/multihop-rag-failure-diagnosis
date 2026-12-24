import re

import numpy as np

from common import CONFIG
from prompts import DECOMPOSE


def simplify(name):
    return re.sub(r"[^a-z0-9]", "", name.lower().removeprefix("the "))


def parse_plan(text):
    plan = []
    for line in text.strip().split("\n\n")[0].splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) == 3 and parts[2]:
            plan.append({"source": parts[0], "date": parts[1], "query": parts[2]})
    return plan[:4]


def source_mask(name, sources):
    wanted = simplify(name)
    if len(wanted) < 3 or wanted == "any":
        return None
    mask = np.array([simplify(s).startswith(wanted) for s in sources])
    return mask if mask.any() else None


def interleave(rankings, k):
    chosen = []
    for depth in range(max(map(len, rankings))):
        for ranking in rankings:
            if depth < len(ranking) and ranking[depth] not in chosen:
                chosen.append(ranking[depth])
                if len(chosen) == k:
                    return chosen
    return chosen


def rank_plan(question, plan, retriever, method="bm25", use_publisher=True):
    """One ranking per planned report, plus one for the whole question."""
    rankings = []
    for step in plan:
        date = step["date"] if re.fullmatch(r"\d{4}-\d{2}-\d{2}", step["date"]) else ""
        mask = source_mask(step["source"], retriever.sources) if use_publisher else None
        rankings.append(retriever.rank(f"{step['query']} {date}".strip(), method, mask))
    return rankings + [retriever.rank(question, method)]


def decomposed_search(question, llm, retriever, k):
    plan = parse_plan(llm(DECOMPOSE.format(question=question), CONFIG["generation"]["max_tokens"]["decompose"]))
    return [retriever.chunks[i] for i in interleave(rank_plan(question, plan, retriever), k)], plan
