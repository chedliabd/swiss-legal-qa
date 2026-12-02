"""Retrieval evaluation against the benchmark's gold citations.

Unlike the first notebook version, matching is **law-aware**: a retrieved
``StGB Art. 41`` no longer counts as a hit for a gold ``OR Art. 41``. Law
abbreviations are canonicalised across languages (OR=CO, BGG=LTF, ...), and only
gold citations to indexed laws are scored (the retriever cannot return the others).

Reported per query:
    hit@k        1 if any gold article is in the top-k
    recall@k     |top-k ∩ gold| / |gold|
    precision@k  |top-k ∩ gold| / k
    mrr          reciprocal rank of the first gold article
    ndcg@10      binary-relevance nDCG over the top 10
"""
from __future__ import annotations

from typing import Callable, Iterable

import numpy as np
import pandas as pd

from .metrics import canon_law

KS = (1, 3, 5, 10)
# (question, language, k) -> ranked hits, each with "law" and "article_num"
SearchFn = Callable[[str, str, int], list[dict]]


def faiss_search_fn(retrievers: dict) -> SearchFn:
    """Adapter: per-language ``FaissRetriever`` dict -> :data:`SearchFn`."""
    return lambda question, lang, k: retrievers[lang].search(question, k=k)


def _ranked_pairs(hits: list[dict]) -> list[tuple[str, str]]:
    """Canonical (law, article) pairs in rank order, duplicates removed."""
    seen, out = set(), []
    for h in hits:
        pair = (canon_law(h.get("law") or ""), str(h.get("article_num")))
        if pair not in seen:
            seen.add(pair)
            out.append(pair)
    return out


def score_ranking(ranked: list[tuple[str, str]], gold: set[tuple[str, str]], ks: Iterable[int] = KS) -> dict:
    row: dict[str, float] = {}
    for k in ks:
        found = len(set(ranked[:k]) & gold)
        row[f"hit@{k}"] = float(found > 0)
        row[f"recall@{k}"] = found / len(gold)
        row[f"precision@{k}"] = found / k
    row["mrr"] = next((1.0 / i for i, p in enumerate(ranked, 1) if p in gold), 0.0)
    gains = [1.0 if p in gold else 0.0 for p in ranked[:10]]
    dcg = sum(g / np.log2(i + 2) for i, g in enumerate(gains))
    ideal = sum(1.0 / np.log2(i + 2) for i in range(min(len(gold), 10)))
    row["ndcg@10"] = dcg / ideal if ideal else 0.0
    return row


def evaluate_retrieval(
    search_fn: SearchFn,
    benchmark: Iterable[dict],
    indexed_laws: Iterable[str],
    ks: Iterable[int] = KS,
    max_cases: int | None = None,
) -> pd.DataFrame:
    """Score ``search_fn`` on every benchmark case that has >=1 gold citation in the index."""
    ks = tuple(ks)
    indexed = {canon_law(law) for law in indexed_laws}
    rows = []
    for ex in benchmark:
        gold = {(canon_law(law), str(num)) for law, num in ex["gold_citations"]}
        gold = {p for p in gold if p[0] in indexed}
        if not gold:
            continue
        hits = search_fn(ex["question"], ex["language"], max(ks))
        rows.append({"id": ex["id"], "language": ex["language"], "n_gold": len(gold),
                     **score_ranking(_ranked_pairs(hits), gold, ks)})
        if max_cases and len(rows) >= max_cases:
            break
    return pd.DataFrame(rows)
