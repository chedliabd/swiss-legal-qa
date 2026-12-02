"""Where do the correct citations come from? Citation scores with one law taken out.

The Federal Supreme Court Act (LTF) opens almost every judgment with the same articles (82, 95, 96, 105, 106). A model that learned
to write that paragraph earns a high F1 without knowing anything about the other 19 laws. This module re-scores the same answers
with LTF removed from both sides (the answer and the gold list), keeping only the cases whose gold list still has at least one article.

Everything reuses the extractor and the rules of ``evaluation.metrics``; with ``drop=None`` the F1 is the corpus F1 of ``scoring``.
"""
from __future__ import annotations

import pandas as pd

from ..corpus.laws import canon_law
from .metrics import _canon_corpus, _canon_pair, extract_citations


def _sets(answer: str, gold: list, corpus_articles: dict, drop: str | None):
    """(cited verifiable pairs, gold pairs in the corpus), both without the dropped law."""
    indexed = set(_canon_corpus(corpus_articles))
    cited = {_canon_pair((c["law"], c["num"])) for c in extract_citations(answer)}
    cited = {p for p in cited if p[0] in indexed}
    gold_set = {_canon_pair(tuple(g)) for g in gold}
    gold_set = {p for p in gold_set if p[0] in indexed}
    if drop:
        d = canon_law(drop)
        cited = {p for p in cited if p[0] != d}
        gold_set = {p for p in gold_set if p[0] != d}
    return cited, gold_set


def rescore_without(generations: list[dict], gold_by_id: dict, corpus_articles: dict, drop: str | None = "LTF") -> pd.DataFrame:
    """One row per answer: P/R/F1 and the counts, after removing ``drop`` from the answer and from the gold list."""
    rows = []
    for rec in generations:
        cited, gold = _sets(rec["answer"], gold_by_id[rec["id"]], corpus_articles, drop)
        tp, fp, fn = len(cited & gold), len(cited - gold), len(gold - cited)
        rows.append({
            "id": rec["id"], "pipeline": rec["pipeline"], "language": rec["language"], "n_gold": len(gold), "n_cited": len(cited),
            "tp": tp, "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1), "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        })
    return pd.DataFrame(rows)


def ltf_share_of_correct(generations: list[dict], gold_by_id: dict, corpus_articles: dict, law: str = "LTF") -> pd.DataFrame:
    """Per pipeline: correct citations (cited and in the gold list), and the share that belongs to ``law``."""
    target = canon_law(law)
    out = {}
    for rec in generations:
        cited, gold = _sets(rec["answer"], gold_by_id[rec["id"]], corpus_articles, None)
        hit = cited & gold
        a = out.setdefault(rec["pipeline"], {"answers": 0, "correct": 0, "correct_in_law": 0, "cited": 0, "cited_in_law": 0})
        a["answers"] += 1
        a["correct"] += len(hit)
        a["correct_in_law"] += sum(1 for p in hit if p[0] == target)
        a["cited"] += len(cited)
        a["cited_in_law"] += sum(1 for p in cited if p[0] == target)
    df = pd.DataFrame(out).T
    df["share_of_correct_in_law"] = (df["correct_in_law"] / df["correct"].clip(lower=1)).round(3)
    df["correct_outside_law"] = df["correct"] - df["correct_in_law"]
    df["cited_outside_law_per_answer"] = ((df["cited"] - df["cited_in_law"]) / df["answers"]).round(2)
    return df
