"""Score generated answers (the JSONL files of ``evaluation.generation``) against the benchmark gold.

Per answer:

* citation precision / recall / F1, in two modes: ``overall`` (all gold citations) and ``corpus`` (gold and
  answer restricted to the 20 indexed laws);
* **hallucination**: a cited article that does not exist in an indexed law. ``hall_micro`` pools the
  citations of all answers (hallucinated / verifiable); ``any_hall`` is the share of answers with at least one;
* ``unverifiable``: citations to laws outside the index (never counted as hallucinations);
* **context support** (RAG pipelines): among the verifiable articles an answer cites, the share that were in the
  retrieved context. An answer that cites a real article it was not given is not grounded in its context.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..corpus.laws import canon_law
from .metrics import citation_metrics
from .stats import bootstrap_ci, paired_diff_ci


def load_generations(paths) -> list[dict]:
    rows = []
    for p in paths:
        rows += [json.loads(line) for line in Path(p).open(encoding="utf-8")]
    return rows


def _pair_from_citation(cit: str) -> tuple[str, str]:
    law, _, num = cit.rpartition(" Art. ")
    return canon_law(law), num


def score_record(rec: dict, gold: list, corpus_articles: dict) -> dict:
    from .metrics import extract_citations

    overall = citation_metrics(rec["answer"], [tuple(g) for g in gold], corpus_articles, restrict_to_corpus=False)
    corpus = citation_metrics(rec["answer"], [tuple(g) for g in gold], corpus_articles, restrict_to_corpus=True)
    cited = {(canon_law(c["law"]), str(c["num"])) for c in extract_citations(rec["answer"])}
    valid = {canon_law(k): set(v) for k, v in corpus_articles.items()}
    verifiable = {p for p in cited if p[0] in valid and p[1] in valid[p[0]]}
    row = {
        "id": rec["id"], "pipeline": rec["pipeline"], "language": rec["language"], "stratum": rec.get("stratum"),
        "split": rec.get("split"),
        "precision": corpus["citation_precision"], "recall": corpus["citation_recall"], "f1": corpus["citation_f1"],
        "f1_overall": overall["citation_f1"],
        "n_cited": overall["n_extracted"], "n_verifiable": overall["n_verifiable"],
        "n_hallucinated": overall["n_hallucinated"], "n_unverifiable": overall["n_unverifiable"],
        "cites_any": overall["n_extracted"] > 0, "any_hall": overall["n_hallucinated"] > 0,
        "hall_rate": overall["hallucination_rate"], "n_new": rec.get("n_new"), "hit_limit": rec.get("hit_limit"),
    }
    if rec.get("retrieved") is not None:
        ctx = {_pair_from_citation(c) for c in rec["retrieved"]}
        real = [p for p in cited if p[0] in valid and p[1] in valid[p[0]]]
        row["n_real_cited"] = len(real)
        row["n_in_context"] = sum(1 for p in real if p in ctx)
    return row


def score_all(generations: list[dict], gold_by_id: dict, corpus_articles: dict) -> pd.DataFrame:
    return pd.DataFrame([score_record(r, gold_by_id[r["id"]], corpus_articles) for r in generations])


def summarize(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """One row per group: means with 95% bootstrap intervals for P/R/F1, and the pooled hallucination rate."""
    rows = []
    for key, g in df.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key), n=len(g))
        for m in ("precision", "recall", "f1"):
            mean, lo, hi = bootstrap_ci(g[m].to_numpy())
            row[m] = f"{mean:.3f} [{lo:.3f}, {hi:.3f}]"
        row["hall_micro"] = g["n_hallucinated"].sum() / max(g["n_verifiable"].sum(), 1)
        row["any_hall"] = g["any_hall"].mean()
        row["cites_any"] = g["cites_any"].mean()
        row["unverifiable/answer"] = g["n_unverifiable"].mean()
        if "n_real_cited" in g and g["n_real_cited"].notna().any():
            r = g[g["n_real_cited"].notna()]
            row["in_context"] = r["n_in_context"].sum() / max(r["n_real_cited"].sum(), 1)
        row["hit_limit"] = float(g["hit_limit"].mean()) if g["hit_limit"].notna().any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def paired_vs(df: pd.DataFrame, baseline: str, metric: str) -> pd.DataFrame:
    """Per pipeline, the paired difference of ``metric`` with ``baseline`` on the same cases (95% bootstrap)."""
    piv = df.pivot(index="id", columns="pipeline", values=metric).astype(float)
    rows = []
    for p in piv.columns:
        if p == baseline or baseline not in piv:
            continue
        both = piv[[baseline, p]].dropna()
        d, lo, hi, pv = paired_diff_ci(both[baseline], both[p])
        rows.append({"pipeline": p, "metric": metric, "vs": baseline, "n": len(both),
                     "difference": f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]", "P(not better)": round(pv, 3)})
    return pd.DataFrame(rows)
