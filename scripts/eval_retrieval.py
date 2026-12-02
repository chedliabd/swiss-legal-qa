#!/usr/bin/env python
"""Evaluate a retriever on a benchmark and save per-case metrics.

    python scripts/eval_retrieval.py                       # dense bge-m3 on benchmark_v1
    python scripts/eval_retrieval.py --benchmark benchmark_v1 --name dense_bge_m3_broad

Law-aware hit@k / recall@k / precision@k / MRR / nDCG@10, with 95% bootstrap CIs.
Per-case results go to ``artifacts/runs/retrieval/<name>.csv`` so runs can be compared later.
"""
from __future__ import annotations

import argparse

import pandas as pd
from datasets import load_from_disk
from sentence_transformers import SentenceTransformer

from swiss_legal_qa.config import ARTIFACTS, EMBEDDING_MODEL
from swiss_legal_qa.corpus.indexing import articles_path, index_path, load_corpus_articles
from swiss_legal_qa.evaluation.retrieval import KS, evaluate_retrieval, faiss_search_fn
from swiss_legal_qa.evaluation.stats import summarize_with_ci
from swiss_legal_qa.rag.articles import load_articles
from swiss_legal_qa.rag.retriever import FaissRetriever

METRICS = [f"{m}@{k}" for m in ("hit", "recall") for k in KS] + ["mrr", "ndcg@10"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--benchmark", default="benchmark_v1")
    ap.add_argument("--name", default="dense_bge_m3")
    args = ap.parse_args()

    bench = load_from_disk(str(ARTIFACTS / args.benchmark))
    embedder = SentenceTransformer(EMBEDDING_MODEL)
    retrievers = {
        lang: FaissRetriever(str(index_path(lang)), load_articles(articles_path(lang)), EMBEDDING_MODEL, embedder)
        for lang in ("fr", "de", "it")
    }
    df = evaluate_retrieval(faiss_search_fn(retrievers), bench, load_corpus_articles().keys(), ks=KS)

    meta = {ex["id"]: (ex.get("stratum"), ex.get("split")) for ex in bench}
    if any(v[0] for v in meta.values()):          # stratified benchmark: keep law family + dev/test
        df["stratum"] = df["id"].map(lambda i: meta[i][0])
        df["split"] = df["id"].map(lambda i: meta[i][1])

    out_dir = ARTIFACTS / "runs" / "retrieval"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{args.name}.csv", index=False)

    def table(group_col: str) -> pd.DataFrame:
        d = pd.concat([df, df.assign(**{group_col: "ALL"})])
        summ = summarize_with_ci(d, [group_col], METRICS)
        wide = summ.assign(cell=lambda x: x.apply(lambda r: f"{r['mean']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]", axis=1)) \
                   .pivot(index=group_col, columns="metric", values="cell")[METRICS]
        wide.insert(0, "n_cases", d.groupby(group_col).size())
        return wide

    print(f"\n{args.name} on {args.benchmark}  ({len(df)} scorable cases)")
    for col in [c for c in ("language", "stratum", "split") if c in df.columns]:
        print(f"\n-- by {col}\n" + table(col).to_string())
    print(f"\nper-case results -> {out_dir / (args.name + '.csv')}")

if __name__ == "__main__":
    main()
