#!/usr/bin/env python
"""Compare retrieval configurations on the benchmark, one split at a time.

    python scripts/retrieval_experiments.py --split dev --configs dense,bm25,hybrid
    python scripts/retrieval_experiments.py --benchmark retrieval_benchmark_v1 --split dev --configs dense,bm25p6,hybridp6
    python scripts/retrieval_experiments.py --split dev --configs hybridp6
    python scripts/retrieval_experiments.py --split test --final --configs dense,hybridp6   # ONCE

Configuration names:  <base>[p<N>][@<chars>]
    base      dense (bge-m3 + FAISS) | bm25 (keywords) | hybrid (dense + bm25, rank fusion)
    p<N>      BM25 on the first N letters of each word (crude stemming), e.g. bm25p6, hybridp6
    @<chars>  use only the first <chars> characters of the case facts as the query, e.g. dense@1200

Protocol: tune on ``dev``. ``test`` is only evaluated with ``--final`` (the number to report).
Every dev run is appended to ``artifacts/runs/retrieval/dev_log.csv`` so the number of configurations
tried stays visible. Per-case results go to ``artifacts/runs/retrieval/<config>__<split>.csv`` (for the default
benchmark) or ``<config>__<benchmark>__<split>.csv``.

``--benchmark retrieval_benchmark_v1`` is the large retrieval benchmark (about 1,800 cases, a superset of the
end-to-end benchmark): retrieval needs no language model, so it is the one to compare retrieval methods on.
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime

import pandas as pd
from datasets import load_from_disk

from swiss_legal_qa.config import ARTIFACTS
from swiss_legal_qa.corpus.indexing import load_corpus_articles
from swiss_legal_qa.evaluation.retrieval import evaluate_retrieval
from swiss_legal_qa.evaluation.stats import bootstrap_ci, paired_diff_ci
from swiss_legal_qa.rag.hybrid import RetrieverFactory

LANGS = ("fr", "de", "it")
OUT = ARTIFACTS / "runs" / "retrieval"


def run(name: str, cases: list[dict], factory: RetrieverFactory, laws, ks) -> pd.DataFrame:
    retrievers = {lang: factory.build(name, lang) for lang in LANGS}
    return evaluate_retrieval(lambda question, lang, k: retrievers[lang].search(question, k), cases, laws, ks=ks)


def summarize(df: pd.DataFrame, meta: dict) -> dict:
    df = df.assign(substantive=df["id"].map(lambda i: meta[i] != "cross_cutting"))
    out = {"n": len(df)}
    for m in ("hit@1", "hit@3", "hit@5", "hit@10", "recall@10", "mrr", "ndcg@10"):
        if m in df:
            out[m] = df[m].mean()
    sub = df[df["substantive"]]
    out["n_subst"] = len(sub)
    out["subst hit@5"] = sub["hit@5"].mean()
    out["subst hit@10"] = sub["hit@10"].mean()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--benchmark", default="benchmark_v1", help="folder in artifacts/ (benchmark_v1 or retrieval_benchmark_v1)")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--configs", required=True, help="comma-separated configuration names")
    ap.add_argument("--final", action="store_true", help="required to evaluate the test split")
    ap.add_argument("--depths", action="store_true", help="also report hit@k for k up to 100 (first-stage ceiling)")
    ap.add_argument("--baseline", default="dense")
    ap.add_argument("--limit", type=int, default=None, help="only the first N cases of the split (smoke tests)")
    args = ap.parse_args()
    if args.split == "test" and not args.final:
        raise SystemExit("The test split is evaluated once, for the final number: add --final.")

    bench = [dict(x) for x in load_from_disk(str(ARTIFACTS / args.benchmark))]
    tag = "" if args.benchmark == "benchmark_v1" else f"__{args.benchmark}"       # keeps the per-case files apart
    cases = [x for x in bench if x["split"] == args.split][: args.limit]
    meta = {x["id"]: x["stratum"] for x in cases}
    laws = load_corpus_articles().keys()
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{len(cases)} {args.split} cases of {args.benchmark}")

    ks = (1, 3, 5, 10, 20, 30, 50, 100) if args.depths else (1, 3, 5, 10)
    factory, results, rows = RetrieverFactory(), {}, []
    names = args.configs.split(",")
    if args.baseline not in names and args.baseline not in {p.stem.split("__")[0] for p in OUT.glob(f"*{tag}__{args.split}.csv") if len(p.stem.split("__")) == (3 if tag else 2)}:
        names = [args.baseline] + names
    for name in names:
        t0 = time.time()
        df = run(name, cases, factory, laws, ks)
        df.to_csv(OUT / f"{name}{tag}__{args.split}.csv", index=False)
        results[name] = df.set_index("id")
        s = summarize(df, meta)
        rows.append({"config": name, **s, "seconds": round(time.time() - t0)})
        print(f"  {name:22} hit@5 {s['hit@5']:.3f}  hit@10 {s['hit@10']:.3f}  mrr {s['mrr']:.3f}   ({time.time() - t0:.0f}s)", flush=True)
        if args.split == "dev":
            log = OUT / "dev_log.csv"
            pd.DataFrame([{"time": datetime.now().isoformat(timespec="seconds"), "benchmark": args.benchmark, "config": name, "n": s["n"],
                           "hit@5": s["hit@5"], "hit@10": s["hit@10"], "mrr": s["mrr"], "ndcg@10": s["ndcg@10"]}]
                         ).to_csv(log, mode="a", header=not log.exists(), index=False)

    table = pd.DataFrame(rows).set_index("config")
    print(f"\n=== {args.split} ({len(cases)} cases; 'subst' = without the cross_cutting stratum) ===")
    print(table.drop(columns=["n", "seconds"]).round(3).to_string())

    if args.baseline in results or (OUT / f"{args.baseline}{tag}__{args.split}.csv").exists():
        base = results.get(args.baseline)
        if base is None:
            base = pd.read_csv(OUT / f"{args.baseline}{tag}__{args.split}.csv").set_index("id")
        print(f"\npaired difference vs {args.baseline} (same cases, 95% bootstrap interval):")
        for name, df in results.items():
            if name == args.baseline:
                continue
            for m in ("hit@5", "hit@10", "mrr"):
                d, lo, hi, p = paired_diff_ci(base.loc[df.index, m], df[m])
                print(f"  {name:22} {m:7} {d:+.3f}  [{lo:+.3f}, {hi:+.3f}]  P(not better)={p:.3f}")

    if args.depths:
        cols = [f"hit@{k}" for k in ks]
        print("\nfirst-stage ceiling (share of cases with a cited article within the top k):")
        print(pd.DataFrame({n: [results[n][c].mean() for c in cols] for n in results}, index=cols).round(3).to_string())


if __name__ == "__main__":
    main()
