#!/usr/bin/env python
"""Score the generated answers of ``scripts/run_pipelines.py`` and print the comparison tables.

    python scripts/score_runs.py --split dev
    python scripts/score_runs.py --split test --final          # the reported numbers: once

Reads ``artifacts/runs/generation/<pipeline>__<split>.jsonl``, writes ``scores__<split>.csv`` (one row per
answer) next to them. Tables: all pipelines, by language, by law family, and paired differences with the
zero-shot baseline (same cases, 95% bootstrap interval).
"""
import argparse
from pathlib import Path

import pandas as pd
from datasets import load_from_disk

from swiss_legal_qa.config import ARTIFACTS
from swiss_legal_qa.corpus.indexing import load_corpus_articles
from swiss_legal_qa.evaluation.scoring import load_generations, paired_vs, score_all, summarize
from swiss_legal_qa.rag.prompts import ALL_PIPELINES

GEN = ARTIFACTS / "runs" / "generation"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--final", action="store_true", help="required to score the test split")
    ap.add_argument("--pipelines", default=",".join(ALL_PIPELINES), help="only those with a generations file are scored")
    ap.add_argument("--gen-dir", default=str(GEN))
    a = ap.parse_args()
    gen = Path(a.gen_dir)
    if a.split == "test" and not a.final:
        raise SystemExit("The test split is scored once, for the final number: add --final.")

    paths = [gen / f"{p}__{a.split}.jsonl" for p in a.pipelines.split(",") if (gen / f"{p}__{a.split}.jsonl").exists()]
    if not paths:
        raise SystemExit(f"no generations in {gen} for the {a.split} split")
    bench = {x["id"]: x["gold_citations"] for x in load_from_disk(str(ARTIFACTS / "benchmark_v1"))}
    df = score_all(load_generations(paths), bench, {k: set(v) for k, v in load_corpus_articles().items()})
    df.to_csv(gen / f"scores__{a.split}.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)

    print(f"\n=== {a.split}: all cases ===")
    print(summarize(df, ["pipeline"]).round(3).to_string(index=False))
    print("\n=== by language ===")
    print(summarize(df, ["pipeline", "language"]).round(3).to_string(index=False))
    print("\n=== by law family (corpus F1 and hallucination) ===")
    fam = summarize(df, ["stratum", "pipeline"])[["stratum", "pipeline", "n", "f1", "hall_micro", "any_hall"]]
    print(fam.round(3).to_string(index=False))
    for m in ("f1", "any_hall"):
        t = paired_vs(df, "baseline", m)
        if len(t):
            print(f"\n=== paired difference with the zero-shot baseline: {m} ===")
            print(t.to_string(index=False))


if __name__ == "__main__":
    main()
