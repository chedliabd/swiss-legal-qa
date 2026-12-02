#!/usr/bin/env python
"""Build the fine-tuning set and the benchmarks from the public rcds datasets.

    python scripts/build_datasets.py                    # the settings used by notebook 02
    python scripts/build_datasets.py --stratified 0     # plain random benchmark, 60 cases per language

Defaults: equal language caps (2,000 each) for the fine-tuning set. Two benchmarks, both stratified by
(language, primary law family) with a dev/test split: a large *retrieval* benchmark (up to 95 cases per cell,
about 1,800 cases; retrieval needs no language model, so evaluating it is cheap) and, drawn from it, the
*end-to-end* benchmark (30 cases per cell = 15 dev + 15 test, 630 cases; every case costs GPU time).

Writes to ``artifacts/``:
    domain_ft_train_<suffix>/       HF Dataset (system/user/assistant messages)
    retrieval_benchmark_<suffix>/   large stratified pool for retrieval experiments (superset of benchmark_<suffix>)
    benchmark_<suffix>/             end-to-end benchmark (gold may cite non-indexed laws)
    benchmark_<suffix>.jsonl        readable copy of the end-to-end benchmark (tracked in git)
    dataset_stats_<suffix>.json     all counts, for the dataset card and the slides
    DATASET_CARD.md (v1) / DATASET_CARD_<suffix>.md   regenerated from those counts
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter

from datasets import Dataset

from swiss_legal_qa.config import ARTIFACTS
from swiss_legal_qa.data import finetune as ft
from swiss_legal_qa.data.dataset_card import render_card
from swiss_legal_qa.data.benchmark import (
    build_benchmark, build_facts_lookup, build_stratified_benchmark, split_dev_test, subsample_per_cell,
)


BENCH_PER_CELL = 30        # end-to-end cases per (language, family): 15 dev + 15 test; 3 x 7 x 30 = 630
RETRIEVAL_PER_CELL = 95    # retrieval benchmark: up to 95 per cell (smaller cells are kept whole), about 1,800 cases


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bench-per-lang", type=int, default=60, help="cases per language when --stratified 0")
    ap.add_argument("--suffix", default="v1")
    ap.add_argument("--seed", type=int, default=ft.SEED)
    ap.add_argument("--de-cap", type=int, default=ft.DE_CAP, help="max German training cases")
    ap.add_argument("--fr-cap", type=int, default=ft.FR_CAP, help="max French training cases")
    ap.add_argument("--it-cap", type=int, default=ft.IT_CAP, help="max Italian training cases")
    ap.add_argument("--stratified", type=int, default=BENCH_PER_CELL, metavar="N",
                    help="end-to-end benchmark: N cases per (language, primary law family), half dev and half test; "
                         "0 = a plain random benchmark of --bench-per-lang cases per language instead")
    ap.add_argument("--retrieval-per-cell", type=int, default=RETRIEVAL_PER_CELL,
                    help="size of the large retrieval benchmark per (language, family) cell")
    ap.add_argument("--bench-pool", choices=["heldout", "all"], default="all",
                    help="candidate decisions: all citation_extraction splits minus FT-train ids, or only test+validation")
    ap.add_argument("--dev-frac", type=float, default=0.5, help="share of the stratified benchmark in the dev split")
    args = ap.parse_args()
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    log("loading rcds/swiss_legislation ...")
    _, indexed_uuids = ft.load_legislation()
    log(f"  indexed-law UUIDs: {len(indexed_uuids)}")

    log("loading rcds/swiss_doc2doc_ir (parquet export) ...")
    ir = ft.load_doc2doc()
    log(f"  splits: { {k: len(v) for k, v in ir.items()} }")

    log("filtering to decisions citing an indexed law ...")
    train_filtered = ft.filter_indexed_corpus(ir["train"], indexed_uuids)
    test_src = ir["test"] if "test" in ir else ir["validation"]
    test_filtered = ft.filter_indexed_corpus(test_src, indexed_uuids)
    gate_ok = len(train_filtered) >= ft.TRAIN_MIN and len(test_filtered) >= ft.TEST_MIN
    log(f"  train {len(ir['train'])} -> {len(train_filtered)} | test {len(test_src)} -> {len(test_filtered)} | gate {'ok' if gate_ok else 'FAILED'}")

    train_balanced = ft.capped_language_sample(train_filtered, args.de_cap, args.fr_cap, args.it_cap, args.seed)
    train_langs = Counter(train_balanced["language"])
    log(f"  balanced train: {len(train_balanced)}  {dict(train_langs)}")

    log("loading rcds/swiss_citation_extraction (unmasked considerations) ...")
    cit = ft.load_citation_extraction()
    unmasked = ft.build_unmasked_lookup(cit)
    log(f"  unmasked considerations for {len(unmasked)} decisions")

    examples, dropped = ft.build_ft_examples(train_balanced, unmasked)
    coverage = ft.citation_coverage(examples)
    log(f"  FT examples: {len(examples)} ({dropped} dropped, no unmasked text); citation coverage {coverage:.1%}")

    log("building benchmark ...")
    facts_lookup = build_facts_lookup(*(ir[s].select_columns(["decision_id", "facts"]) for s in ir))
    cols = ["decision_id", "language", "considerations", "NER_labels"]
    pool_splits = ("test", "validation") if args.bench_pool == "heldout" else tuple(cit.keys())
    cit_pool = (r for name in pool_splits for r in cit[name].select_columns(cols))
    exclude = {x["id"] for x in examples}
    retrieval_benchmark = None
    if args.stratified:
        retrieval_benchmark, bench_stats = build_stratified_benchmark(
            cit_pool, facts_lookup, per_lang_family=args.retrieval_per_cell, exclude_ids=exclude,
            facts_max=ft.FACTS_MAX, consid_max=ft.CONSID_MAX, seed=args.seed,
        )
        retrieval_benchmark = split_dev_test(retrieval_benchmark, args.dev_frac, seed=args.seed)
        benchmark = subsample_per_cell(retrieval_benchmark, per_split=args.stratified // 2, seed=args.seed)
    else:
        benchmark, bench_stats = build_benchmark(
            list(cit_pool), facts_lookup, per_lang=args.bench_per_lang, exclude_ids=exclude,
            facts_max=ft.FACTS_MAX, consid_max=ft.CONSID_MAX, seed=args.seed,
        )
    law_counts = Counter(law for x in benchmark for law, _ in x["gold_citations"])
    log(f"  benchmark {len(benchmark)} | retrieval benchmark {len(retrieval_benchmark or [])} | pool stats {bench_stats}")

    s = args.suffix
    Dataset.from_list(examples).save_to_disk(str(ARTIFACTS / f"domain_ft_train_{s}"))
    if retrieval_benchmark:
        Dataset.from_list(retrieval_benchmark).save_to_disk(str(ARTIFACTS / f"retrieval_benchmark_{s}"))
    Dataset.from_list(benchmark).save_to_disk(str(ARTIFACTS / f"benchmark_{s}"))

    # human-readable, diff-friendly copies of the benchmarks (the HF dirs are git-ignored)
    for name, items in ((f"benchmark_{s}", benchmark),):
        with open(ARTIFACTS / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    stats = {
        "suffix": s, "seed": args.seed,
        "train_pool_filtered": len(train_filtered), "test_pool_filtered": len(test_filtered), "gate_ok": gate_ok,
        "train_pool_languages": dict(Counter(train_filtered["language"])),
        "train_balanced_languages": dict(train_langs),
        "ft_examples": len(examples), "ft_dropped_no_unmasked": dropped,
        "ft_citation_coverage": round(coverage, 4),
        "ft_languages": ft.language_counts(examples),
        "benchmark": len(benchmark), "benchmark_languages": ft.language_counts(benchmark),
        "benchmark_pool_stats": bench_stats,
        "retrieval_benchmark": len(retrieval_benchmark or []),
        "retrieval_benchmark_languages": ft.language_counts(retrieval_benchmark or []),
        "benchmark_by_cell": dict(sorted(Counter(f"{x['language']}/{x['stratum']}/{x['split']}" for x in benchmark).items())),
        "benchmark_splits": dict(Counter(x.get("split") for x in benchmark)),
        "args": vars(args),
        "benchmark_gold_law_counts": dict(law_counts.most_common()),
    }
    (ARTIFACTS / f"dataset_stats_{s}.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    card_name = "DATASET_CARD.md" if s == "v1" else f"DATASET_CARD_{s}.md"
    (ARTIFACTS / card_name).write_text(render_card(stats))
    log(f"saved artifacts/domain_ft_train_{s}, retrieval_benchmark_{s}, benchmark_{s}, dataset_stats_{s}.json, {card_name}")


if __name__ == "__main__":
    main()
