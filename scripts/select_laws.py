#!/usr/bin/env python
"""Rank the federal laws by how many court decisions cite them, and check the corpus choice.

    python scripts/select_laws.py

Reads the public rcds datasets (already cached after notebook 02), writes under
``artifacts/law_selection/``: ``ranking.csv``, ``coverage_curve.csv``, ``law_selection.png``,
and verifies that ``corpus/laws.py`` still equals the top-N of the train ranking.
The same analysis, step by step, is ``notebooks/00_law_selection.ipynb``.
"""
from __future__ import annotations

import argparse
from collections import Counter

from datasets import load_dataset

from swiss_legal_qa.config import ARTIFACTS
from swiss_legal_qa.corpus.laws import LAW_SPECS, SELECTED_SR
from swiss_legal_qa.data import law_selection as sel


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--top", type=int, default=len(SELECTED_SR), help="size of the corpus to check")
    args = ap.parse_args()
    out = ARTIFACTS / "law_selection"
    out.mkdir(parents=True, exist_ok=True)

    legislation = load_dataset("rcds/swiss_legislation", split="train").select_columns(
        ["uuid", "canton", "language", "sr_number", "abbreviation", "title"])
    uuid_to_sr, names = sel.law_directory(legislation)
    ir = load_dataset("rcds/swiss_doc2doc_ir", revision="refs/convert/parquet")
    sets = {split: sel.decision_law_sets(ir[split]["laws"], uuid_to_sr) for split in ("train", "validation", "test")}
    sizes = {k: len(v) for k, v in sets.items()}
    counts = {k: sel.citation_counts(v) for k, v in sets.items()}

    ranking = sel.rank_laws(sets["train"])
    table = sel.ranking_table(ranking, counts, sizes, names, top=40)
    curve = sel.coverage_curve(sets, ranking, max_n=60)
    table.to_csv(out / "ranking.csv", index=False)
    curve.to_csv(out / "coverage_curve.csv", index=False)
    sel.plot_selection(curve, args.top, out / "law_selection.png")

    print(table.head(args.top + 5).to_string(index=False))
    print()
    print(curve.loc[[3, 9, 19, 29, 49], [c for c in curve.columns if c.endswith(("verifiable", "usable", "citations")) and not c.startswith("gain")]]
          .round(3).to_string())
    years = ir["train"]["year"]
    variants = {
        "train, all years (used)": sets["train"],
        "train, 2007 or later": [x for x, y in zip(sets["train"], years) if y >= 2007],
        "validation (2016-17)": sets["validation"],
        "test (2018-22)": sets["test"],
        "train + validation + test": sets["train"] + sets["validation"] + sets["test"],
    }
    stab = sel.stability_table(variants, SELECTED_SR[: args.top])
    stab.to_csv(out / "stability.csv", index=False)
    print("\nWould another ranking choose the same laws?")
    print(stab.to_string(index=False))
    top = [sr for sr, _ in ranking[: args.top]]
    same = top == list(SELECTED_SR[: args.top])
    print(f"\ncorpus/laws.py equals the top-{args.top} of the train ranking: {same}")
    if not same:
        print("  ranking :", top)
        print("  laws.py :", list(SELECTED_SR))
        raise SystemExit(1)
    print(f"files in {out}")


if __name__ == "__main__":
    main()
