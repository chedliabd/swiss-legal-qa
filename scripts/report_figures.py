#!/usr/bin/env python
"""The results figure of the report: citation F1 of the five setups, on all 20 laws and on the 19 laws other than LTF.

    python scripts/report_figures.py --split dev
    python scripts/report_figures.py --split test --final        # only after the one test run

Reads the saved answers (``artifacts/runs/generation/<setup>__<split>.jsonl``), writes ``docs/img/results_<split>.png``.
Bars are the mean F1 over cases, whiskers the 95% bootstrap interval. Every bar has its value written next to it.
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from datasets import load_from_disk

from swiss_legal_qa.config import ARTIFACTS
from swiss_legal_qa.corpus.indexing import load_corpus_articles
from swiss_legal_qa.evaluation.breakdown import rescore_without
from swiss_legal_qa.evaluation.scoring import load_generations
from swiss_legal_qa.evaluation.stats import bootstrap_ci

SETUPS = [("baseline", "Zero-shot", "#257de0"), ("rag", "RAG", "#f47230"), ("ft", "Fine-tuned", "#00b894"),
          ("ft_rag", "Fine-tuned + RAG", "#f2a600"), ("raft", "Fine-tuned with articles (RAFT-style)", "#ee7fac")]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--gen-dir", default=str(ARTIFACTS / "runs" / "generation"))
    a = ap.parse_args()
    if a.split == "test" and not a.final:
        raise SystemExit("test numbers are reported once: add --final")

    bench = [dict(x) for x in load_from_disk(str(ARTIFACTS / "benchmark_v1"))]
    gold = {x["id"]: x["gold_citations"] for x in bench}
    ids = {x["id"] for x in bench if x["split"] == a.split}
    corpus = load_corpus_articles()
    gens = [g for n, _, _ in SETUPS for g in load_generations([f"{a.gen_dir}/{n}__{a.split}.jsonl"]) if g["id"] in ids]

    allp = rescore_without(gens, gold, corpus, drop=None)
    non = rescore_without(gens, gold, corpus, drop="LTF")
    non = non[non.n_gold > 0]
    panels = [(f"All 20 laws  ({allp.id.nunique()} cases)", allp), (f"The 19 laws other than LTF  ({non.id.nunique()} cases)", non)]

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, (title, df) in zip(axes, panels):
        for y, (name, label, colour) in enumerate(SETUPS):
            m, lo, hi = bootstrap_ci(df[df.pipeline == name].f1.to_numpy())
            ax.barh(y, m, height=0.55, color=colour, zorder=2)
            ax.plot([lo, hi], [y, y], color=INK, lw=1.2, zorder=3)
            ax.text(max(hi, m) + 0.006, y, f"{m:.3f}", va="center", fontsize=9, color=INK)
        ax.set_yticks(range(len(SETUPS)), [s[1] for s in SETUPS], fontsize=9, color=INK)
        ax.set_xlim(0, 0.26)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
        ax.tick_params(axis="x", labelsize=8, colors=MUTED, length=0)
        ax.tick_params(axis="y", length=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.set_xlabel("citation F1 (mean, 95% interval)", fontsize=8, color=MUTED)
    axes[0].invert_yaxis()   # shared y axis: once, so the zero-shot bar is on top
    fig.suptitle(f"Citation F1 of the five setups, {a.split} half of the benchmark",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = f"docs/img/results_{a.split}.png"
    fig.savefig(out, dpi=170, facecolor="white")
    print("written", out)


if __name__ == "__main__":
    main()
