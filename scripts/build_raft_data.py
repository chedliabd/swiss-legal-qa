#!/usr/bin/env python
"""Build the training set of the second adapter: court facts + five articles -> court considerations.

    python scripts/build_raft_data.py                       # retrieval for the 5,502 training facts (long, resumable), then the set
    python scripts/build_raft_data.py --limit 40 --out /tmp/raft_try   # a quick look, nothing important is overwritten

Step 1 retrieves the top-5 articles (dense, the same retriever and K as the evaluation) for the facts of every
fine-tuning example and caches them in artifacts/runs/raft/retrieval__dense__train.json: a rerun resumes.
Step 2 composes each prompt (``data/raft.py``: retrieved distractors + oracle articles cited by the court) and saves
the dataset in artifacts/domain_raft_train_v1. Step 3 prints what the set looks like and, with the tokenizer
available, how long a training run will be. It runs on the Mac and needs no GPU. Nothing here touches the benchmark.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from datasets import Dataset, load_from_disk

from swiss_legal_qa.config import ARTIFACTS, GENERATION_MODEL
from swiss_legal_qa.corpus.indexing import articles_path
from swiss_legal_qa.data import raft
from swiss_legal_qa.evaluation.generation import retrieve_contexts
from swiss_legal_qa.rag.articles import load_articles


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default=str(ARTIFACTS / "domain_ft_train_v1"))
    ap.add_argument("--out", default=str(ARTIFACTS / "domain_raft_train_v1"))
    ap.add_argument("--cache", default=str(ARTIFACTS / "runs" / "raft" / "retrieval__dense__train.json"))
    ap.add_argument("--oracle-prob", type=float, default=raft.ORACLE_PROB)
    ap.add_argument("--limit", type=int, default=None, help="only the first N examples (a quick look)")
    ap.add_argument("--no-tokens", action="store_true", help="skip the token statistics (no tokenizer download)")
    a = ap.parse_args()

    ft = load_from_disk(a.data)
    examples = [dict(x) for x in ft][: a.limit]
    print(f"{len(examples)} fine-tuning examples")
    cases = [{"id": x["id"], "language": x["language"],
              "question": x["messages"][1]["content"].removeprefix("Facts:\n")} for x in examples]
    retrieved = retrieve_contexts(cases, "dense", raft.N_CONTEXT, Path(a.cache))

    index = {lang: raft.article_index(load_articles(articles_path(lang))) for lang in ("fr", "de", "it")}
    built = [raft.make_raft_example(x, retrieved[x["id"]], index[x["language"]], oracle_prob=a.oracle_prob)
             for x in examples]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Dataset.from_list(built).save_to_disk(a.out)
    print(f"saved {len(built)} examples -> {a.out}")

    n = len(built)
    with_gold = sum(b["n_cited_corpus"] > 0 for b in built)
    print(f"\nexamples whose target cites a corpus article: {with_gold} ({with_gold / n:.1%})")
    print(f"examples with oracle articles added:          {sum(b['n_oracle'] > 0 for b in built)} "
          f"({sum(b['n_oracle'] > 0 for b in built) / n:.1%})  oracle count: {dict(Counter(b['n_oracle'] for b in built))}")
    nat = sum(b["n_natural_hits"] > 0 for b in built)
    print(f"examples where the retriever alone already returned a cited article: {nat} ({nat / n:.1%})")
    contains = sum(1 for b in built if b["n_natural_hits"] or b["n_oracle"])
    print(f"examples whose prompt contains at least one article the target cites: {contains} ({contains / n:.1%})")
    print("prompt always has", Counter(len(b["context"]) for b in built), "articles")

    if not a.no_tokens:
        from transformers import AutoTokenizer

        from swiss_legal_qa.training.lora import token_stats, tokenize_examples

        tok = AutoTokenizer.from_pretrained(GENERATION_MODEL, trust_remote_code=True)
        rows = tokenize_examples(tok, built, max_length=8192)
        s = token_stats(rows)
        print("\ntokens (max_length 8192, nothing cut):", json.dumps(s))
        for cap in (2048, 3072, 4096, 4608):
            cut = sum(r["length"] > cap for r in rows)
            print(f"  examples longer than {cap}: {cut}")
        old = json.loads((ARTIFACTS / "domain_adapter_v1" / "training_summary.json").read_text())["tokens"]["tokens_total"] \
            if (ARTIFACTS / "domain_adapter_v1" / "training_summary.json").exists() else None
        if old:
            print(f"tokens per epoch: {s['tokens_total']:,} vs {old:,} for the first adapter "
                  f"-> about {s['tokens_total'] / old:.1f}x the training time of 79 min")


if __name__ == "__main__":
    main()
