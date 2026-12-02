"""Domain fine-tuning set: Swiss court facts -> court considerations (unmasked).

Pipeline (same logic and seeds as notebook 02, now reusable):

1. ``rcds/swiss_legislation`` gives law UUIDs; keep the federal ones of the 20 indexed laws
   (``corpus/laws.py``; one UUID per language edition, so 20 laws give about 60 UUIDs).
2. ``rcds/swiss_doc2doc_ir`` rows (case facts) are filtered to decisions citing
   at least one indexed law, then capped per language (equal caps by default).
3. The assistant target is the *unmasked* considerations from
   ``rcds/swiss_citation_extraction`` (doc2doc_ir hides article numbers behind
   ``<ref-law>``, which would empty most gold citations), joined on ``decision_id``.

No synthetic data is involved: both sides of every example are real court text.
"""
from __future__ import annotations

import ast
import random
from collections import Counter, defaultdict
from typing import Iterable

from ..corpus.laws import INDEXED_SR  # noqa: F401 (re-exported)
from .citations import detokenize, extract_citations

SEED = 42
FACTS_MAX = 3000
CONSID_MAX = 4000
DE_CAP = 2000      # equal caps per language: the pool is Italian-heavy otherwise
FR_CAP = 2000
IT_CAP = 2000
TRAIN_MIN = 1500   # sanity gates reported in the dataset card
TEST_MIN = 200

SYSTEM_PROMPT = (
    "You are a Swiss legal assistant. Given case facts, "
    "write the legal considerations citing relevant articles."
)


# --------------------------------------------------------------------- loading
def load_legislation():
    """Return ``(law_lookup, indexed_law_uuids)`` from rcds/swiss_legislation.

    Only **federal** rows (``canton == 'ch'``) count as indexed: some cantonal laws reuse the SR
    numbers of federal laws (e.g. Ticino 173.110, Valais 312.0) and must not match.
    """
    from datasets import load_dataset

    legislation = load_dataset("rcds/swiss_legislation", split="train")
    law_lookup: dict[str, dict] = {}
    indexed: set[str] = set()
    for row in legislation:
        uid = row.get("uuid") or row.get("id", "")
        sr = str(row.get("sr_number", "") or "")
        meta = dict(row)
        meta["abbreviation"] = str(row.get("abbreviation", "") or "")
        meta["sr_number"] = sr
        law_lookup[uid] = meta
        if sr in INDEXED_SR and row.get("canton") == "ch":
            indexed.add(uid)
    return law_lookup, indexed


def load_doc2doc():
    """rcds/swiss_doc2doc_ir. It ships a loading script that datasets>=4 rejects,
    so read the auto-generated Parquet export instead."""
    from datasets import load_dataset

    return load_dataset("rcds/swiss_doc2doc_ir", revision="refs/convert/parquet")


def load_citation_extraction():
    """rcds/swiss_citation_extraction, 'original' variant (unmasked, NER-labelled)."""
    from datasets import load_dataset

    return load_dataset(
        "rcds/swiss_citation_extraction",
        revision="refs/convert/parquet",
        data_files={
            "train": "original/train/*.parquet",
            "validation": "original/validation/*.parquet",
            "test": "original/test/*.parquet",
        },
    )


# ------------------------------------------------------------------- filtering
def parse_uuid_list(value) -> list[str]:
    if isinstance(value, list):
        return value
    if not value:
        return []
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return []


def filter_indexed_corpus(split, indexed_law_uuids: set[str]):
    """Keep decisions citing at least one indexed law (reads only the ``laws`` column)."""
    return split.filter(
        lambda laws: any(u in indexed_law_uuids for u in parse_uuid_list(laws)),
        input_columns=["laws"],
    )


def capped_language_sample(split, de_cap: int | None = DE_CAP, fr_cap: int | None = FR_CAP,
                           it_cap: int | None = IT_CAP, seed: int = SEED):
    """Capped per-language sampling (``None`` = keep all). Deterministic. Equal caps by default."""
    by_lang: dict[str, list[int]] = defaultdict(list)
    for i, lang in enumerate(split["language"]):
        by_lang[lang].append(i)

    def take(lang: str, cap: int | None) -> list[int]:
        idx = by_lang[lang]
        return idx if cap is None else random.sample(idx, min(cap, len(idx)))

    random.seed(seed)
    selected = take("de", de_cap) + take("fr", fr_cap) + take("it", it_cap)
    random.shuffle(selected)
    return split.select(selected)


def build_unmasked_lookup(citation_splits) -> dict[str, str]:
    """decision_id -> detokenised unmasked considerations (first occurrence wins)."""
    lookup: dict[str, str] = {}
    for name in citation_splits:
        sub = citation_splits[name].select_columns(["decision_id", "considerations"])
        for row in sub:
            did = row.get("decision_id")
            if did and did not in lookup:
                lookup[did] = detokenize(row.get("considerations") or [])
    return lookup


# ------------------------------------------------------------------- examples
def make_ft_example(row: dict, unmasked: dict[str, str]) -> dict:
    did = row.get("decision_id", "")
    considerations = unmasked.get(did, "")
    return {
        "id": did,
        "language": row.get("language", ""),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Facts:\n" + (row.get("facts") or "")[:FACTS_MAX]},
            {"role": "assistant", "content": considerations[:CONSID_MAX]},
        ],
    }


def build_ft_examples(rows: Iterable[dict], unmasked: dict[str, str]) -> tuple[list[dict], int]:
    """Return ``(examples, n_dropped)``; rows without unmasked considerations are dropped."""
    built = [make_ft_example(r, unmasked) for r in rows]
    kept = [x for x in built if x["messages"][2]["content"].strip()]
    return kept, len(built) - len(kept)


def citation_coverage(examples: list[dict]) -> float:
    """Share of examples whose assistant target contains >=1 extractable citation."""
    if not examples:
        return 0.0
    n = sum(1 for x in examples if extract_citations(x["messages"][2]["content"]))
    return n / len(examples)


def language_counts(items: Iterable[dict]) -> dict[str, int]:
    return dict(Counter(x["language"] for x in items))
