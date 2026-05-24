"""Build the held-out citation-faithfulness benchmark.

Gold citations come from rcds/swiss_citation_extraction, whose tokenised
considerations are UNMASKED and NER-labelled, so article numbers survive
(unlike rcds/swiss_doc2doc_ir, which masks them behind <ref-law>). That dataset
has no `facts` field, so the question text is joined from swiss_doc2doc_ir on
decision_id. A usability filter keeps only rows with a real question, real
considerations, and at least one recoverable article-level citation.
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict

from .citations import detokenize, extract_gold_from_ner

FACTS_MAX = 3000
CONSID_MAX = 4000
MIN_FACTS = 100
MIN_CONSID = 100


def build_facts_lookup(*doc2doc_splits) -> dict[str, str]:
    """Map decision_id -> facts from any number of swiss_doc2doc_ir splits."""
    lookup: dict[str, str] = {}
    for split in doc2doc_splits:
        for row in split:
            did = row.get("decision_id")
            facts = (row.get("facts") or "").strip()
            if did and facts and did not in lookup:
                lookup[did] = facts
    return lookup


def build_benchmark_item(row, facts_lookup, facts_max=FACTS_MAX, consid_max=CONSID_MAX):
    gold = extract_gold_from_ner(row.get("considerations") or [], row.get("NER_labels") or [])
    considerations = detokenize(row.get("considerations") or [])
    facts = facts_lookup.get(row.get("decision_id"), "")
    return {
        "id": row.get("decision_id", ""),
        "language": row.get("language", ""),
        "question": facts[:facts_max],
        "gold_citations": [[c["law"], c["num"]] for c in gold],
        "gold_considerations": considerations[:consid_max],
    }


def is_usable_benchmark_item(item) -> bool:
    return (
        len((item.get("question") or "").strip()) >= MIN_FACTS
        and len((item.get("gold_considerations") or "").strip()) >= MIN_CONSID
        and len(item.get("gold_citations") or []) > 0
    )


def build_benchmark(
    citation_rows,
    facts_lookup,
    per_lang=60,
    langs=("de", "fr", "it"),
    exclude_ids=None,
    seed=42,
    facts_max=FACTS_MAX,
    consid_max=CONSID_MAX,
):
    """Return (benchmark, stats).

    Args:
        citation_rows: iterable of swiss_citation_extraction rows (held-out split).
        facts_lookup:  decision_id -> facts (from build_facts_lookup).
        exclude_ids:   decision_ids to drop (e.g. FT-train ids) to avoid leakage.
    """
    exclude_ids = set(exclude_ids or ())
    items = [
        build_benchmark_item(r, facts_lookup, facts_max, consid_max)
        for r in citation_rows
    ]
    usable = [
        x for x in items
        if x["id"] not in exclude_ids and is_usable_benchmark_item(x)
    ]

    by_lang: dict[str, list] = defaultdict(list)
    for x in usable:
        by_lang[x["language"]].append(x)

    rng = random.Random(seed)
    benchmark = []
    for lang in langs:
        pool = by_lang.get(lang, [])
        n = min(per_lang, len(pool))
        if n < per_lang:
            print(f"WARNING {lang}: only {len(pool)} usable items; taking {n}")
        benchmark.extend(rng.sample(pool, n))
    rng.shuffle(benchmark)

    stats = {
        "n_total": len(items),
        "n_usable": len(usable),
        "empty_gold_rate": sum(not it["gold_citations"] for it in items) / max(len(items), 1),
        "usable_by_lang": {l: len(by_lang.get(l, [])) for l in langs},
        "benchmark_by_lang": dict(Counter(x["language"] for x in benchmark)),
    }
    return benchmark, stats
