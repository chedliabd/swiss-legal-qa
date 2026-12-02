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

from ..corpus.laws import FAMILIES
from ..corpus.laws import primary_family as _primary_family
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


# --------------------------------------------------------------------------- stratified
# Federal Supreme Court rulings overwhelmingly cite the Federal Supreme Court Act (56% of decisions),
# so a plain random sample is almost all procedural law. We stratify by *primary law family*: the
# family of the **rarest substantive** corpus law a case cites (rarity = how many train decisions cite
# the law, see ``corpus/laws.py``). LTF and the Constitution are cross-cutting: they count only when a
# case cites nothing else, and such cases form the ``cross_cutting`` stratum (procedure and
# constitutional guarantees only; the facts rarely point to those articles).
FAMILY_PRIORITY = FAMILIES


def primary_family(gold_citations) -> str | None:
    """Family of the case (None if it cites no indexed law); see ``corpus.laws.primary_family``."""
    return _primary_family(l for l, _ in gold_citations)


def build_stratified_benchmark(
    citation_rows,
    facts_lookup,
    per_lang_family: int = 30,
    langs=("de", "fr", "it"),
    families=FAMILIES,
    exclude_ids=None,
    seed: int = 42,
    facts_max: int = FACTS_MAX,
    consid_max: int = CONSID_MAX,
):
    """Like :func:`build_benchmark`, but samples ``per_lang_family`` cases for every
    (language, primary law family). Short buckets are taken whole and reported in the stats.
    Each item gets a ``stratum`` field (its primary family)."""
    exclude_ids = set(exclude_ids or ())
    buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)
    n_usable = 0
    for row in citation_rows:
        item = build_benchmark_item(row, facts_lookup, facts_max, consid_max)
        if item["id"] in exclude_ids or not is_usable_benchmark_item(item):
            continue
        n_usable += 1
        fam = primary_family(item["gold_citations"])
        if fam in families and item["language"] in langs:
            item["stratum"] = fam
            buckets[(item["language"], fam)].append(item)

    rng = random.Random(seed)
    benchmark, short = [], {}
    for lang in langs:
        for fam in families:
            pool = buckets.get((lang, fam), [])
            n = min(per_lang_family, len(pool))
            if n < per_lang_family:
                short[f"{lang}/{fam}"] = len(pool)
            benchmark.extend(rng.sample(pool, n))
    rng.shuffle(benchmark)
    by_stratum = Counter((x["language"], x["stratum"]) for x in benchmark)
    stats = {
        "n_usable": n_usable,
        "bucket_sizes": {f"{l}/{f}": len(v) for (l, f), v in sorted(buckets.items())},
        "buckets_shorter_than_requested": short,
        "benchmark_by_stratum": {f"{l}/{f}": n for (l, f), n in sorted(by_stratum.items())},
    }
    return benchmark, stats


def split_dev_test(benchmark: list[dict], dev_frac: float = 0.5, seed: int = 42) -> list[dict]:
    """Add a ``split`` field ('dev' or 'test'), stratified by (language, stratum).

    Tune on ``dev``; report on ``test`` once. Deterministic for a given seed."""
    rng = random.Random(seed)
    groups: dict[tuple, list[int]] = defaultdict(list)
    for i, x in enumerate(benchmark):
        groups[(x["language"], x.get("stratum"))].append(i)
    out = [dict(x) for x in benchmark]
    for idxs in groups.values():
        rng.shuffle(idxs)
        n_dev = round(len(idxs) * dev_frac)
        for j, i in enumerate(idxs):
            out[i]["split"] = "dev" if j < n_dev else "test"
    return out


def subsample_per_cell(benchmark: list[dict], per_split: int, seed: int = 42) -> list[dict]:
    """Nested subset with ``per_split`` dev and ``per_split`` test cases in every (language, stratum) cell.

    ``benchmark`` must already carry the ``split`` field (see :func:`split_dev_test`). Used to draw the
    end-to-end benchmark (answers cost GPU time) out of the larger retrieval benchmark (retrieval is cheap), so
    every end-to-end case also belongs to the retrieval benchmark and keeps its dev/test assignment.
    Cells with fewer cases are kept whole."""
    cells: dict[tuple, dict[str, list[dict]]] = defaultdict(lambda: {"dev": [], "test": []})
    for x in benchmark:
        cells[(x["language"], x.get("stratum"))][x["split"]].append(x)
    rng = random.Random(seed)
    out: list[dict] = []
    for key in sorted(cells, key=lambda k: (k[0], str(k[1]))):
        for split in ("dev", "test"):
            pool = cells[key][split]
            out.extend(rng.sample(pool, min(per_split, len(pool))))
    rng.shuffle(out)
    return out
