"""Evaluation metrics for the Swiss legal QA pipelines.

Primary entry point: citation_metrics()
"""
from __future__ import annotations

from .citations import extract_citations


# Treat the German (OR) and French/Italian (CO) abbreviations for SR 220 as the
# same law when scoring citations. This avoids penalising a correct article just
# because the model answered with a different official-language abbreviation.
_LAW_ALIASES = {"OR": "CO"}


def _canon_pair(pair) -> tuple[str, str]:
    law, num = pair
    return (_LAW_ALIASES.get(str(law), str(law)), str(num))


def _canon_corpus(corpus_articles: dict[str, set]) -> dict[str, set]:
    out: dict[str, set] = {}
    for law, nums in corpus_articles.items():
        canon = _LAW_ALIASES.get(str(law), str(law))
        out.setdefault(canon, set()).update(str(n) for n in nums)
    return out


def citation_metrics(
    generated_text: str,
    gold_citations: list[tuple[str, str]],
    corpus_articles: dict[str, set],
    restrict_to_corpus: bool = False,
) -> dict:
    """Compute citation precision, recall, F1, and hallucination rate.

    Args:
        generated_text:    Raw answer string from any pipeline.
        gold_citations:    List of (law_abbr, article_num) tuples from benchmark.
        corpus_articles:   Dict mapping law abbreviation → set of valid article nums.
                           Built from build_index output (e.g. {"OR": {"1","2",...}}).
        restrict_to_corpus: If True, filter both extracted and gold citations to
                            only those whose law abbreviation appears in corpus_articles.
                            Citations to laws outside our index are treated as
                            out-of-scope rather than hallucinations.

    Returns:
        Dict with keys: citation_precision, citation_recall, citation_f1,
        hallucination_rate, n_extracted, restrict_to_corpus.
    """
    raw = extract_citations(generated_text)
    extracted_pairs = {_canon_pair((c["law"], c["num"])) for c in raw}
    gold = {_canon_pair(c) for c in gold_citations}
    corpus_articles = _canon_corpus(corpus_articles)

    if restrict_to_corpus:
        in_corpus = set(corpus_articles.keys())
        extracted_pairs = {p for p in extracted_pairs if p[0] in in_corpus}
        gold = {p for p in gold if p[0] in in_corpus}

    tp = len(extracted_pairs & gold)
    fp = len(extracted_pairs - gold)
    fn = len(gold - extracted_pairs)

    # A citation is a hallucination if its article number is not in the
    # corpus for that law (fabricated article), regardless of restrict_to_corpus.
    halluc = sum(
        1 for law, num in extracted_pairs
        if num not in corpus_articles.get(law, set())
    )

    return {
        "citation_precision":  tp / max(tp + fp, 1),
        "citation_recall":     tp / max(tp + fn, 1),
        "citation_f1":         2 * tp / max(2 * tp + fp + fn, 1),
        "hallucination_rate":  halluc / max(len(extracted_pairs), 1),
        "n_extracted":         len(extracted_pairs),
        "restrict_to_corpus":  restrict_to_corpus,
    }
