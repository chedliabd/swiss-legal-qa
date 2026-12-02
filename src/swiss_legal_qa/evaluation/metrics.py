"""Evaluation metrics for the Swiss legal QA pipelines.

Primary entry point: :func:`citation_metrics`.

Definitions
-----------
* A *citation* is a ``(law, article)`` pair extracted from the answer text.
* Precision / recall / F1 compare extracted citations with the gold citations.
* A citation is *verifiable* if its law is one of the indexed laws (we know every
  valid article number of those laws). It is a *hallucination* if it is
  verifiable and the article number does not exist in that law.
  Citations to laws outside the index (e.g. KVG, IPRG) are *unverifiable*: they are
  reported separately and never counted as hallucinations.
"""
from __future__ import annotations

from ..data.citations import LAW_ALIASES, canon_law, extract_citations  # noqa: F401 (re-exported)


def _canon_pair(pair) -> tuple[str, str]:
    law, num = pair
    return (canon_law(law), str(num))


def _canon_corpus(corpus_articles: dict[str, set]) -> dict[str, set]:
    out: dict[str, set] = {}
    for law, nums in corpus_articles.items():
        out.setdefault(canon_law(law), set()).update(str(n) for n in nums)
    return out


def citation_metrics(
    generated_text: str,
    gold_citations: list[tuple[str, str]],
    corpus_articles: dict[str, set],
    restrict_to_corpus: bool = False,
) -> dict:
    """Compute citation precision, recall, F1 and hallucination statistics.

    Args:
        generated_text:    Raw answer string from any pipeline.
        gold_citations:    ``(law_abbr, article_num)`` tuples from the benchmark.
        corpus_articles:   ``{law_abbr: {valid article nums}}`` (``corpus_articles.json``).
        restrict_to_corpus: If True, drop citations to non-indexed laws from both the
                            extracted and the gold side before scoring precision/recall.

    Returns:
        ``citation_precision``, ``citation_recall``, ``citation_f1`` (0..1);
        ``hallucination_rate`` (hallucinated / verifiable, NaN if the answer has no
        verifiable citation); ``n_extracted``, ``n_verifiable``, ``n_hallucinated``,
        ``n_unverifiable``; ``restrict_to_corpus``.
    """
    raw = extract_citations(generated_text)
    all_extracted = {_canon_pair((c["law"], c["num"])) for c in raw}
    extracted = set(all_extracted)
    gold = {_canon_pair(c) for c in gold_citations}
    corpus = _canon_corpus(corpus_articles)
    indexed = set(corpus)

    # Hallucination is decided on the full extracted set (verifiable citations only).
    verifiable = {p for p in extracted if p[0] in indexed}
    hallucinated = {p for p in verifiable if p[1] not in corpus[p[0]]}

    if restrict_to_corpus:
        extracted = verifiable
        gold = {p for p in gold if p[0] in indexed}

    tp = len(extracted & gold)
    fp = len(extracted - gold)
    fn = len(gold - extracted)

    return {
        "citation_precision": tp / max(tp + fp, 1),
        "citation_recall": tp / max(tp + fn, 1),
        "citation_f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "hallucination_rate": (len(hallucinated) / len(verifiable)) if verifiable else float("nan"),
        "n_extracted": len(all_extracted),
        "n_verifiable": len(verifiable),
        "n_hallucinated": len(hallucinated),
        "n_unverifiable": len(all_extracted) - len(verifiable),
        "restrict_to_corpus": restrict_to_corpus,
    }
