"""Extract Swiss legal citations from generated text.

Handles multilingual surface forms (FR/DE/IT) for common SR 220 and
adjacent law abbreviations. Returns normalized (law_abbr, article_num)
pairs suitable for precision/recall against gold_citations.
"""
from __future__ import annotations

import re

# Law abbreviations across FR/DE/IT. Sort longest-first to avoid partial
# matches if abbreviations are extended in the future.
_LAW_ABBREVS = (
    # Code of Obligations
    "OR", "CO",
    # Civil Code
    "ZGB", "CC",
    # Criminal Code
    "StGB", "CP",
    # Federal Supreme Court Act
    "BGG", "LTF",
    # Civil Procedure Code
    "ZPO", "CPC",
    # Administrative Procedure Act
    "VwVG", "PA",
    # Debt Enforcement and Bankruptcy
    "SchKG", "LP",
    # VAT Act
    "MWSTG", "LTVA",
    # Insurance Contract Act
    "VVG", "LCA",
    # Labor Code
    "ArG",
)

_LAW_PATTERN = "|".join(re.escape(a) for a in sorted(_LAW_ABBREVS, key=len, reverse=True))
_LAW_TOKEN = r"\[?(" + _LAW_PATTERN + r")\]?"

# Matches: Art./art./Article/article/Artikel + number (optional sub-parts) + law abbrev
# Also: law abbrev + Art. + number (less common but appears in German decisions)
_CITATION_RE = re.compile(
    r"""
    (?:
        # art-first: "Art. 42 al. 1 OR"  /  "art. 42 Abs. 2 ZGB"
        [Aa]rt(?:icle|ikel)?\.?\s+(\d+(?:[a-z])?)\s*
        (?:(?:al|Abs|cpv|Ziff|lit|let)\.?\s*\d+\s*)*
        (?:et\s+s\.?\s*)?
        """ + _LAW_TOKEN + r"""
        |
        # law-first: "OR Art. 42" or "[CO] Art. 42"
        """ + _LAW_TOKEN + r"""\s+
        [Aa]rt\.?\s+(\d+(?:[a-z])?)
    )
    """,
    re.VERBOSE,
)


def extract_citations(text: str) -> list[dict]:
    """Return list of {law, num} dicts extracted from *text*.

    Duplicates are preserved so callers can count frequency if needed;
    use a set comprehension to deduplicate.
    """
    results = []
    for m in _CITATION_RE.finditer(text):
        if m.group(1) and m.group(2):
            # art-first form
            results.append({"law": m.group(2), "num": m.group(1)})
        elif m.group(3) and m.group(4):
            # law-first form
            results.append({"law": m.group(3), "num": m.group(4)})
    return results
