"""Extract Swiss legal citations from generated text.

Handles multilingual surface forms (FR/DE/IT) for common SR 220 and
adjacent law abbreviations. Returns normalized (law_abbr, article_num)
pairs suitable for precision/recall against gold_citations.
"""
from __future__ import annotations

import re

# law abbreviations fr de it sort longest first avoid partial
# matches if abbreviations grow later
_LAW_ABBREVS = (
    # code of obligations
    "OR", "CO",
    # civil code
    "ZGB", "CC",
    # criminal code
    "StGB", "CP",
    # federal supreme court act
    "BGG", "LTF",
    # civil procedure code
    "ZPO", "CPC",
    # administrative procedure act
    "VwVG", "PA",
    # debt enforcement and bankruptcy
    "SchKG", "LP",
    # VAT act
    "MWSTG", "LTVA",
    # insurance contract act
    "VVG", "LCA",
    # labor code
    "ArG",
)

_LAW_CANON = {a.lower(): a for a in _LAW_ABBREVS}
_LAW_PATTERN = "|".join(re.escape(a) for a in sorted(_LAW_ABBREVS, key=len, reverse=True))
_LAW_TOKEN = r"(?<!\w)\[?(" + _LAW_PATTERN + r")\]?(?!\w)"

# Full law names commonly emitted by models or present after placeholder
# rehydration. Normalise them to the same abbreviations used elsewhere.
_LAW_NAME_ALIASES = {
    # SR 220: Code of Obligations / Obligationenrecht
    "code des obligations": "CO",
    "codice delle obbligazioni": "CO",
    "obligationenrecht": "OR",
    "schweizerischen obligationenrechts": "OR",
    "schweizerische obligationenrecht": "OR",
    # Swiss Civil Code
    "code civil": "CC",
    "codice civile": "CC",
    "zivilgesetzbuch": "ZGB",
    # Criminal Code
    "code pénal": "CP",
    "code penal": "CP",
    "codice penale": "CP",
    "strafgesetzbuch": "StGB",
}
_LAW_NAME_PATTERN = "|".join(
    re.escape(a) for a in sorted(_LAW_NAME_ALIASES, key=len, reverse=True)
)
_LAW_NAME_TOKEN = r"(" + _LAW_NAME_PATTERN + r")"

# Match both compact legal citations and natural-language citations:
#   Art. 127 CO / art. 127 [CO] / CO Art. 127 / CO 127 / 127 CO
#   article 127 du Code des obligations / Artikel 127 Obligationenrecht
_CITATION_RE = re.compile(
    r"""
    (?:
        # art first + abbreviation/name
        (?:[Aa]rt(?:icle|ikel|icolo)?\.?|[Aa]rt\.)\s+(\d+(?:[a-z])?)\s*
        (?:(?:al|Abs|cpv|Ziff|lit|let)\.?\s*\d+\s*)*
        (?:et\s+s\.?\s*)?
        (?:de\s+l['’]?|du|de\s+la|des|del|della|delle|im|im\s+|des\s+)?\s*
        (?:""" + _LAW_TOKEN + r"""|""" + _LAW_NAME_TOKEN + r""")
        |
        # abbreviation first
        """ + _LAW_TOKEN + r"""\s+(?:[Aa]rt\.?\s*)?(\d+(?:[a-z])?)
        |
        # bare number first: "127 CO", "716 OR", "70 CP"
        (?<!\d)(\d+(?:[a-z])?)\s+""" + _LAW_TOKEN + r"""
    )
    """,
    re.VERBOSE | re.IGNORECASE,
)


def extract_citations(text: str) -> list[dict]:
    """Return list of {law, num} dicts extracted from *text*.

    Duplicates are preserved so callers can count frequency if needed;
    use a set comprehension to deduplicate.
    """
    results = []
    for m in _CITATION_RE.finditer(text):
        if m.group(1) and (m.group(2) or m.group(3)):
            # art first form: abbreviation or full law name
            law = m.group(2) or _LAW_NAME_ALIASES.get(m.group(3).lower(), m.group(3))
            results.append({"law": _LAW_CANON.get(str(law).lower(), law), "num": m.group(1)})
        elif m.group(4) and m.group(5):
            # law first form
            law = _LAW_CANON.get(m.group(4).lower(), m.group(4))
            results.append({"law": law, "num": m.group(5)})
        elif m.group(6) and m.group(7):
            # bare number first form
            law = _LAW_CANON.get(m.group(7).lower(), m.group(7))
            results.append({"law": law, "num": m.group(6)})
    return results
