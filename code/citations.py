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
    # criminal procedure code
    "StPO", "CPP",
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


# --- NER-based gold extraction (rcds/swiss_citation_extraction) ----------------
#
# That dataset gives tokenised considerations + token labels
# (O / B-CITATION / I-CITATION / B-LAW / I-LAW). The law abbreviation is usually
# NOT inside the B-LAW span: it follows the article(s) and governs a whole list,
# e.g. "art. 100 al. 1, 90 LTF" -> (LTF,100) and (LTF,90). We walk the tokens,
# collect article numbers, and bind them to the next governing law abbreviation.
# Recognising a broad set of federal abbreviations keeps gold complete even for
# laws outside our retrieval corpus (scored separately via restrict_to_corpus).

_NER_GOLD_LAWS = dict(_LAW_CANON)
_NER_GOLD_LAWS.update({a.lower(): c for a, c in {
    "BV": "BV", "Cst": "BV", "Cost": "BV",            # federal constitution
    "ATSG": "ATSG", "LPGA": "ATSG",                    # social insurance general part
    "DBG": "DBG", "LIFD": "DBG",                        # direct federal tax
    "OG": "OG",                                         # former supreme court act
}.items()})

_NER_ART_KW = {"art", "article", "artikel", "articolo", "articoli", "artt"}
_NER_QUALIF = {"al", "cpv", "abs", "ch", "lit", "let", "lett",
               "ziff", "cifra", "n", "no", "nr", "num", "par"}
_NER_CONNECT = {",", ";", "e", "et", "ed", "und", "&", "/"}
_NER_PUNCT = {".", "(", ")", "[", "]", ":", "«", "»", '"', "'"}
_NER_NUM_RE = re.compile(r"^\d+[a-z]?$")


def extract_gold_from_ner(tokens: list[str], labels: list[int]) -> list[dict]:
    """Return [{law, num}] from a token / NER-label sequence.

    Labels follow the dataset's ClassLabel order:
    0=O, 1=B-CITATION, 2=I-CITATION, 3=B-LAW, 4=I-LAW. Citation (ruling) spans
    act as hard boundaries so an article list never leaks across them.
    """
    gold: list[tuple[str, str]] = []
    pending: list[str] = []
    # ctx tracks whether the next number continues an article list or a qualifier
    # (al./cpv./ch. ...) list, so "art. 42 cpv. 1 e 2 LTF" yields only article 42.
    ctx = None  # art_exp | art | art_list | qual_exp | qual | qual_list | None
    for tok, lab in zip(tokens, labels):
        low = tok.lower()
        if lab in (1, 2):                      # ruling citation -> boundary
            pending, ctx = [], None
            continue
        if low in _NER_ART_KW:
            ctx = "art_exp"
            continue
        if low in _NER_QUALIF:
            ctx = "qual_exp"
            continue
        if _NER_NUM_RE.match(low):
            if ctx in ("art_exp", "art_list"):
                pending.append(low)
                ctx = "art"
            elif ctx in ("qual_exp", "qual_list"):
                ctx = "qual"
            else:
                ctx = None
            continue
        if low in _NER_CONNECT:
            if ctx in ("art", "art_exp"):
                ctx = "art_list"
            elif ctx == "qual":
                ctx = "qual_list"
            continue
        if low in _NER_GOLD_LAWS:
            for num in pending:
                gold.append((_NER_GOLD_LAWS[low], num))
            pending, ctx = [], None
            continue
        if tok in _NER_PUNCT:
            continue
        pending, ctx = [], None                # any other word ends the citation

    seen, out = set(), []
    for law, num in gold:
        if (law, num) not in seen:
            seen.add((law, num))
            out.append({"law": law, "num": num})
    return out


def detokenize(tokens: list[str]) -> str:
    """Join NER tokens back into readable text (fix spacing before punctuation)."""
    return re.sub(r"\s+([,.;:)\]»])", r"\1", " ".join(tokens))
