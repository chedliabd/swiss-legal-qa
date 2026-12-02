"""Extract Swiss legal citations from generated text and from NER-labelled court text.

Law abbreviations come from the registry in ``corpus/laws.py`` (the 20 indexed laws in
FR/DE/IT, plus a few well-known laws that are not indexed). Returns ``(law, article)``
pairs suitable for precision/recall against gold citations.

Abbreviations are matched **case-sensitively** (``CO``, ``OR``, ``Cst``): the article
keywords ("art.", "Artikel") stay case-insensitive, but ``cost`` or ``or`` in running text
must not be read as the Constitution or the Code of Obligations.
"""
from __future__ import annotations

import re

from ..corpus.laws import ABBREV_TO_CODE, LAW_ALIASES, canon_law  # noqa: F401 (re-exported)

_LAW_ABBREVS = tuple(sorted(ABBREV_TO_CODE, key=len, reverse=True))   # longest first: no partial matches

_LAW_CANON = {a.lower(): a for a in _LAW_ABBREVS}
_LAW_PATTERN = "|".join(re.escape(a) for a in _LAW_ABBREVS)
_LAW_TOKEN = r"(?<!\w)\[?((?-i:" + _LAW_PATTERN + r"))\]?(?!\w)"

# Article numbers: digits, up to two letters (40g), optional Latin suffix (128bis, 269quater,
# 329gbis). The suffix is matched lower-case only so "127 CO" is not read as "127C" + "O".
_LATIN = "bis|ter|quater|quinquies|sexies|septies|octies|novies|decies"
_NUM = r"(\d+(?-i:[a-z]{0,2}(?:(?:" + _LATIN + r")[a-z]?)?))"

# Full law names commonly emitted by models or present after placeholder rehydration.
# Lower-cased name -> abbreviation (a surface form that exists in ``ABBREV_TO_CODE``).
_LAW_NAME_ALIASES = {
    # SR 220
    "code des obligations": "CO",
    "codice delle obbligazioni": "CO",
    "obligationenrecht": "OR",
    "schweizerischen obligationenrechts": "OR",
    "schweizerische obligationenrecht": "OR",
    # SR 210
    "code civil": "CC",
    "codice civile": "CC",
    "zivilgesetzbuch": "ZGB",
    # SR 311.0
    "code pénal": "CP",
    "code penal": "CP",
    "codice penale": "CP",
    "strafgesetzbuch": "StGB",
    # SR 312.0
    "code de procédure pénale": "CPP",
    "codice di procedura penale": "CPP",
    "strafprozessordnung": "StPO",
    # SR 272
    "code de procédure civile": "CPC",
    "codice di procedura civile": "CPC",
    "zivilprozessordnung": "ZPO",
    # SR 101
    "constitution fédérale": "Cst",
    "costituzione federale": "Cost",
    "bundesverfassung": "BV",
    # SR 173.110
    "loi sur le tribunal fédéral": "LTF",
    "legge sul tribunale federale": "LTF",
    "bundesgerichtsgesetz": "BGG",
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
        (?:[Aa]rt(?:icle|ikel|icolo)?\.?|[Aa]rt\.)\s+""" + _NUM + r"""\s*
        (?:(?:al|Abs|cpv|Ziff|lit|let)\.?\s*\d+\s*)*
        (?:et\s+s\.?\s*)?
        (?:de\s+l['’]?|du|de\s+la|des|del|della|delle|im|im\s+|des\s+)?\s*
        (?:""" + _LAW_TOKEN + r"""|""" + _LAW_NAME_TOKEN + r""")
        |
        # abbreviation first
        """ + _LAW_TOKEN + r"""\s+(?:[Aa]rt\.?\s*)?""" + _NUM + r"""
        |
        # bare number first: "127 CO", "716 OR", "70 CP"
        (?<!\d)""" + _NUM + r"""\s+""" + _LAW_TOKEN + r"""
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
            results.append({"law": law, "num": m.group(1)})
        elif m.group(4) and m.group(5):
            # law first form
            results.append({"law": m.group(4), "num": m.group(5)})
        elif m.group(6) and m.group(7):
            # bare number first form
            results.append({"law": m.group(7), "num": m.group(6)})
    return results


# --- NER-based gold extraction (rcds/swiss_citation_extraction) ----------------
#
# That dataset gives tokenised considerations + token labels
# (O / B-CITATION / I-CITATION / B-LAW / I-LAW). The law abbreviation is usually
# NOT inside the B-LAW span: it follows the article(s) and governs a whole list,
# e.g. "art. 100, 90 LTF" -> (LTF,100) and (LTF,90). A qualifier list ("al. 1, 90")
# is read as paragraph numbers, not as a further article. We walk the tokens,
# collect article numbers, and bind them to the next governing law abbreviation.
# Recognising a broad set of federal abbreviations keeps gold complete even for
# laws outside our retrieval corpus (scored separately via restrict_to_corpus).

# Gold laws are stored by canonical code (OR -> CO, BGG -> LTF, ...), so a benchmark case reads the
# same in every language. Tokens must match an official abbreviation exactly ("Or," is a French
# conjunction, not the Code of Obligations).
_NER_GOLD_LAWS = dict(ABBREV_TO_CODE)

_NER_ART_KW = {"art", "article", "artikel", "articolo", "articoli", "artt"}
_NER_QUALIF = {"al", "cpv", "abs", "ch", "lit", "let", "lett",
               "ziff", "cifra", "n", "no", "nr", "num", "par"}
_NER_CONNECT = {",", ";", "e", "et", "ed", "und", "&", "/"}
_NER_PUNCT = {".", "(", ")", "[", "]", ":", "«", "»", '"', "'"}
_NER_NUM_RE = re.compile(r"^\d+[a-z]{0,2}(?:(?:" + _LATIN + r")[a-z]?)?$")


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
        law_key = tok[:-1] if len(tok) > 1 and tok.endswith(".") else tok   # "Cst." as one token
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
                # "72ff" = "Art. 72 ff." ("and following"): no article is numbered with a trailing "ff"
                pending.append(re.sub(r"(?<=\d)ff$", "", low))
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
        if law_key in _NER_GOLD_LAWS:
            for num in pending:
                gold.append((_NER_GOLD_LAWS[law_key], num))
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
