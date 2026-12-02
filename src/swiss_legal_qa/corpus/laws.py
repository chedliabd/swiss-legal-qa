"""The retrieval corpus: which Swiss federal laws are indexed, and how each one is named.

This module is the single source of truth. Everything else (Fedlex download, XML parsing,
citation extraction, hallucination metrics, fine-tuning filter, benchmark strata) reads
the law list from here.

How the 20 laws were chosen (see ``notebooks/00_law_selection.ipynb`` and
``docs/law_selection.md`` for the numbers):

* rank every federal law by the number of ``swiss_doc2doc_ir`` **train** decisions that cite
  it (language editions of one law count once);
* keep the top 20 (each is available as current Akoma Ntoso XML in FR, DE and IT on Fedlex).

Selection uses the train split only. Validation and test coverage is reported as a check.
Order below = rank (1 = most cited). ``scripts/select_laws.py`` recomputes the ranking and
the notebook asserts that it still matches this list.

Naming rule: the *code* of a law is its French abbreviation without the final dot
(CO, LTF, CP, Cst, ...). The German and Italian abbreviations are aliases of the code
(OR -> CO, BGG -> LTF, StGB -> CP, ...). The official abbreviations are the ``shortForm``
values in the Fedlex XML metadata; a test checks them against the files.
"""
from __future__ import annotations

from dataclasses import dataclass, field

CROSS_CUTTING = "cross_cutting"
FAMILIES = (
    "private",             # Civil Code, Code of Obligations
    "civil_procedure",     # civil procedure, debt enforcement, federal civil procedure
    "criminal",            # Criminal Code
    "criminal_procedure",  # Criminal Procedure Code
    "social_insurance",    # general part + disability / accident / old-age / unemployment
    "administrative",      # administrative procedure, road traffic, direct federal tax
    CROSS_CUTTING,         # Federal Supreme Court Act and Constitution: cited in every area of law
)


@dataclass(frozen=True)
class Law:
    sr: str                      # systematic number, e.g. "220"
    code: str                    # canonical code = French abbreviation (CO, LTF, ...)
    family: str                  # one of FAMILIES; used to stratify the benchmark
    names: dict = field(repr=False)    # lang -> display name (start of every retrieval text)
    abbrevs: dict = field(repr=False)  # lang -> official abbreviation (Fedlex shortForm)
    train_decisions: int = 0     # train decisions citing the law when the selection was made

    @property
    def source(self) -> str:
        return f"SR{self.sr}"


def _law(sr, code, family, fr, de, it, ab_fr, ab_de, ab_it, n):
    return Law(sr, code, family,
               {"fr": fr, "de": de, "it": it},
               {"fr": ab_fr, "de": ab_de, "it": ab_it}, n)


# rank order: most to least cited (train decisions citing the law)
LAW_SPECS: tuple[Law, ...] = (
    _law("173.110", "LTF", CROSS_CUTTING,
         "Loi sur le Tribunal fédéral", "Bundesgesetz über das Bundesgericht", "Legge sul Tribunale federale",
         "LTF", "BGG", "LTF", 53749),
    _law("101", "Cst", CROSS_CUTTING,
         "Constitution fédérale de la Confédération suisse",
         "Bundesverfassung der Schweizerischen Eidgenossenschaft",
         "Costituzione federale della Confederazione Svizzera",
         "Cst", "BV", "Cost", 16383),
    _law("210", "CC", "private",
         "Code civil suisse", "Schweizerisches Zivilgesetzbuch", "Codice civile svizzero",
         "CC", "ZGB", "CC", 9632),
    _law("311.0", "CP", "criminal",
         "Code pénal suisse", "Schweizerisches Strafgesetzbuch", "Codice penale svizzero",
         "CP", "StGB", "CP", 8603),
    _law("220", "CO", "private",
         "Code des obligations suisse", "Schweizerisches Obligationenrecht", "Codice delle obbligazioni svizzero",
         "CO", "OR", "CO", 8420),
    _law("830.1", "LPGA", "social_insurance",
         "Loi fédérale sur la partie générale du droit des assurances sociales",
         "Bundesgesetz über den Allgemeinen Teil des Sozialversicherungsrechts",
         "Legge federale sulla parte generale del diritto delle assicurazioni sociali",
         "LPGA", "ATSG", "LPGA", 8286),
    _law("831.20", "LAI", "social_insurance",
         "Loi fédérale sur l'assurance-invalidité", "Bundesgesetz über die Invalidenversicherung",
         "Legge federale sull'assicurazione per l'invalidità",
         "LAI", "IVG", "LAI", 6873),
    _law("312.0", "CPP", "criminal_procedure",
         "Code de procédure pénale suisse", "Schweizerische Strafprozessordnung",
         "Codice di diritto processuale penale svizzero",
         "CPP", "StPO", "CPP", 4986),
    _law("272", "CPC", "civil_procedure",
         "Code de procédure civile suisse", "Schweizerische Zivilprozessordnung",
         "Codice di diritto processuale civile svizzero",
         "CPC", "ZPO", "CPC", 4803),
    _law("281.1", "LP", "civil_procedure",
         "Loi fédérale sur la poursuite pour dettes et la faillite", "Bundesgesetz über Schuldbetreibung und Konkurs",
         "Legge federale sulla esecuzione e sul fallimento",
         "LP", "SchKG", "LEF", 4121),
    _law("832.20", "LAA", "social_insurance",
         "Loi fédérale sur l'assurance-accidents", "Bundesgesetz über die Unfallversicherung",
         "Legge federale sull'assicurazione contro gli infortuni",
         "LAA", "UVG", "LAINF", 3254),
    _law("172.021", "PA", "administrative",
         "Loi fédérale sur la procédure administrative", "Bundesgesetz über das Verwaltungsverfahren",
         "Legge federale sulla procedura amministrativa",
         "PA", "VwVG", "PA", 3011),
    _law("831.201", "RAI", "social_insurance",
         "Règlement sur l'assurance-invalidité", "Verordnung über die Invalidenversicherung",
         "Ordinanza sull'assicurazione per l'invalidità",
         "RAI", "IVV", "OAI", 2958),
    _law("273", "PCF", "civil_procedure",
         "Loi fédérale de procédure civile fédérale", "Bundesgesetz über den Bundeszivilprozess",
         "Legge di procedura civile federale",
         "PCF", "BZP", "PC", 2619),
    _law("831.10", "LAVS", "social_insurance",
         "Loi fédérale sur l'assurance-vieillesse et survivants",
         "Bundesgesetz über die Alters- und Hinterlassenenversicherung",
         "Legge federale sull'assicurazione per la vecchiaia e per i superstiti",
         "LAVS", "AHVG", "LAVS", 2510),
    _law("837.0", "LACI", "social_insurance",
         "Loi fédérale sur l'assurance-chômage obligatoire et l'indemnité en cas d'insolvabilité",
         "Bundesgesetz über die obligatorische Arbeitslosenversicherung und die Insolvenzentschädigung",
         "Legge federale sull'assicurazione obbligatoria contro la disoccupazione e l'indennità per insolvenza",
         "LACI", "AVIG", "LADI", 2301),
    _law("832.202", "OLAA", "social_insurance",
         "Ordonnance sur l'assurance-accidents", "Verordnung über die Unfallversicherung",
         "Ordinanza sull'assicurazione contro gli infortuni",
         "OLAA", "UVV", "OAINF", 1618),
    _law("741.01", "LCR", "administrative",
         "Loi fédérale sur la circulation routière", "Strassenverkehrsgesetz",
         "Legge federale sulla circolazione stradale",
         "LCR", "SVG", "LCStr", 1545),
    _law("831.101", "RAVS", "social_insurance",
         "Règlement sur l'assurance-vieillesse et survivants",
         "Verordnung über die Alters- und Hinterlassenenversicherung",
         "Ordinanza sull'assicurazione per la vecchiaia e per i superstiti",
         "RAVS", "AHVV", "OAVS", 1346),
    _law("642.11", "LIFD", "administrative",
         "Loi fédérale sur l'impôt fédéral direct", "Bundesgesetz über die direkte Bundessteuer",
         "Legge federale sull'imposta federale diretta",
         "LIFD", "DBG", "LIFD", 1344),
)

LANGS = ("fr", "de", "it")

# ----------------------------------------------------------------------------- derived tables
SELECTED_SR: tuple[str, ...] = tuple(l.sr for l in LAW_SPECS)
INDEXED_SR: frozenset[str] = frozenset(SELECTED_SR)
BY_SR: dict[str, Law] = {l.sr: l for l in LAW_SPECS}
BY_CODE: dict[str, Law] = {l.code: l for l in LAW_SPECS}
RANK: dict[str, int] = {l.code: i for i, l in enumerate(LAW_SPECS, 1)}      # 1 = most cited

# Shape used by corpus/indexing.py: [{"sr", "langs": {lang: (display name, abbreviation)}}]
LAWS: list[dict] = [
    {"sr": l.sr, "langs": {lang: (l.names[lang], l.abbrevs[lang]) for lang in LANGS}}
    for l in LAW_SPECS
]

# Federal laws that decisions cite but that are NOT indexed (gold or answers citing them are
# recognised, then reported as "unverifiable", never as hallucinations). abbreviation -> code.
_OTHER_LAWS = {
    "KVG": "LAMal", "LAMal": "LAMal",                                  # health insurance, SR 832.10
    "IPRG": "LDIP", "LDIP": "LDIP",                                    # private international law, SR 291
    "AVIV": "OACI", "OACI": "OACI", "OADI": "OACI",                    # unemployment ordinance, SR 837.02
    "IRSG": "EIMP", "EIMP": "EIMP", "AIMP": "EIMP",                    # mutual legal assistance, SR 351.1
    "OHG": "LAVI", "LAVI": "LAVI", "LAV": "LAVI",                      # victim assistance, SR 312.5
    "MWSTG": "LTVA", "LTVA": "LTVA", "LIVA": "LTVA",                   # VAT act, SR 641.20
    "VVG": "LCA", "LCA": "LCA",                                        # insurance contract act, SR 221.229.1
    "ArG": "ArG",                                                      # labour act, SR 822.11
    "OG": "OG",                                                        # former supreme court act (repealed)
}
OTHER_LAW_ABBREVS = _OTHER_LAWS

# abbreviation (exact case) -> code, for every official abbreviation of an indexed law
ABBREV_TO_CODE: dict[str, str] = {}
for _l in LAW_SPECS:
    for _ab in {_l.code, *_l.abbrevs.values()}:
        if ABBREV_TO_CODE.setdefault(_ab, _l.code) != _l.code:
            raise ValueError(f"abbreviation {_ab!r} is used by two different laws")
for _ab, _code in _OTHER_LAWS.items():
    if ABBREV_TO_CODE.setdefault(_ab, _code) != _code:
        raise ValueError(f"abbreviation {_ab!r} is used by two different laws")
_lower: dict[str, str] = {}
for _ab, _code in ABBREV_TO_CODE.items():
    if _lower.setdefault(_ab.lower(), _code) != _code:
        raise ValueError(f"abbreviations differing only by case map to different laws: {_ab!r}")

# only the entries whose abbreviation differs from the code (OR -> CO, BGG -> LTF, ...)
LAW_ALIASES: dict[str, str] = {ab: code for ab, code in ABBREV_TO_CODE.items() if ab != code}

INDEXED_CODES: frozenset[str] = frozenset(BY_CODE)
# every surface form of an indexed law (CO, OR, LTF, BGG, ...)
INDEXED_LAW_ABBREVS: frozenset[str] = frozenset(ab for ab, c in ABBREV_TO_CODE.items() if c in INDEXED_CODES)


def canon_law(law: str) -> str:
    """Canonical code of a law abbreviation (OR -> CO, StGB -> CP, ...); unknown values pass through."""
    law = str(law)
    return ABBREV_TO_CODE.get(law) or _lower.get(law.lower(), law)


def family_of(law: str) -> str | None:
    """Domain family of an indexed law (given any abbreviation), else None."""
    spec = BY_CODE.get(canon_law(law))
    return spec.family if spec else None


def primary_family(laws) -> str | None:
    """Family that stratifies the benchmark, from the laws a case cites (any abbreviations).

    The family of the **rarest substantive** corpus law (rarity = rank, see the module docstring).
    The cross-cutting laws (LTF, Cst) appear in every area of law, so they decide only when nothing
    else is cited: such a case is ``cross_cutting`` (procedure / constitutional guarantees only).
    Returns None if the case cites no corpus law.
    """
    codes = {canon_law(x) for x in laws} & INDEXED_CODES
    pool = {c for c in codes if BY_CODE[c].family != CROSS_CUTTING} or codes
    return BY_CODE[max(pool, key=RANK.__getitem__)].family if pool else None
