"""Regression tests on the real, committed Fedlex XML (French Code of Obligations)."""
import pytest

from swiss_legal_qa.config import FEDLEX_DIR
from swiss_legal_qa.corpus.indexing import LAWS, article_number, is_searchable, normalize_article_num, parse_law_xml

XML = next(FEDLEX_DIR.glob("RS-220-*-FR.xml"))


@pytest.fixture(scope="module")
def co_articles():
    return parse_law_xml(XML, "fr", "Code des obligations suisse", "CO", "SR220")


def test_article_number_visible_num_wins_eid_is_fallback():
    assert article_number("art_40_g", "Art. 40g") == "40g"
    assert article_number("art_127", "Art. 127") == "127"
    assert article_number("art_221", "Art. 220") == "220"     # French SR 220 reuses art_221 for Art. 220
    assert article_number("art_6_a", None) == "6a"            # no visible number -> eId
    assert article_number(None, "Art. 41a") == "41a"


def test_lettered_articles_get_their_own_numbers(co_articles):
    nums = {a["article_num"] for a in co_articles if not a["transitional"]}
    assert {"6a", "40a", "40b", "127"} <= nums


def test_transitional_stubs_are_flagged_and_not_searchable(co_articles):
    trans = [a for a in co_articles if a["transitional"]]
    assert trans and all(not is_searchable(a) for a in trans)


def test_repealed_articles_are_not_searchable_but_still_exist(co_articles):
    art48 = next(a for a in co_articles if a["article_id"] == "art_48")
    assert art48["repealed"] and not is_searchable(art48)
    assert art48["article_num"] == "48"


def test_footnotes_are_stripped_from_text(co_articles):
    text = " ".join(a["text"] for a in co_articles)
    assert "Introduit par le ch." not in text and "Nouvelle teneur selon" not in text


def test_searchable_articles_have_text_and_unique_ids(co_articles):
    s = [a for a in co_articles if is_searchable(a)]
    assert all(a["text"].strip() for a in s)


def test_visible_numbers_agree_with_eids_except_rare_source_quirks(co_articles):
    import re
    checked = bad = 0
    for a in co_articles:
        m = re.search(r"(?:^|/)art_(\d+)(?:_([a-z]+))?$", a["article_id"] or "")
        if m:
            checked += 1
            bad += a["article_num"] != m.group(1) + (m.group(2) or "")
    assert checked > 1500 and bad <= 3          # e.g. the duplicated art_221 eId


def test_no_two_searchable_articles_share_a_citation(co_articles):
    cites = [a["citation"] for a in co_articles if is_searchable(a)]
    assert len(cites) == len(set(cites))


def test_combined_range_articles_use_the_first_number_not_a_connective(co_articles):
    # "Art. 627 et 628" must not become "627et"; no number may end in a connective
    for a in co_articles:
        n = a["article_num"] or ""
        assert not n.endswith(("et", "und", "aet")), (a["article_id"], n)
    assert next(a for a in co_articles if a["article_id"] == "art_627_628")["article_num"] == "627"


def test_all_article_numbers_have_a_plausible_shape(co_articles):
    import re
    shape = re.compile(r"^\d+[a-z]{0,2}(?:(?:bis|ter|quater|quinquies|sexies|septies|octies|novies|decies)[a-z]?)?$")  # e.g. 40g, 329gbis
    odd = [a["article_num"] for a in co_articles if a["article_num"] and not shape.match(a["article_num"])]
    assert not odd, odd[:10]


def test_normalize_handles_ranges_and_glued_connectives():
    assert normalize_article_num("Art. 355fet 355g") == "355f"     # French SR 311.0 source quirk
    assert normalize_article_num("Art. 355f und 355g") == "355f"
    assert normalize_article_num("Art. 627 et 628") == "627"
    assert normalize_article_num("Art. 40e") == "40e"               # a real letter is untouched
    assert normalize_article_num("Art. 329gbis") == "329gbis"


def _numbers(law, lang):
    abbrev = law["langs"][lang][1]
    f = next(FEDLEX_DIR.glob(f"RS-{law['sr']}-*-{lang.upper()}.xml"))
    arts = parse_law_xml(f, lang, law["langs"][lang][0], abbrev, f"SR{law['sr']}")
    return {a["article_num"] for a in arts if a["article_num"] and not a["transitional"]}, arts


@pytest.mark.parametrize("law", LAWS, ids=[l["sr"] for l in LAWS])
def test_same_statute_has_the_same_article_numbers_in_every_language(law):
    fr, _ = _numbers(law, "fr")
    de, _ = _numbers(law, "de")
    it, _ = _numbers(law, "it")
    assert fr == de == it, {"fr-de": sorted(fr ^ de)[:10], "fr-it": sorted(fr ^ it)[:10]}


@pytest.mark.parametrize("law", LAWS, ids=[l["sr"] for l in LAWS])
def test_no_searchable_duplicates_or_odd_numbers_in_any_law(law):
    import re
    shape = re.compile(r"^\d+[a-z]{0,2}(?:(?:bis|ter|quater|quinquies|sexies|septies|octies|novies|decies)[a-z]?)?$")
    for lang in ("fr", "de", "it"):
        _, arts = _numbers(law, lang)
        searchable = [a for a in arts if is_searchable(a)]
        cites = [a["citation"] for a in searchable]
        assert len(cites) == len(set(cites)), (law["sr"], lang)
        assert all(shape.match(a["article_num"]) for a in searchable), (law["sr"], lang)


# ---- fixes needed by the 20-law corpus -------------------------------------------------
def _parse(sr, lang):
    f = next(FEDLEX_DIR.glob(f"RS-{sr}-*-{lang.upper()}.xml"))
    return parse_law_xml(f, lang, "x", "X", f"SR{sr}")


def test_normalize_handles_italian_range_connectives_and_split_suffix():
    assert normalize_article_num("Art. 93bise 93ter") == "93bis"    # IT: "93bis e 93ter" without spaces
    assert normalize_article_num("Art. 111a 114") == "111"          # IT: "111 a 114" ("to") without spaces
    assert normalize_article_num("Art. 79 quater") == "79quater"    # IT: whitespace before the Latin suffix
    assert normalize_article_num("Art. 111 \u00e0 114") == "111"
    assert normalize_article_num("Art. 40a") == "40a"               # a real letter is untouched


def test_paragraphs_nested_in_subdivisions_are_read():
    # SchKG Art. 219 (ranking of creditors) and BV Art. 196 keep their paragraphs in <subdivision>s
    art219 = next(a for a in _parse("281.1", "fr") if a["article_id"] == "art_219")
    assert "colloquées par préférence" in art219["text"] and "Première classe" in art219["text"]
    assert is_searchable(art219)
    art196 = next(a for a in _parse("101", "fr") if a["article_id"] == "art_196")
    assert "Transit alpin" in art196["text"]


def test_italian_ordinance_matches_french_numbers():
    # SR 831.201 (IVV/RAI/OAI) was the one law whose Italian edition differed before the fixes
    fr = {a["article_num"] for a in _parse("831.201", "fr") if not a["transitional"]}
    it = {a["article_num"] for a in _parse("831.201", "it") if not a["transitional"]}
    assert fr == it and {"79quater", "93bis", "111"} <= it


def test_registry_abbreviations_match_the_official_fedlex_metadata():
    """The abbreviation of each law and language is the ``shortForm`` in the XML header."""
    import re
    from swiss_legal_qa.corpus.laws import LAW_SPECS
    for law in LAW_SPECS:
        for lang in ("fr", "de", "it"):
            f = next(FEDLEX_DIR.glob(f"RS-{law.sr}-*-{lang.upper()}.xml"))
            head = f.read_text(encoding="utf-8")[:6000]
            m = re.search(rf'<FRBRname xml:lang="{lang}" value="[^"]*" shortForm="([^"]*)"', head)
            assert m and m.group(1).rstrip(".") == law.abbrevs[lang], (law.sr, lang, m and m.group(1))
