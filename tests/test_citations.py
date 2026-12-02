from swiss_legal_qa.data.citations import detokenize, extract_citations, extract_gold_from_ner


def pairs(text):
    return {(c["law"], c["num"]) for c in extract_citations(text)}


def test_extracts_french_german_italian_forms():
    assert pairs("selon l'art. 127 CO") == {("CO", "127")}
    assert pairs("gemäss Art. 41 OR") == {("OR", "41")}
    assert pairs("ai sensi dell'art. 97 CO") == {("CO", "97")}


def test_abbreviation_first_and_bare_number_forms():
    assert ("CO", "127") in pairs("CO Art. 127")
    assert ("CP", "70") in pairs("voir 70 CP")


def test_article_with_letter_suffix():
    assert pairs("art. 6a CO") == {("CO", "6a")}


def test_full_law_name_is_normalised():
    assert pairs("article 127 du Code des obligations") == {("CO", "127")}


def test_no_citation_in_plain_text():
    assert pairs("Le contrat est nul.") == set()


def test_ner_gold_binds_article_list_to_following_law():
    # "art. 100, 90 LTF" -> both articles belong to LTF
    tokens = ["art", ".", "100", ",", "90", "LTF"]
    got = {(c["law"], c["num"]) for c in extract_gold_from_ner(tokens, [0] * len(tokens))}
    assert got == {("LTF", "100"), ("LTF", "90")}


def test_ner_gold_qualifier_list_is_not_read_as_articles():
    # "art. 42 cpv. 1 e 2 LTF" -> only article 42 (1 and 2 are paragraphs)
    tokens = ["art", ".", "42", "cpv", ".", "1", "e", "2", "LTF"]
    got = {(c["law"], c["num"]) for c in extract_gold_from_ner(tokens, [0] * len(tokens))}
    assert got == {("LTF", "42")}


def test_ner_gold_ruling_citation_is_a_boundary():
    tokens = ["art", ".", "9", "ATF", "140", "III", "264", "CO"]
    labels = [0, 0, 0, 1, 2, 2, 2, 0]
    assert extract_gold_from_ner(tokens, labels) == []


def test_detokenize_fixes_spacing_before_punctuation():
    assert detokenize(["Le", "juge", ",", "alors", "."]) == "Le juge, alors."


def test_latin_suffix_articles_are_extracted():
    assert pairs("art. 128bis CP et art. 269quater CPP") == {("CP", "128bis"), ("CPP", "269quater")}
    assert pairs("Art. 66abis StGB") == {("StGB", "66abis")}


def test_new_laws_in_three_languages():
    assert pairs("gemäss Art. 6 ATSG, Art. 28 Abs. 2 IVG und Art. 8 BV") == {("ATSG", "6"), ("IVG", "28"), ("BV", "8")}
    assert pairs("ai sensi dell'art. 16 LPGA e dell'art. 12 LEF") == {("LPGA", "16"), ("LEF", "12")}
    assert pairs("art. 219 LP, art. 8 CC, art. 61 LAA, art. 25 RAI") == {("LP", "219"), ("CC", "8"), ("LAA", "61"), ("RAI", "25")}


def test_abbreviations_are_case_sensitive_so_ordinary_words_are_not_laws():
    assert pairs("the cost 5000 CHF, or 12 or 15") == set()
    assert pairs("Or, le recourant soutient, art. 41 or") == set()


def test_ner_gold_uses_canonical_codes_and_exact_case():
    tokens = ["art", ".", "6", "ATSG", ";", "art", ".", "8", "Cst", ".", "Or", ",", "art", ".", "9", "BV"]
    got = {(c["law"], c["num"]) for c in extract_gold_from_ner(tokens, [0] * len(tokens))}
    assert got == {("LPGA", "6"), ("Cst", "8"), ("Cst", "9")}
    tokens = ["art", ".", "128bis", "StGB"]
    assert extract_gold_from_ner(tokens, [0] * 4) == [{"law": "CP", "num": "128bis"}]


def test_ner_gold_ff_suffix_means_and_following_not_a_letter():
    tokens = ["art", ".", "72ff", "LTF"]
    assert extract_gold_from_ner(tokens, [0] * 4) == [{"law": "LTF", "num": "72"}]
