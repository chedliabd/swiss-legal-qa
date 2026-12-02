import math

from swiss_legal_qa.evaluation.metrics import citation_metrics

CORPUS = {
    "CO": {"41", "127"}, "OR": {"41", "127"},
    "LTF": {"42"}, "BGG": {"42"},
    "CP": {"111"}, "StGB": {"111"},
    "CPP": {"3"}, "StPO": {"3"},
}


def test_perfect_answer():
    m = citation_metrics("Selon l'art. 127 CO.", [("CO", "127")], CORPUS)
    assert (m["citation_precision"], m["citation_recall"], m["citation_f1"]) == (1.0, 1.0, 1.0)
    assert m["hallucination_rate"] == 0.0


def test_german_abbreviation_matches_french_gold_for_every_indexed_law():
    for text, gold in [
        ("Art. 41 OR", ("CO", "41")),
        ("Art. 42 BGG", ("LTF", "42")),
        ("Art. 111 StGB", ("CP", "111")),
        ("Art. 3 StPO", ("CPP", "3")),
    ]:
        assert citation_metrics(text, [gold], CORPUS)["citation_f1"] == 1.0, text


def test_invented_article_is_a_hallucination():
    m = citation_metrics("art. 9999 CO", [("CO", "127")], CORPUS)
    assert m["hallucination_rate"] == 1.0
    assert m["n_hallucinated"] == 1 and m["n_verifiable"] == 1


def test_correct_citation_to_non_indexed_law_is_not_a_hallucination():
    m = citation_metrics("Selon l'art. 8 CC.", [("CC", "8")], CORPUS)
    assert math.isnan(m["hallucination_rate"])   # nothing verifiable
    assert m["n_unverifiable"] == 1 and m["n_hallucinated"] == 0
    assert m["citation_f1"] == 1.0               # still counts for precision/recall in overall mode


def test_mixed_answer_rate_uses_verifiable_citations_only():
    m = citation_metrics("art. 127 CO, art. 9999 CO, art. 8 CC", [("CO", "127")], CORPUS)
    assert m["hallucination_rate"] == 0.5        # 1 of 2 verifiable
    assert m["n_unverifiable"] == 1


def test_restrict_to_corpus_drops_out_of_scope_citations_from_precision():
    gold = [("CO", "127"), ("CC", "8")]
    overall = citation_metrics("art. 127 CO", gold, CORPUS)
    restricted = citation_metrics("art. 127 CO", gold, CORPUS, restrict_to_corpus=True)
    assert overall["citation_recall"] == 0.5
    assert restricted["citation_recall"] == 1.0


def test_answer_without_citations():
    m = citation_metrics("Je ne sais pas.", [("CO", "127")], CORPUS)
    assert m["citation_recall"] == 0.0 and m["n_extracted"] == 0
    assert math.isnan(m["hallucination_rate"])
