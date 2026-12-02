from swiss_legal_qa.evaluation.breakdown import ltf_share_of_correct, rescore_without
from swiss_legal_qa.evaluation.scoring import score_record

CORPUS = {"LTF": {"95", "105"}, "CC": {"1", "2", "3"}, "CO": {"41"}}


def _rec(answer, pipeline="p"):
    return {"id": "a", "pipeline": pipeline, "language": "fr", "answer": answer}


GOLD = {"a": [("LTF", "95"), ("CC", "2")]}


def test_without_a_dropped_law_it_reproduces_the_corpus_f1():
    for text in ("art. 95 LTF et art. 2 CC", "art. 105 LTF", "rien"):
        ours = rescore_without([_rec(text)], GOLD, CORPUS, drop=None).iloc[0]["f1"]
        theirs = score_record({**_rec(text), "retrieved": None}, GOLD["a"], CORPUS)["f1"]
        assert abs(ours - theirs) < 1e-9


def test_ltf_is_removed_from_both_sides():
    # LTF 95 is correct but ignored; only the CC article counts: cited CC 2 (right) and CC 3 (wrong)
    row = rescore_without([_rec("art. 95 LTF, art. 2 CC et art. 3 CC")], GOLD, CORPUS, drop="LTF").iloc[0]
    assert row["n_gold"] == 1 and row["n_cited"] == 2 and row["tp"] == 1
    assert abs(row["f1"] - 2 / 3) < 1e-9


def test_a_gold_list_with_only_ltf_has_no_gold_left():
    row = rescore_without([_rec("art. 95 LTF")], {"a": [("LTF", "95")]}, CORPUS, drop="LTF").iloc[0]
    assert row["n_gold"] == 0


def test_share_of_correct_citations_that_are_ltf():
    df = ltf_share_of_correct([_rec("art. 95 LTF et art. 2 CC"), _rec("art. 95 LTF", "q")], {"a": GOLD["a"]}, CORPUS)
    assert df.loc["p", "correct"] == 2 and df.loc["p", "share_of_correct_in_law"] == 0.5
    assert df.loc["q", "share_of_correct_in_law"] == 1.0
