import pandas as pd

from swiss_legal_qa.evaluation.scoring import paired_vs, score_record, summarize

CORPUS = {"CO": {"41", "127"}, "OR": {"41", "127"}, "CC": {"8"}, "ZGB": {"8"}}


def rec(answer, pipeline="rag", retrieved=None, id="a"):
    return {"id": id, "pipeline": pipeline, "language": "fr", "stratum": "private", "split": "dev", "answer": answer,
            "n_new": 10, "hit_limit": False, "retrieved": retrieved}


def test_real_article_cited_without_being_in_the_context_is_not_context_supported():
    gold = [["CO", "41"]]
    r = score_record(rec("Selon l'art. 41 CO et l'art. 127 CO.", retrieved=["CO Art. 41", "CO Art. 1"]), gold, CORPUS)
    assert r["n_real_cited"] == 2 and r["n_in_context"] == 1                  # 127 exists but was not retrieved
    assert r["n_hallucinated"] == 0 and r["precision"] == 0.5 and r["recall"] == 1.0


def test_invented_article_is_a_hallucination_and_unverifiable_law_is_not():
    r = score_record(rec("art. 9999 CO, art. 8 LAMal", pipeline="baseline"), [["CO", "41"]], CORPUS)
    assert r["n_hallucinated"] == 1 and r["any_hall"] and r["n_unverifiable"] == 1
    assert "n_in_context" not in r                                             # no retrieval in this pipeline


def test_german_and_french_forms_of_the_same_law_match_gold():
    r = score_record(rec("gemäss Art. 41 OR", pipeline="baseline"), [["CO", "41"]], CORPUS)
    assert r["f1"] == 1.0


def test_summary_and_paired_comparison():
    rows = [score_record(rec("art. 41 CO", "baseline", id=str(i)), [["CO", "41"]], CORPUS) for i in range(10)]
    rows += [score_record(rec("art. 9999 CO", "rag", retrieved=["CO Art. 41"], id=str(i)), [["CO", "41"]], CORPUS) for i in range(10)]
    df = pd.DataFrame(rows)
    s = summarize(df, ["pipeline"]).set_index("pipeline")
    assert s.loc["baseline", "hall_micro"] == 0 and s.loc["rag", "hall_micro"] == 1
    t = paired_vs(df, "baseline", "f1")
    assert t.iloc[0]["pipeline"] == "rag" and t.iloc[0]["n"] == 10 and t.iloc[0]["difference"].startswith("-1.000")
