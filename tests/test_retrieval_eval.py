import pandas as pd

from swiss_legal_qa.evaluation.retrieval import evaluate_retrieval, score_ranking
from swiss_legal_qa.evaluation.stats import bootstrap_ci


def test_score_ranking_basic():
    gold = {("CO", "41"), ("CO", "127")}
    r = score_ranking([("CO", "9"), ("CO", "41"), ("CO", "127")], gold, ks=(1, 3))
    assert r["hit@1"] == 0.0 and r["hit@3"] == 1.0
    assert r["recall@3"] == 1.0 and r["recall@1"] == 0.0
    assert r["mrr"] == 0.5


def test_matching_is_law_aware():
    bench = [{"id": "a", "language": "de", "question": "q", "gold_citations": [("OR", "41")]}]
    wrong_law = lambda q, lang, k: [{"law": "StGB", "article_num": "41"}]
    right_law = lambda q, lang, k: [{"law": "CO", "article_num": "41"}]  # CO == OR after canonicalisation
    laws = ["CO", "OR", "StGB", "CP"]
    assert evaluate_retrieval(wrong_law, bench, laws)["hit@1"].iloc[0] == 0.0
    assert evaluate_retrieval(right_law, bench, laws)["hit@1"].iloc[0] == 1.0


def test_cases_without_indexed_gold_are_skipped():
    bench = [{"id": "a", "language": "fr", "question": "q", "gold_citations": [("CC", "8")]}]
    df = evaluate_retrieval(lambda q, lang, k: [], bench, ["CO"])
    assert df.empty


def test_bootstrap_ci_contains_mean_and_ignores_nan():
    mean, lo, hi = bootstrap_ci([0, 1, 1, 0, 1, float("nan")], n_boot=500)
    assert lo <= mean <= hi and abs(mean - 0.6) < 1e-9
