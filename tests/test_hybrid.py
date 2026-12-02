import numpy as np

from swiss_legal_qa.evaluation.stats import paired_diff_ci
from swiss_legal_qa.rag.hybrid import (
    Bm25Retriever, HybridRetriever, rrf_fuse, tokenize,
)


def art(cit, text):
    return {"citation": cit, "law": cit.split()[0], "article_num": cit.split()[-1], "text": text, "retrieval_text": text}


ARTICLES = [
    art("CP Art. 146", "Escroquerie: celui qui, dans le dessein de se procurer un enrichissement illégitime, aura astucieusement induit en erreur"),
    art("CP Art. 111", "Meurtre: celui qui aura intentionnellement tué une personne sera puni"),
    art("CO Art. 41", "Responsabilité: celui qui cause un dommage à autrui est tenu de le réparer"),
    art("CO Art. 336c", "Résiliation en temps inopportun: après le temps d'essai, l'employeur ne peut pas résilier pendant une incapacité de travail"),
]


def test_tokenize_lowercases_removes_accents_digits_and_short_words():
    assert tokenize("Le Prévenu a été condamné en 2017 à 12 mois") == ["prevenu", "ete", "condamne", "mois"]


def test_prefix_stemming_merges_inflections():
    a, b = tokenize("condamné condamnation condamner", prefix=6), None
    assert a == ["condam", "condam", "condam"]


def test_bm25_finds_the_article_with_the_query_words():
    bm25 = Bm25Retriever(ARTICLES)
    assert bm25.search("escroquerie astucieusement enrichissement", k=2)[0]["citation"] == "CP Art. 146"
    assert bm25.search("résiliation pendant une incapacité de travail", k=1)[0]["citation"] == "CO Art. 336c"


def test_rrf_puts_an_article_found_by_both_rankings_first():
    a = [art("X 1", "a"), art("X 2", "b"), art("X 3", "c")]
    b = [art("X 3", "c"), art("X 9", "z"), art("X 1", "a")]
    fused = rrf_fuse([a, b])
    assert fused[0]["citation"] in {"X 1", "X 3"}                     # present in both lists
    assert {h["citation"] for h in fused[:2]} == {"X 1", "X 3"}
    assert {h["citation"] for h in fused} == {"X 1", "X 2", "X 3", "X 9"}


def test_rrf_weights_favour_one_ranking():
    a, b = [art("A 1", "a")], [art("B 1", "b")]
    assert rrf_fuse([a, b], weights=[1.0, 3.0])[0]["citation"] == "B 1"


class FakeDense:
    def __init__(self, order): self.order = order
    def search(self, query, k=10): return [ARTICLES[i] for i in self.order][:k]


def test_hybrid_combines_dense_and_keyword_rankings():
    dense = FakeDense([2, 1, 0, 3])                                   # dense ranks the fraud article third
    hyb = HybridRetriever(dense, Bm25Retriever(ARTICLES), depth=4)
    top = [h["citation"] for h in hyb.search("escroquerie astucieusement enrichissement", k=4)]
    assert top[0] == "CP Art. 146" and len(top) == 4


def test_paired_difference_interval():
    a = np.zeros(100); b = np.zeros(100); b[:30] = 1
    d, lo, hi, p = paired_diff_ci(a, b)
    assert abs(d - 0.30) < 1e-9 and lo > 0 and p == 0.0
    d, lo, hi, p = paired_diff_ci(a, a)
    assert d == 0 and lo == hi == 0 and p == 1.0


def test_retrieval_names_follow_the_grammar():
    from swiss_legal_qa.rag.hybrid import NAME_RE
    assert NAME_RE.fullmatch("hybridp6") and NAME_RE.fullmatch("dense@1200") and NAME_RE.fullmatch("bm25p5")
    assert not NAME_RE.fullmatch("hybridp6+foo") and not NAME_RE.fullmatch("unknown")
