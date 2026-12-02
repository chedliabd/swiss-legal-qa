"""Retrieval beyond a single dense search: keyword search (BM25) and rank fusion (hybrid).

Every retriever here exposes ``search(query, k) -> list[hit]`` with the same hit dictionaries as
``FaissRetriever`` (``score``, ``citation``, ``law``, ``article_num``, ``text``), so they plug into
``evaluation.retrieval.evaluate_retrieval`` and ``rag.pipeline`` unchanged.

* ``Bm25Retriever``       keyword matching: how many query words an article contains, rare words count more.
* ``rrf_fuse``            reciprocal rank fusion: merge several rankings (an article high in both wins).
* ``HybridRetriever``     dense search + BM25, merged with rank fusion.

Articles are identified by their citation (``"CO Art. 41"``): unique within one language.

``RetrieverFactory`` builds any of them from a short configuration name (see its docstring), so the
experiments (``scripts/retrieval_experiments.py``) and ``LegalRAG(retrieval=...)`` use the same code.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Callable

_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)     # letters only: digits (dates, numbers) carry no meaning for BM25


def tokenize(text: str, prefix: int | None = None, min_len: int = 3) -> list[str]:
    """Lower-cased letter tokens, accents removed. ``prefix=6`` keeps the first 6 letters of each token
    (a crude stemmer that merges inflections: condamné / condamnation, Verurteilung / verurteilt)."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    toks = [t for t in _WORD.findall(text) if len(t) >= min_len]
    return [t[:prefix] for t in toks] if prefix else toks


def _hit(article: dict, score: float) -> dict:
    return {"score": float(score), "citation": article.get("citation"), "law": article.get("law"),
            "article_num": article.get("article_num"), "text": article["text"],
            "retrieval_text": article.get("retrieval_text", article["text"])}


class Bm25Retriever:
    """BM25 (Okapi) over the retrieval text of one language's articles."""

    def __init__(self, articles: list[dict], prefix: int | None = None, k1: float = 1.5, b: float = 0.75):
        from rank_bm25 import BM25Okapi

        self.articles = articles
        self.prefix = prefix
        self.bm25 = BM25Okapi([tokenize(a["retrieval_text"], prefix) for a in articles], k1=k1, b=b)

    def search(self, query: str, k: int = 10) -> list[dict]:
        import numpy as np

        scores = self.bm25.get_scores(tokenize(query, self.prefix))
        top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        top = top[np.argsort(-scores[top])]
        return [_hit(self.articles[i], scores[i]) for i in top if scores[i] > 0]   # no shared word = no information


def rrf_fuse(rankings: list[list[dict]], k: int = 60, weights: list[float] | None = None) -> list[dict]:
    """Reciprocal rank fusion: score(article) = sum over rankings of weight / (k + rank).

    Only ranks matter, so scores of different scales (cosine vs BM25) can be merged without calibration."""
    weights = weights or [1.0] * len(rankings)
    fused: dict[str, float] = {}
    by_cit: dict[str, dict] = {}
    for w, hits in zip(weights, rankings):
        for rank, h in enumerate(hits, 1):
            fused[h["citation"]] = fused.get(h["citation"], 0.0) + w / (k + rank)
            by_cit.setdefault(h["citation"], h)
    ordered = sorted(fused, key=fused.get, reverse=True)
    return [{**by_cit[c], "score": fused[c]} for c in ordered]


class HybridRetriever:
    """Dense retriever + BM25, merged with reciprocal rank fusion."""

    def __init__(self, dense, bm25: Bm25Retriever, depth: int = 100, rrf_k: int = 60, weights=(1.0, 1.0)):
        self.dense, self.bm25, self.depth, self.rrf_k, self.weights = dense, bm25, depth, rrf_k, list(weights)

    def search(self, query: str, k: int = 10) -> list[dict]:
        d, s = self.dense.search(query, k=self.depth), self.bm25.search(query, k=self.depth)
        return rrf_fuse([d, s], k=self.rrf_k, weights=self.weights)[:k]


class _FirstChars:
    """Use only the first ``n`` characters of the query (shorter case facts)."""

    def __init__(self, retriever, n: int):
        self.retriever, self.n = retriever, n

    def search(self, query: str, k: int = 10) -> list[dict]:
        return self.retriever.search(query[: self.n], k)


NAME_RE = re.compile(r"(?P<base>dense|bm25|hybrid)(?:p(?P<p>\d+))?(?:@(?P<q>\d+))?")


class RetrieverFactory:
    """Builds retrievers from a configuration name, caching the heavy parts (embedder, indexes).

    Name grammar: ``<base>[p<N>][@<chars>]``

    * base: ``dense`` (bge-m3 + FAISS), ``bm25`` (keywords) or ``hybrid`` (dense + bm25, rank fusion)
    * ``p<N>``: BM25 on the first N letters of each word (crude stemming), e.g. ``bm25p6``, ``hybridp6``
    * ``@<chars>``: only the first <chars> characters of the case facts are used as the query
    """

    def __init__(self, embedder=None):
        self.embedder = embedder
        self._dense: dict = {}
        self._bm25: dict = {}

    def dense(self, lang: str):
        from ..config import EMBEDDING_MODEL
        from ..corpus.indexing import articles_path, index_path
        from .articles import load_articles
        from .retriever import FaissRetriever

        if lang not in self._dense:
            if self.embedder is None:
                from sentence_transformers import SentenceTransformer
                self.embedder = SentenceTransformer(EMBEDDING_MODEL)
            self._dense[lang] = FaissRetriever(str(index_path(lang)), load_articles(articles_path(lang)),
                                               EMBEDDING_MODEL, self.embedder)
        return self._dense[lang]

    def bm25(self, lang: str, prefix: int | None):
        from ..corpus.indexing import articles_path
        from .articles import load_articles

        if (lang, prefix) not in self._bm25:
            self._bm25[(lang, prefix)] = Bm25Retriever(load_articles(articles_path(lang)), prefix=prefix)
        return self._bm25[(lang, prefix)]

    def build(self, name: str, lang: str):
        m = NAME_RE.fullmatch(name)
        if not m:
            raise ValueError(f"bad retrieval configuration name: {name!r}")
        prefix = int(m["p"]) if m["p"] else None
        if m["base"] == "dense":
            retr = self.dense(lang)
        elif m["base"] == "bm25":
            retr = self.bm25(lang, prefix)
        else:
            retr = HybridRetriever(self.dense(lang), self.bm25(lang, prefix))
        return _FirstChars(retr, int(m["q"])) if m["q"] else retr
