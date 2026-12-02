"""Training set for the second adapter: court facts + retrieved articles -> court considerations (RAFT-style).

Why a second adapter. The first adapter (``data/finetune.py``) never saw articles in its prompt, so at test time it
ignores them (``ft_rag`` equals ``ft``). Here every training prompt contains five articles, as at test time, and the
target is still the real court text. After Zhang et al., *RAFT* (2024), the five articles are a mix of:

* **distractors**: what the dense retriever really returns for these facts (the same retriever and the same K as
  the evaluation, so the model learns from the same kind of mistakes it will meet);
* **oracle articles**: with probability ``ORACLE_PROB``, up to ``MAX_ORACLE`` articles that the court itself cites
  in the target replace the lowest-ranked retrieved ones. Substantive-law articles are preferred over the court-act
  boilerplate (LTF), which the first adapter already recites from memory.

So the model sees both cases: the right article is in the context (learn to use it) and it is not (learn to answer
without it). Nothing here is synthetic: articles are the statute text of the corpus, targets are real court text.
Every choice is seeded per example (``SEED`` + decision id), so the set can be rebuilt identically.
"""
from __future__ import annotations

import random

from ..rag.prompts import raft_messages
from .citations import canon_law, extract_citations

SEED = 42
N_CONTEXT = 5          # articles per prompt = the K of the evaluation
ORACLE_PROB = 0.8      # share of the examples that have a citable article which get oracle articles
MAX_ORACLE = 2
BOILERPLATE_LAW = "LTF"


def article_index(articles: list[dict]) -> dict[tuple[str, str], dict]:
    """``{(canonical law code, article number): article}`` for one language edition of the corpus."""
    return {(canon_law(a["law"]), str(a["article_num"])): a for a in articles}


def cited_corpus_pairs(text: str, index: dict) -> list[tuple[str, str]]:
    """Distinct (law, article) pairs the text cites that exist in the corpus, in order of first appearance."""
    seen: dict[tuple[str, str], None] = {}
    for c in extract_citations(text):
        pair = (canon_law(c["law"]), str(c["num"]))
        if pair in index:
            seen.setdefault(pair)
    return list(seen)


def pick_oracle(cited: list[tuple[str, str]], rng: random.Random, max_oracle: int = MAX_ORACLE) -> list[tuple[str, str]]:
    """Up to ``max_oracle`` of the cited articles, substantive law first, then LTF if nothing else is cited."""
    substantive = [p for p in cited if p[0] != BOILERPLATE_LAW]
    boiler = [p for p in cited if p[0] == BOILERPLATE_LAW]
    rng.shuffle(substantive)
    rng.shuffle(boiler)
    return (substantive + boiler)[:max_oracle]


def _hit(article: dict) -> dict:
    return {"citation": article["citation"], "law": article["law"], "article_num": article["article_num"],
            "text": article["text"], "score": None}


def compose_context(retrieved: list[dict], oracle: list[dict], rng: random.Random, n: int = N_CONTEXT) -> list[dict]:
    """``n`` articles: the oracle articles at random positions among the best-ranked retrieved ones."""
    oracle_ids = {o["citation"] for o in oracle}
    have = {h["citation"] for h in retrieved}
    extra = [o for o in oracle if o["citation"] not in have]      # oracle articles the retriever did not return
    out = list(retrieved[:n])
    room = len(out) + len(extra) - n
    for i in range(len(out) - 1, -1, -1):                         # make room: drop the lowest-ranked non-oracle articles
        if room <= 0:
            break
        if out[i]["citation"] not in oracle_ids:
            del out[i]
            room -= 1
    for o in extra:
        out.insert(rng.randint(0, len(out)), o)
    return out[:n]


def make_raft_example(example: dict, retrieved: list[dict], index: dict, seed: int = SEED,
                      oracle_prob: float = ORACLE_PROB) -> dict:
    """One training example from a fine-tuning example (``messages`` = system, user ``Facts:..``, assistant) and the
    articles the dense retriever returned for its facts."""
    rng = random.Random(f"{seed}-{example['id']}")
    _, user, assistant = example["messages"]
    facts = user["content"].removeprefix("Facts:\n")
    target_pairs = cited_corpus_pairs(assistant["content"], index)
    natural = [h for h in retrieved if (canon_law(h["law"]), str(h["article_num"])) in set(target_pairs)]
    oracle_pairs: list[tuple[str, str]] = []
    if target_pairs and rng.random() < oracle_prob:
        oracle_pairs = pick_oracle(target_pairs, rng)
    oracle = [_hit(index[p]) for p in oracle_pairs]
    context = compose_context(retrieved, oracle, rng)
    prompt = raft_messages(facts, context)            # system + user, exactly what the model gets at test time
    return {
        "id": example["id"], "language": example["language"],
        "messages": prompt + [assistant],
        "n_cited_corpus": len(target_pairs), "n_natural_hits": len(natural),
        "n_oracle": len(oracle_pairs), "context": [h["citation"] for h in context],
    }
