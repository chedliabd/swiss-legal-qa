"""Second-adapter training set: oracle choice, context composition, prompt identity with the evaluation prompt."""
import random

from swiss_legal_qa.data import raft
from swiss_legal_qa.rag.prompts import ARTICLE_CHARS, build_context, messages_for, raft_messages


def art(law, num, text="Texte."):
    return {"law": law, "article_num": num, "citation": f"{law} Art. {num}", "text": text}


INDEX = raft.article_index([art("CO", "97"), art("CO", "98"), art("CC", "8"), art("LTF", "95"), art("LTF", "106"), art("CP", "1")])
RETRIEVED = [dict(art("CP", str(n)), score=1 - n / 10) for n in range(2, 7)]      # five wrong articles, rank order


def example(target, id_="d1"):
    return {"id": id_, "language": "fr", "messages": [
        {"role": "system", "content": "S"}, {"role": "user", "content": "Facts:\nFaits du cas."},
        {"role": "assistant", "content": target}]}


def test_cited_pairs_keep_only_corpus_articles_once_and_in_order():
    pairs = raft.cited_corpus_pairs("Selon l'art. 98 CO et l'art. 97 CO, puis l'art. 98 CO, et l'art. 999 CO; art. 95 LTF.", INDEX)
    assert pairs == [("CO", "98"), ("CO", "97"), ("LTF", "95")]


def test_oracle_prefers_substantive_law_over_the_court_act():
    cited = [("LTF", "95"), ("CO", "97"), ("LTF", "106"), ("CO", "98")]
    for seed in range(20):
        assert {p[0] for p in raft.pick_oracle(cited, random.Random(seed))} == {"CO"}
    assert raft.pick_oracle([("LTF", "95"), ("LTF", "106"), ("LTF", "105")], random.Random(1)).__len__() == 2
    assert raft.pick_oracle([], random.Random(1)) == []


def test_context_has_five_articles_oracle_included_and_rank_order_kept():
    ctx = raft.compose_context(RETRIEVED, [art("CO", "97"), art("CO", "98")], random.Random(3))
    assert len(ctx) == 5
    cites = [h["citation"] for h in ctx]
    assert "CO Art. 97" in cites and "CO Art. 98" in cites
    kept = [c for c in cites if c.startswith("CP")]
    assert kept == ["CP Art. 2", "CP Art. 3", "CP Art. 4"]            # the lowest-ranked two were replaced, order unchanged


def test_an_article_the_retriever_already_found_is_kept_once_even_at_the_lowest_rank():
    found_last = RETRIEVED[:4] + [art("CO", "97")]                         # the cited article is the 5th hit
    for seed in range(10):
        ctx = raft.compose_context(found_last, [art("CO", "97"), art("CO", "98")], random.Random(seed))
        cites = [h["citation"] for h in ctx]
        assert cites.count("CO Art. 97") == 1 and cites.count("CO Art. 98") == 1
        assert len(ctx) == 5


def test_example_is_deterministic_and_target_is_untouched():
    ex = example("Le débiteur répond selon l'art. 97 CO.")
    a = raft.make_raft_example(ex, RETRIEVED, INDEX, oracle_prob=1.0)
    b = raft.make_raft_example(ex, RETRIEVED, INDEX, oracle_prob=1.0)
    assert a == b
    assert a["messages"][-1]["content"] == ex["messages"][2]["content"]
    assert a["n_oracle"] == 1 and "CO Art. 97" in a["context"] and len(a["context"]) == 5
    assert a["messages"][1]["content"].endswith("Facts:\nFaits du cas.")


def test_no_oracle_when_the_target_cites_nothing_or_probability_is_zero():
    assert raft.make_raft_example(example("Pas de citation ici."), RETRIEVED, INDEX, oracle_prob=1.0)["n_oracle"] == 0
    assert raft.make_raft_example(example("Art. 97 CO."), RETRIEVED, INDEX, oracle_prob=0.0)["n_oracle"] == 0


def test_training_prompt_is_the_evaluation_prompt():
    ex = example("Art. 97 CO.")
    built = raft.make_raft_example(ex, RETRIEVED, INDEX, oracle_prob=1.0)
    ctx = [{"citation": c, "text": "Texte."} for c in built["context"]]
    assert built["messages"][:2] == messages_for("raft", "Faits du cas.", "fr", ctx)


def test_long_articles_are_cut_in_the_raft_prompt_only():
    long = [{"citation": "CO Art. 1", "text": "x" * (ARTICLE_CHARS + 500)}]
    assert len(build_context(long)) > ARTICLE_CHARS + 500                   # ft_rag / rag prompts are unchanged
    assert "x" * (ARTICLE_CHARS + 1) not in raft_messages("q", long)[1]["content"]
    assert "[...]" in raft_messages("q", long)[1]["content"]
