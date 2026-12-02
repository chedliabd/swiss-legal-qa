"""The four pipelines' prompts, in one place (used by ``LegalRAG`` and by ``scripts/run_pipelines.py``).

All four pipelines solve the same task: given the facts of a case (the "question"), write an answer that
cites the relevant articles. They differ only in what the model is given:

* ``baseline``  the facts only (zero-shot);
* ``rag``       the facts + the retrieved articles;
* ``ft``        the facts, with the prompt the adapter was trained on (``training.lora`` / notebook 02);
* ``ft_rag``    the fine-tuned model with the retrieved articles added to the user turn. The adapter never saw
                articles in training, so this tests whether the two gains add up, not a trained combination;
* ``raft``      a second adapter trained WITH articles in the prompt (``data/raft.py``), given the retrieved
                articles at test time: the trained combination of fine-tuning and retrieval.
"""
from __future__ import annotations

from ..data.finetune import SYSTEM_PROMPT as FT_SYSTEM_PROMPT   # the exact training prompt

LANGUAGE_NAMES = {"fr": "French", "de": "German", "it": "Italian", "en": "English"}


def language_name(code: str) -> str:
    return LANGUAGE_NAMES.get(code, "French")


ARTICLE_CHARS = 1500      # per-article cap of the second adapter's prompt (the 90th percentile article is 1,055 characters)


def build_context(results: list[dict], max_chars: int | None = None) -> str:
    """Retrieved articles as ``CITATION:\\ntext`` blocks (each article cut at ``max_chars`` characters, if given)."""
    def text(r: dict) -> str:
        t = r["text"]
        return t if max_chars is None or len(t) <= max_chars else t[:max_chars].rstrip() + " [...]"

    return "".join(f"{r['citation']}:\n{text(r)}\n\n" for r in results)


def baseline_messages(question: str, lang: str) -> list[dict]:
    system = (
        "You are a Swiss legal assistant.\n"
        "Cite the Swiss federal law articles you rely on, with the law abbreviation (e.g. CO Art. 127).\n"
        f"Answer in {language_name(lang)}."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": f"Question:\n{question}"}]


def rag_messages(question: str, results: list[dict], lang: str) -> list[dict]:
    system = (
        "You are a Swiss legal assistant.\n"
        "Answer ONLY using the provided articles.\n"
        "Always cite the article numbers you use, with the law abbreviation shown in the context (e.g. CO Art. 127).\n"
        f"Answer in {language_name(lang)}.\n"
        "If the context is insufficient, say so explicitly."
    )
    user = f"Context:\n{build_context(results)}\n\nQuestion:\n{question}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def ft_messages(question: str) -> list[dict]:
    """Exactly the training format of the domain adapter: system prompt + ``Facts:`` + the facts."""
    return [{"role": "system", "content": FT_SYSTEM_PROMPT}, {"role": "user", "content": "Facts:\n" + question}]


def ft_rag_messages(question: str, results: list[dict]) -> list[dict]:
    user = "Articles:\n" + build_context(results) + "\nFacts:\n" + question
    return [{"role": "system", "content": FT_SYSTEM_PROMPT}, {"role": "user", "content": user}]


def raft_messages(question: str, results: list[dict]) -> list[dict]:
    """Prompt of the second adapter (``raft``): the same shape as ``ft_rag``, trained with articles in it.
    Articles are cut at ``ARTICLE_CHARS`` so that training and generation see the same text."""
    user = "Articles:\n" + build_context(results, ARTICLE_CHARS) + "\nFacts:\n" + question
    return [{"role": "system", "content": FT_SYSTEM_PROMPT}, {"role": "user", "content": user}]


PIPELINES = ("baseline", "rag", "ft", "ft_rag")                # the four of the first run
ALL_PIPELINES = PIPELINES + ("raft",)                           # + the second adapter, trained with articles
USES_RETRIEVAL = {"baseline": False, "rag": True, "ft": False, "ft_rag": True, "raft": True}
USES_ADAPTER = {"baseline": False, "rag": False, "ft": True, "ft_rag": True, "raft": True}


def messages_for(pipeline: str, question: str, lang: str, results: list[dict] | None = None) -> list[dict]:
    if pipeline == "baseline":
        return baseline_messages(question, lang)
    if pipeline == "rag":
        return rag_messages(question, results or [], lang)
    if pipeline == "ft":
        return ft_messages(question)
    if pipeline == "ft_rag":
        return ft_rag_messages(question, results or [])
    if pipeline == "raft":
        return raft_messages(question, results or [])
    raise ValueError(f"unknown pipeline {pipeline!r}")
