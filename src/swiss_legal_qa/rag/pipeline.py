from langdetect import detect

from ..config import (
    DATA_DIR,
    EMBEDDING_MODEL,
    GENERATION_MODEL,
    INDEX_DIR,
)
from .articles import load_articles
from .hybrid import RetrieverFactory
from .prompts import build_context, rag_messages
from .generator import ApertusGenerator


# language detection
def detect_lang_code(text):
    """Returns language code: 'fr', 'de', 'it', or 'en'."""
    try:
        lang = detect(text)
        return lang if lang in ("fr", "de", "it", "en") else "fr"
    except Exception:
        return "fr"  # default to french on detection failure


def lang_code_to_name(code):
    return {
        "fr": "French",
        "de": "German",
        "it": "Italian",
        "en": "English"
    }.get(code, "French")


# index paths by language
# english queries fallback to french index (no english law corpus exists)
LANG_INDEX_PATHS = {
    "fr": INDEX_DIR / "swiss_laws_fr_bge_m3.index",
    "de": INDEX_DIR / "swiss_laws_de_bge_m3.index",
    "it": INDEX_DIR / "swiss_laws_it_bge_m3.index",
    "en": INDEX_DIR / "swiss_laws_fr_bge_m3.index",  # fallback to fr
}

LANG_ARTICLES_PATHS = {
    "fr": DATA_DIR / "swiss_laws_articles_fr.json",
    "de": DATA_DIR / "swiss_laws_articles_de.json",
    "it": DATA_DIR / "swiss_laws_articles_it.json",
    "en": DATA_DIR / "swiss_laws_articles_fr.json",  # fallback to fr
}


class LegalRAG:
    def __init__(self, retrieval: str = "dense"):
        """``retrieval``: a configuration name from ``rag.hybrid.RetrieverFactory`` (``"dense"`` is the
        baseline; e.g. ``"hybridp6"`` adds keyword search)."""
        # preload three language retrievers and articles
        self.retrievers = {}
        self.articles   = {}
        self.retrieval  = retrieval

        from sentence_transformers import SentenceTransformer
        embedder = SentenceTransformer(EMBEDDING_MODEL)  # one copy shared by all languages
        factory = RetrieverFactory(embedder=embedder)

        for lang in ("fr", "de", "it"):
            self.articles[lang] = load_articles(LANG_ARTICLES_PATHS[lang])
            self.retrievers[lang] = factory.build(retrieval, lang)

        # english reuses french retriever
        self.retrievers["en"] = self.retrievers["fr"]
        self.articles["en"]   = self.articles["fr"]

        self.generator = ApertusGenerator(model_name=GENERATION_MODEL)

    def build_context(self, results):
        return build_context(results)

    def build_prompt(self, question, context, lang_code):
        # (system, user) for the Apertus chat template; same text as prompts.rag_messages
        msgs = rag_messages(question, [], lang_code)
        user = f"Context:\n{context}\n\nQuestion:\n{question}"
        return msgs[0]["content"], user

    def answer(self, question: str, k: int = 5):
        lang_code = detect_lang_code(question)

        # route to matching language retriever
        retriever = self.retrievers[lang_code]
        results   = retriever.search(question, k=k)

        context = self.build_context(results)
        system, user = self.build_prompt(question, context, lang_code)
        answer = self.generator.chat(user, system=system)

        return {
            "question":           question,
            "detected_language":  lang_code_to_name(lang_code),
            "retrieved_articles": results,
            "prompt":             f"{system}\n\n{user}",
            "answer":             answer
        }
