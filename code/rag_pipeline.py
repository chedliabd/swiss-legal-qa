from langdetect import detect

from .config import (
    DATA_DIR,
    EMBEDDING_MODEL,
    GENERATION_MODEL,
    INDEX_DIR,
)
from .data_loader import load_articles
from .retriever import FaissRetriever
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
    def __init__(self):
        # preload three language retrievers and articles
        self.retrievers = {}
        self.articles   = {}

        for lang in ("fr", "de", "it"):
            arts = load_articles(LANG_ARTICLES_PATHS[lang])
            self.articles[lang] = arts
            self.retrievers[lang] = FaissRetriever(
                index_path=LANG_INDEX_PATHS[lang],
                articles=arts,
                embedding_model_name=EMBEDDING_MODEL
            )

        # english reuses french retriever
        self.retrievers["en"] = self.retrievers["fr"]
        self.articles["en"]   = self.articles["fr"]

        self.generator = ApertusGenerator(model_name=GENERATION_MODEL)

    def build_context(self, results):
        context = ""
        for r in results:
            context += f"{r['citation']}:\n{r['text']}\n\n"
        return context

    def build_prompt(self, question, context, lang_code):
        # return system user for apertus chat template
        language = lang_code_to_name(lang_code)
        system = (
            "You are a Swiss legal assistant.\n"
            "Answer ONLY using the provided articles.\n"
            "Always cite the article numbers you use (e.g. CO Art. 127).\n"
            f"Answer in {language}.\n"
            "If the context is insufficient, say so explicitly."
        )
        user = f"Context:\n{context}\n\nQuestion:\n{question}"
        return system, user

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
