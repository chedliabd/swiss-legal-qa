from config import (
    ARTICLES_PATH,
    INDEX_PATH,
    EMBEDDING_MODEL,
    GENERATION_MODEL
)
from data_loader import load_articles
from retriever import FaissRetriever
from generator import ApertusGenerator


class LegalRAG:
    def __init__(self):
        self.articles = load_articles(ARTICLES_PATH)

        self.retriever = FaissRetriever(
            index_path=INDEX_PATH,
            articles=self.articles,
            embedding_model_name=EMBEDDING_MODEL
        )

        self.generator = ApertusGenerator(
            model_name=GENERATION_MODEL
        )

    def build_context(self, results):
        context = ""

        for r in results:
            context += f"{r['citation']}:\n{r['text']}\n\n"

        return context

    def build_prompt(self, question, context):
        return f"""
Tu es un assistant juridique suisse.

Réponds uniquement avec les articles fournis.
Cite les articles utilisés.
Si le contexte est insuffisant, dis-le.

Contexte:
{context}

Question:
{question}

Réponse:
"""

    def answer(self, question: str, k: int = 5):
        results = self.retriever.search(question, k=k)
        context = self.build_context(results)
        prompt = self.build_prompt(question, context)
        answer = self.generator.generate(prompt)

        return {
            "question": question,
            "retrieved_articles": results,
            "prompt": prompt,
            "answer": answer
        }