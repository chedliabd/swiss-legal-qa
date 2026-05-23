import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


class FaissRetriever:
    def __init__(self, index_path: str, articles: list, embedding_model_name: str):
        self.index = faiss.read_index(str(index_path))
        self.articles = articles
        self.embedding_model = SentenceTransformer(embedding_model_name)

    def search(self, query: str, k: int = 5):
        query_embedding = self.embedding_model.encode(
            [query],
            normalize_embeddings=True
        ).astype("float32")

        scores, indices = self.index.search(query_embedding, k)

        results = []

        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.articles):
                continue
            article = self.articles[idx]

            results.append({
                "score": float(score),
                "citation": article.get("citation"),
                "article_num": article.get("article_num"),
                "text": article["text"]
            })

        return results
