from typing import Optional

from ..rag.pipeline import LegalRAG


_RAG_INSTANCE: Optional[LegalRAG] = None


def get_rag() -> LegalRAG:
    global _RAG_INSTANCE
    if _RAG_INSTANCE is None:
        _RAG_INSTANCE = LegalRAG()
    return _RAG_INSTANCE


def LegalRAGTool(question: str, k: int = 5) -> dict:
    """
    Retrieve articles of the 20 indexed Swiss federal laws and answer with citations.

    Args:
        question: The user's Swiss legal question.
        k: Number of articles to retrieve.
    """
    result = get_rag().answer(question, k=k)
    result["tool_called"] = "LegalRAGTool"
    return result
