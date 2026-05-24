"""RAGAS evaluation wrapper for the Swiss legal QA pipelines."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd


def build_ragas_dataset(records: list[dict]):
    """Convert pipeline records to a RAGAS EvaluationDataset.

    Each record must have: question, answer, retrieved_contexts (list[str]),
    gold_answer (str).
    """
    from ragas import EvaluationDataset
    from ragas.dataset_schema import SingleTurnSample

    samples = [
        SingleTurnSample(
            user_input=r["question"],
            response=r["answer"],
            retrieved_contexts=r.get("retrieved_contexts") or [],
            reference=r.get("gold_answer") or "",
        )
        for r in records
    ]
    return EvaluationDataset(samples=samples)


def run_ragas(
    records: list[dict],
    llm=None,
    embeddings=None,
) -> "pd.DataFrame":
    """Run RAGAS evaluation on pipeline output records.

    Args:
        records:    List of dicts with keys: id, pipeline, language, question,
                    answer, retrieved_contexts (list[str]), gold_answer (str).
                    Records with empty retrieved_contexts are evaluated only on
                    answer_relevancy; retrieval-dependent metrics are set to NaN.
        llm:        Optional LangChain-compatible LLM for RAGAS judge calls.
                    Defaults to RAGAS built-in (requires OPENAI_API_KEY).
                    Pass a HuggingFace ChatModel to run fully offline:
                        from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
                        hf_pipe = HuggingFacePipeline(pipeline=<your_transformers_pipeline>)
                        llm = ChatHuggingFace(llm=hf_pipe)
        embeddings: Optional LangChain-compatible embeddings for answer_relevancy.
                    Defaults to RAGAS built-in (requires OPENAI_API_KEY).

    Returns:
        DataFrame with columns: id, pipeline, language, faithfulness,
        answer_relevancy, context_precision, context_recall.
        NaN for retrieval metrics on non-RAG pipelines.
    """
    import pandas as pd
    from ragas import evaluate
    from ragas.metrics import (
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
    )

    all_metrics     = [Faithfulness(), AnswerRelevancy(), ContextPrecision(), ContextRecall()]
    non_rag_metrics = [AnswerRelevancy()]

    eval_kwargs: dict = {}
    if llm is not None:
        eval_kwargs["llm"] = llm
    if embeddings is not None:
        eval_kwargs["embeddings"] = embeddings

    rag_records     = [r for r in records if r.get("retrieved_contexts")]
    no_rag_records  = [r for r in records if not r.get("retrieved_contexts")]

    result_rows: list[dict] = []

    if rag_records:
        dataset = build_ragas_dataset(rag_records)
        result  = evaluate(dataset=dataset, metrics=all_metrics, **eval_kwargs)
        df      = result.to_pandas()
        for i, r in enumerate(rag_records):
            result_rows.append({
                "id":                r["id"],
                "pipeline":          r["pipeline"],
                "language":          r["language"],
                "faithfulness":      df.at[i, "faithfulness"],
                "answer_relevancy":  df.at[i, "answer_relevancy"],
                "context_precision": df.at[i, "context_precision"],
                "context_recall":    df.at[i, "context_recall"],
            })

    if no_rag_records:
        dataset = build_ragas_dataset(no_rag_records)
        result  = evaluate(dataset=dataset, metrics=non_rag_metrics, **eval_kwargs)
        df      = result.to_pandas()
        for i, r in enumerate(no_rag_records):
            result_rows.append({
                "id":                r["id"],
                "pipeline":          r["pipeline"],
                "language":          r["language"],
                "faithfulness":      float("nan"),
                "answer_relevancy":  df.at[i, "answer_relevancy"],
                "context_precision": float("nan"),
                "context_recall":    float("nan"),
            })

    return pd.DataFrame(result_rows)
