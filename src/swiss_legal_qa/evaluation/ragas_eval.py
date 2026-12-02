"""RAGAS evaluation wrapper for the Swiss legal QA pipelines."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd


def build_ragas_dataset(records: list[dict]):
    """Convert pipeline records to a RAGAS EvaluationDataset."""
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


def wrap_apertus_for_ragas(model, tokenizer):
    """Wrap the already-loaded Apertus model as a LangChain ChatModel for RAGAS.

    Reuses the model already in GPU memory — no second load needed.
    """
    import transformers
    from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

    pipe = transformers.pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=512,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
    return ChatHuggingFace(llm=HuggingFacePipeline(pipeline=pipe))


def run_ragas(
    records: list[dict],
    model=None,
    tokenizer=None,
) -> "pd.DataFrame":
    """Run RAGAS evaluation using Apertus as the judge (fully offline, no API key).

    Args:
        records:   List of dicts with keys: id, pipeline, language, question,
                   answer, retrieved_contexts (list[str]), gold_answer (str).
                   Records with empty retrieved_contexts are evaluated only on
                   answer_relevancy; retrieval-dependent metrics are set to NaN.
        model:     Already-loaded Apertus model (rag.generator.model).
        tokenizer: Matching tokenizer (rag.generator.tokenizer).

    Returns:
        DataFrame with columns: id, pipeline, language, faithfulness,
        answer_relevancy, context_precision, context_recall.
        NaN for retrieval metrics on non-RAG pipelines.
    """
    import pandas as pd
    from langchain_huggingface import HuggingFaceEmbeddings
    from ragas import evaluate
    from ragas.metrics import (
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
    )

    llm        = wrap_apertus_for_ragas(model, tokenizer)
    # Reuse bge-m3 already downloaded on the cluster for embeddings
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-m3")

    all_metrics     = [Faithfulness(), AnswerRelevancy(), ContextPrecision(), ContextRecall()]
    non_rag_metrics = [AnswerRelevancy()]

    rag_records    = [r for r in records if r.get("retrieved_contexts")]
    no_rag_records = [r for r in records if not r.get("retrieved_contexts")]

    result_rows: list[dict] = []

    if rag_records:
        dataset = build_ragas_dataset(rag_records)
        result  = evaluate(dataset=dataset, metrics=all_metrics, llm=llm, embeddings=embeddings)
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
        result  = evaluate(dataset=dataset, metrics=non_rag_metrics, llm=llm, embeddings=embeddings)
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
