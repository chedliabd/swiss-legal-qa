"""Project-wide paths and model names.

Layout (repo root = the folder holding ``src/``)::

    data/raw/fedlex/          raw Fedlex Akoma Ntoso XML (committed)
    artifacts/                everything generated: datasets, benchmarks, indexes
    artifacts/retrieval/      FAISS indexes, embeddings and parsed article JSON
"""
from __future__ import annotations

import os
from pathlib import Path

# src/swiss_legal_qa/config.py -> repo root is three levels up.
PROJECT_ROOT = Path(os.environ.get("SWISS_LEGAL_QA_ROOT", Path(__file__).resolve().parents[2]))

# --- inputs -----------------------------------------------------------------
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
FEDLEX_DIR = RAW_DATA_DIR / "fedlex"

# --- generated outputs ------------------------------------------------------
ARTIFACTS = PROJECT_ROOT / "artifacts"
RETRIEVAL_DIR = ARTIFACTS / "retrieval"
DATA_DIR = RETRIEVAL_DIR / "data"          # parsed articles (JSON), one file per language
INDEX_DIR = RETRIEVAL_DIR / "indexes"      # FAISS indexes
EMBEDDINGS_DIR = RETRIEVAL_DIR / "embeddings"

# --- models -----------------------------------------------------------------
EMBEDDING_MODEL = "BAAI/bge-m3"
GENERATION_MODEL = "swiss-ai/Apertus-8B-Instruct-2509"

# --- corpus -----------------------------------------------------------------
LANG_CODES = ("fr", "de", "it")
