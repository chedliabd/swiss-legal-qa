from pathlib import Path


CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent if CODE_DIR.name == "code" else CODE_DIR

LEGAL_RAG_DIR = PROJECT_ROOT / "legal_rag"
DATA_DIR = LEGAL_RAG_DIR / "data"
INDEX_DIR = LEGAL_RAG_DIR / "indexes"

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
ARTICLES_DIR = RAW_DATA_DIR / "articles"

ARTIFACTS = PROJECT_ROOT / "artifacts"

EMBEDDING_MODEL = "BAAI/bge-m3"
GENERATION_MODEL = "swiss-ai/Apertus-8B-Instruct-2509"

ARTICLES_PATH = DATA_DIR / "swiss_laws_articles_fr.json"
INDEX_PATH = INDEX_DIR / "swiss_laws_fr_bge_m3.index"
