from bs4 import BeautifulSoup
import json
import os
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


def find_project_root() -> Path:
    """Find project root whether run from repo root, src/, or notebooks/."""
    if "__file__" in globals():
        p = Path(__file__).resolve().parent
        if p.name == "src":
            return p.parent

    cwd = Path.cwd().resolve()

    # Run from repo root
    if (cwd / "src").is_dir() and (cwd / "data").is_dir():
        return cwd

    # Run from src/
    if cwd.name == "src" and (cwd.parent / "data").is_dir():
        return cwd.parent

    # Run from notebooks/
    if cwd.name == "notebooks" and (cwd.parent / "src").is_dir() and (cwd.parent / "data").is_dir():
        return cwd.parent

    # Generic fallback: walk upward until we find src/ and data/
    for parent in [cwd, *cwd.parents]:
        if (parent / "src").is_dir() and (parent / "data").is_dir():
            return parent

    return cwd


PROJECT_ROOT = find_project_root()
ARTICLES_DIR = PROJECT_ROOT / "data" / "raw" / "articles"
LEGAL_RAG_DIR = PROJECT_ROOT / "legal_rag"
DATA_DIR = LEGAL_RAG_DIR / "data"
INDEX_DIR = LEGAL_RAG_DIR / "indexes"
EMBEDDINGS_DIR = LEGAL_RAG_DIR / "embeddings"

LANGUAGES = [
    ("fr", ARTICLES_DIR / "RS-220-01012026-FR.xml", "Code des obligations suisse"),
    ("de", ARTICLES_DIR / "RS-220-01012026-DE.xml", "Schweizerisches Obligationenrecht"),
    ("it", ARTICLES_DIR / "RS-220-01012026-IT.xml", "Codice delle obbligazioni svizzero"),
]

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(INDEX_DIR, exist_ok=True)
os.makedirs(EMBEDDINGS_DIR, exist_ok=True)

print(f"Project root:  {PROJECT_ROOT}")
print(f"Articles dir:  {ARTICLES_DIR}")
print(f"Output dir:    {LEGAL_RAG_DIR}")

MERGED_INDEX_PATH = INDEX_DIR / "sr220_all_langs_bge_m3.index"
MERGED_ARTICLES_PATH = DATA_DIR / "sr220_articles_all_langs.json"

# Fast guard: if merged outputs already exist, skip full rebuild.
if MERGED_INDEX_PATH.exists() and MERGED_ARTICLES_PATH.exists():
    print("\nMerged index + metadata already exist. Skipping rebuild.")
    print(f"   Existing merged index : {MERGED_INDEX_PATH}")
    print(f"   Existing metadata     : {MERGED_ARTICLES_PATH}")
    raise SystemExit(0)

print("Loading embedding model...")
embedding_model = SentenceTransformer("BAAI/bge-m3")
dim = embedding_model.get_embedding_dimension()

merged_index = faiss.IndexFlatIP(dim)
all_articles = []

for lang, xml_path, law_name in LANGUAGES:
    if not xml_path.exists():
        print(f"[{lang.upper()}] WARNING: {xml_path} not found - skipping.")
        continue

    print(f"\n[{lang.upper()}] Parsing {xml_path} ...")
    with open(xml_path, "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f, "xml")

    xml_articles = soup.find_all("article")
    parsed_articles = []

    for article in xml_articles:
        article_id = article.get("eId")
        article_num_tag = article.find("num", recursive=False)
        article_num = article_num_tag.get_text(" ", strip=True) if article_num_tag else None
        citation = f"CO {article_num}" if article_num else None

        paragraphs = []
        for para in article.find_all("paragraph", recursive=False):
            para_num_tag = para.find("num", recursive=False)
            para_num = para_num_tag.get_text(" ", strip=True) if para_num_tag else None
            text = para.get_text(" ", strip=True)
            if para_num and text.startswith(para_num):
                text = text[len(para_num):].strip()
            paragraphs.append({"paragraph_num": para_num, "text": text})

        full_text = "\n".join(
            f"{p['paragraph_num']} {p['text']}" if p["paragraph_num"] else p["text"]
            for p in paragraphs
        )
        retrieval_text = f"{law_name}. {citation}. {full_text}"

        parsed_articles.append(
            {
                "article_id": article_id,
                "article_num": article_num,
                "citation": citation,
                "language": lang,
                "source": "SR220",
                "text": full_text,
                "retrieval_text": retrieval_text,
                "paragraphs": paragraphs,
            }
        )

    print(f"[{lang.upper()}] Parsed {len(parsed_articles)} articles.")

    articles_path = DATA_DIR / f"sr220_articles_{lang}.json"
    with open(articles_path, "w", encoding="utf-8") as f:
        json.dump(parsed_articles, f, ensure_ascii=False, indent=2)
    print(f"[{lang.upper()}] Saved -> {articles_path}")

    texts = [a["retrieval_text"] for a in parsed_articles]
    print(f"[{lang.upper()}] Embedding {len(texts)} articles...")
    embeddings = embedding_model.encode(
        texts,
        batch_size=16,
        show_progress_bar=True,
        normalize_embeddings=True,
    ).astype("float32")

    emb_path = EMBEDDINGS_DIR / f"sr220_{lang}_bge_m3.npy"
    np.save(emb_path, embeddings)

    lang_index = faiss.IndexFlatIP(dim)
    lang_index.add(embeddings)
    lang_index_path = INDEX_DIR / f"sr220_{lang}_bge_m3.index"
    faiss.write_index(lang_index, str(lang_index_path))
    print(f"[{lang.upper()}] Per-language index saved -> {lang_index_path}")

    merged_index.add(embeddings)
    all_articles.extend(parsed_articles)

    print(f"[{lang.upper()}] Done. Merged index now has {merged_index.ntotal} vectors.")

faiss.write_index(merged_index, str(MERGED_INDEX_PATH))
with open(MERGED_ARTICLES_PATH, "w", encoding="utf-8") as f:
    json.dump(all_articles, f, ensure_ascii=False, indent=2)

print("\nAll done!")
print(f"   Total vectors in merged index : {merged_index.ntotal}")
print(f"   Total articles in metadata    : {len(all_articles)}")
print(f"   Merged index saved  -> {MERGED_INDEX_PATH}")
print(f"   All articles saved  -> {MERGED_ARTICLES_PATH}")
print("\n   Per-language indexes:")
for lang, _, _ in LANGUAGES:
    print(f"   -> {INDEX_DIR / f'sr220_{lang}_bge_m3.index'}")
