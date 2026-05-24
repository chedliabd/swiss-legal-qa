from bs4 import BeautifulSoup
import json
import os
import re
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


def find_project_root() -> Path:
    """Find project root whether run from repo root, code/, or notebooks/."""
    if "__file__" in globals():
        p = Path(__file__).resolve().parent
        if p.name == "code":
            return p.parent

    cwd = Path.cwd().resolve()

    # run from repo root
    if (cwd / "code").is_dir() and (cwd / "data").is_dir():
        return cwd

    # run from code
    if cwd.name == "code" and (cwd.parent / "data").is_dir():
        return cwd.parent

    # run from notebooks
    if cwd.name == "notebooks" and (cwd.parent / "code").is_dir() and (cwd.parent / "data").is_dir():
        return cwd.parent

    # fallback walk up until code and data found
    for parent in [cwd, *cwd.parents]:
        if (parent / "code").is_dir() and (parent / "data").is_dir():
            return parent

    return cwd


PROJECT_ROOT = find_project_root()
ARTICLES_DIR = PROJECT_ROOT / "data" / "raw" / "articles"
LEGAL_RAG_DIR = PROJECT_ROOT / "legal_rag"
DATA_DIR = LEGAL_RAG_DIR / "data"
INDEX_DIR = LEGAL_RAG_DIR / "indexes"
EMBEDDINGS_DIR = LEGAL_RAG_DIR / "embeddings"

LANG_CODES = ("fr", "de", "it")

# XML files live at data/raw/articles/RS-<sr>-<ddmmyyyy>-<LANG>.xml; they are
# located by SR number via glob, so the consolidation date in the name is free.

# Multi-law corpus. Each law lists its SR (classified compilation) number and,
# per language, the display name + the citation abbreviation used downstream
# (must match what citations.py / metrics.py expect). All files share the same
# Fedlex Akoma Ntoso schema, so one parser handles every law.
LAWS = [
    {"sr": "220", "langs": {
        "fr": ("Code des obligations suisse", "CO"),
        "de": ("Schweizerisches Obligationenrecht", "OR"),
        "it": ("Codice delle obbligazioni svizzero", "CO"),
    }},
    {"sr": "173.110", "langs": {
        "fr": ("Loi sur le Tribunal fédéral", "LTF"),
        "de": ("Bundesgerichtsgesetz", "BGG"),
        "it": ("Legge sul Tribunale federale", "LTF"),
    }},
    {"sr": "311.0", "langs": {
        "fr": ("Code pénal suisse", "CP"),
        "de": ("Schweizerisches Strafgesetzbuch", "StGB"),
        "it": ("Codice penale svizzero", "CP"),
    }},
    {"sr": "312.0", "langs": {
        "fr": ("Code de procédure pénale suisse", "CPP"),
        "de": ("Schweizerische Strafprozessordnung", "StPO"),
        "it": ("Codice di diritto processuale penale svizzero", "CPP"),
    }},
]

# Output filenames keep the legacy sr220_ prefix so existing consumers
# (config.py, rag_pipeline.py, aziz notebook) keep loading them unchanged;
# each per-language file now spans every law in LAWS, disambiguated by the
# per-article "law"/"source" metadata.
ALL_SOURCES = {f"SR{law['sr']}" for law in LAWS}

ARTICLE_NUM_RE = re.compile(r"Art\.\s*(\d+[a-z]?)", re.IGNORECASE)


def normalize_article_num(raw: str | None) -> str | None:
    """Return plain article number such as '127' or '6a' from XML <num> text."""
    if not raw:
        return None
    match = ARTICLE_NUM_RE.search(raw)
    if match:
        return match.group(1)
    fallback = re.search(r"\b(\d+[a-z]?)\b", raw, re.IGNORECASE)
    return fallback.group(1) if fallback else None


def parse_law_xml(xml_path, lang, law_name, law_abbrev, source):
    """Parse one Fedlex Akoma Ntoso law file into a list of article dicts."""
    with open(xml_path, "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f, "xml")

    parsed_articles = []
    for article in soup.find_all("article"):
        article_id = article.get("eId")
        article_num_tag = article.find("num", recursive=False)
        article_num_raw = article_num_tag.get_text(" ", strip=True) if article_num_tag else None
        article_num = normalize_article_num(article_num_raw)
        citation = f"{law_abbrev} Art. {article_num}" if article_num else None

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
                "law": law_abbrev,
                "language": lang,
                "source": source,
                "text": full_text,
                "retrieval_text": retrieval_text,
                "paragraphs": paragraphs,
            }
        )
    return parsed_articles

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(INDEX_DIR, exist_ok=True)
os.makedirs(EMBEDDINGS_DIR, exist_ok=True)

print(f"Project root:  {PROJECT_ROOT}")
print(f"Articles dir:  {ARTICLES_DIR}")
print(f"Output dir:    {LEGAL_RAG_DIR}")

MERGED_INDEX_PATH = INDEX_DIR / "sr220_all_langs_bge_m3.index"
MERGED_ARTICLES_PATH = DATA_DIR / "sr220_articles_all_langs.json"

# fast guard skip rebuild if outputs exist
# file runs via notebook exec
def outputs_are_current() -> bool:
    required = [MERGED_INDEX_PATH, MERGED_ARTICLES_PATH]
    for lang in LANG_CODES:
        required.extend([
            INDEX_DIR / f"sr220_{lang}_bge_m3.index",
            DATA_DIR / f"sr220_articles_{lang}.json",
        ])
    if not all(path.exists() for path in required):
        return False
    try:
        with open(MERGED_ARTICLES_PATH, encoding="utf-8") as f:
            articles = json.load(f)
        sample = next((a for a in articles if a.get("article_num")), None)
        num_ok = bool(sample and not str(sample["article_num"]).startswith("Art."))
        # rebuild if the configured law set changed (e.g. new laws added)
        present_sources = {a.get("source") for a in articles}
        sources_ok = ALL_SOURCES.issubset(present_sources)
        return num_ok and sources_ok
    except Exception:
        return False


SKIP_REBUILD = outputs_are_current()
if SKIP_REBUILD:
    print("\nMerged index + metadata already exist. Skipping rebuild.")
    print(f"   Existing merged index : {MERGED_INDEX_PATH}")
    print(f"   Existing metadata     : {MERGED_ARTICLES_PATH}")

if not SKIP_REBUILD:
    print("Loading embedding model...")
    embedding_model = SentenceTransformer("BAAI/bge-m3")
    dim = embedding_model.get_embedding_dimension()

    merged_index = faiss.IndexFlatIP(dim)
    all_articles = []

    for lang in LANG_CODES:
        # parse every configured law for this language into one corpus
        parsed_articles = []
        for law in LAWS:
            if lang not in law["langs"]:
                continue
            law_name, law_abbrev = law["langs"][lang]
            source = f"SR{law['sr']}"
            # match by SR number regardless of the consolidation date in the filename
            candidates = sorted(ARTICLES_DIR.glob(f"RS-{law['sr']}-*-{lang.upper()}.xml"))
            if not candidates:
                print(f"[{lang.upper()}] WARNING: no RS-{law['sr']}-*-{lang.upper()}.xml - skipping {law_abbrev}.")
                continue
            xml_path = candidates[-1]  # latest date if several

            print(f"[{lang.upper()}] Parsing {xml_path.name} ({law_abbrev}) ...")
            law_articles = parse_law_xml(xml_path, lang, law_name, law_abbrev, source)
            print(f"[{lang.upper()}]   {law_abbrev}: {len(law_articles)} articles.")
            parsed_articles.extend(law_articles)

        if not parsed_articles:
            print(f"[{lang.upper()}] No articles parsed - skipping language.")
            continue

        print(f"[{lang.upper()}] Total parsed: {len(parsed_articles)} articles across {len(LAWS)} laws.")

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
    for lang in LANG_CODES:
        print(f"   -> {INDEX_DIR / f'sr220_{lang}_bge_m3.index'}")
