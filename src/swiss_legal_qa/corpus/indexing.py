"""Parse the Fedlex XML into article records and build the FAISS indexes.

Outputs (under ``artifacts/retrieval/``)::

    data/swiss_laws_parsed_{fr,de,it}.json       every parsed article (incl. repealed), per language
    data/swiss_laws_articles_{fr,de,it}.json     searchable articles = exactly what the index holds
    data/swiss_laws_articles_all_langs.json      the three merged
    embeddings/swiss_laws_{lang}_bge_m3.npy      normalised bge-m3 embeddings
    indexes/swiss_laws_{lang}_bge_m3.index       per-language FAISS (inner product)
    indexes/swiss_laws_all_langs_bge_m3.index    merged FAISS index

plus ``artifacts/corpus_articles.json`` (valid article numbers per law, used to
detect hallucinated citations).

CLI:  ``python -m swiss_legal_qa.corpus.indexing [--force]``
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from ..config import (
    ARTIFACTS,
    DATA_DIR,
    EMBEDDING_MODEL,
    EMBEDDINGS_DIR,
    FEDLEX_DIR,
    INDEX_DIR,
    LANG_CODES,
)

# XML files live at data/raw/fedlex/RS-<sr>-<ddmmyyyy>-<LANG>.xml and are located by
# SR number via glob, so the consolidation date in the file name is free.
# The laws themselves (SR numbers, names, abbreviations per language) are defined once in
# corpus/laws.py; all files share the Fedlex Akoma Ntoso schema, so one parser handles them all.
from .laws import LAWS  # noqa: E402

ALL_SOURCES = {f"SR{law['sr']}" for law in LAWS}
MERGED_INDEX_PATH = INDEX_DIR / "swiss_laws_all_langs_bge_m3.index"
MERGED_ARTICLES_PATH = DATA_DIR / "swiss_laws_articles_all_langs.json"
CORPUS_ARTICLES_PATH = ARTIFACTS / "corpus_articles.json"

ARTICLE_NUM_RE = re.compile(r"Art\.\s*(\d+[a-z]*)", re.IGNORECASE)
_EID_NUM_RE = re.compile(r"(?:^|/)art_(\d+)(?:_([a-z]+))?$")
_VALID_NUM_RE = re.compile(r"^\d+[a-z]*$")


def articles_path(lang: str) -> Path:
    """Searchable articles (the exact list the FAISS index was built from)."""
    return DATA_DIR / f"swiss_laws_articles_{lang}.json"


def parsed_path(lang: str) -> Path:
    """Every parsed article incl. repealed ones (used for the valid-article-number set)."""
    return DATA_DIR / f"swiss_laws_parsed_{lang}.json"


def index_path(lang: str) -> Path:
    return INDEX_DIR / f"swiss_laws_{lang}_bge_m3.index"


_LATIN_SUFFIX = r"(?:bis|ter|quater|quinquies|sexies|septies|octies|novies|decies)"
_CONNECTIVES = r"(?:et|und|ed|e|a)$"   # FR/DE "et"/"und", IT "e"/"ed" (and) and "a" (to)


def normalize_article_num(raw: str | None) -> str | None:
    """Return plain article number such as '127', '6a' or '79quater' from XML <num> text."""
    if not raw:
        return None
    # the Italian XML sometimes puts whitespace before the Latin suffix: "Art. 79 quater"
    raw = re.sub(rf"(\d[a-z]*)\s+({_LATIN_SUFFIX}\b)", r"\1\2", raw)
    match = ARTICLE_NUM_RE.search(raw)
    if match:
        num = match.group(1)
        # Ranges such as "Art. 355fet 355g" (FR), "Art. 93bise 93ter" or "Art. 111a 114" (IT) have no
        # space before the connective: when a second number follows, a trailing connective
        # belongs to the range, not to the article number.
        if re.match(r"\s+\d", raw[match.end():]):
            num = re.sub(_CONNECTIVES, "", num)
        return num
    fallback = re.search(r"\b(\d+[a-z]*)\b", raw, re.IGNORECASE)
    return fallback.group(1) if fallback else None


def article_number(e_id: str | None, num_text: str | None) -> str | None:
    """Article number such as '40g': the visible <num> ("Art. 40" + "g", footnotes
    already removed) is authoritative; the XML eId (``art_40_g``) is only a fallback,
    because the French SR 220 file reuses ``art_221`` for what is really Art. 220."""
    visible = normalize_article_num(num_text)
    if visible:
        return visible
    m = _EID_NUM_RE.search(e_id or "")
    return m.group(1) + (m.group(2) or "") if m else None


def _article_paragraphs(article) -> list[dict]:
    """Paragraph records of an article, in document order.

    Most articles hold ``<paragraph>`` elements directly. Long articles (SchKG Art. 219, the
    Constitution's transitional articles) group them in ``<subdivision>`` elements, which can
    carry their own heading ("Première classe"). Both are read; headings become unnumbered lines.
    """
    out: list[dict] = []

    def walk(node):
        for child in node.find_all(recursive=False):
            if child.name == "paragraph":
                num_tag = child.find("num", recursive=False)
                para_num = num_tag.get_text(" ", strip=True) if num_tag else None
                text = child.get_text(" ", strip=True)
                if para_num and text.startswith(para_num):
                    text = text[len(para_num):].strip()
                out.append({"paragraph_num": para_num, "text": text})
            elif child.name == "subdivision":
                heading = child.find("heading", recursive=False)
                if heading and heading.get_text(" ", strip=True):
                    out.append({"paragraph_num": None, "text": heading.get_text(" ", strip=True)})
                walk(child)

    walk(article)
    return out


def parse_law_xml(xml_path, lang, law_name, law_abbrev, source) -> list[dict]:
    """Parse one Fedlex Akoma Ntoso law file into a list of article dicts.

    Footnotes (``<authorialNote>``: amendment history such as "Introduit par le ch. I
    de la LF du ...") are removed so they do not pollute the text or its embedding.
    Each record carries two flags: ``transitional`` (amending-act provisions such as
    ``disp_u2/art_1``, not citable as the law's own article) and ``repealed`` (empty body).
    """
    from bs4 import BeautifulSoup

    with open(xml_path, "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f, "xml")
    for note in soup.find_all("authorialNote"):
        note.decompose()

    parsed_articles = []
    for article in soup.find_all("article"):
        article_id = article.get("eId")
        article_num_tag = article.find("num", recursive=False)
        # join inline pieces without a separator ("Art. 6" + "a" -> "Art. 6a") but keep real spaces
        # ("Art. 627 et 628" must not become "627et")
        article_num_raw = re.sub(r"\s+", " ", article_num_tag.get_text("")).strip() if article_num_tag else None
        article_num = article_number(article_id, article_num_raw)
        citation = f"{law_abbrev} Art. {article_num}" if article_num else None

        paragraphs = _article_paragraphs(article)

        full_text = "\n".join(
            f"{p['paragraph_num']} {p['text']}" if p["paragraph_num"] else p["text"]
            for p in paragraphs
        )
        retrieval_text = f"{law_name}. {citation}. {full_text}"

        parsed_articles.append({
            "article_id": article_id,
            "article_num": article_num,
            "citation": citation,
            "law": law_abbrev,
            "language": lang,
            "source": source,
            "text": full_text,
            "retrieval_text": retrieval_text,
            "paragraphs": paragraphs,
            "transitional": "disp_" in (article_id or ""),
            "repealed": not full_text.strip(),
        })
    return parsed_articles


def is_searchable(article: dict) -> bool:
    """Indexed articles: own-body, non-repealed, with a number."""
    return bool(article.get("article_num")) and not article.get("transitional") and not article.get("repealed")


def parse_language(lang: str, fedlex_dir: Path = FEDLEX_DIR, verbose: bool = True) -> list[dict]:
    """Parse every configured law for one language into one article list."""
    articles: list[dict] = []
    for law in LAWS:
        if lang not in law["langs"]:
            continue
        law_name, law_abbrev = law["langs"][lang]
        candidates = sorted(fedlex_dir.glob(f"RS-{law['sr']}-*-{lang.upper()}.xml"))
        if not candidates:
            print(f"[{lang.upper()}] WARNING: no RS-{law['sr']}-*-{lang.upper()}.xml, skipping {law_abbrev}.")
            continue
        xml_path = candidates[-1]  # latest consolidation date if several
        parsed = parse_law_xml(xml_path, lang, law_name, law_abbrev, f"SR{law['sr']}")
        if verbose:
            print(f"[{lang.upper()}] {xml_path.name} ({law_abbrev}): {len(parsed)} articles")
        articles.extend(parsed)
    return articles


def outputs_are_current() -> bool:
    """True if every index/metadata file exists and covers the configured laws."""
    required = [MERGED_INDEX_PATH, MERGED_ARTICLES_PATH]
    for lang in LANG_CODES:
        required.extend([index_path(lang), articles_path(lang), parsed_path(lang)])
    if not all(p.exists() for p in required):
        return False
    try:
        with open(MERGED_ARTICLES_PATH, encoding="utf-8") as f:
            articles = json.load(f)
        sample = next((a for a in articles if a.get("article_num")), None)
        num_ok = bool(sample and not str(sample["article_num"]).startswith("Art."))
        sources_ok = ALL_SOURCES.issubset({a.get("source") for a in articles})
        return num_ok and sources_ok
    except Exception:
        return False


def build_index(
    force: bool = False,
    batch_size: int = 16,
    max_seq_length: int | None = None,
    model_name: str = EMBEDDING_MODEL,
) -> dict:
    """Parse all laws, embed them with bge-m3 and write per-language + merged indexes.

    ``max_seq_length`` caps the embedder's context (default: the model's own, 8192).
    Lower it only if you run out of memory; very long articles are then truncated.
    """
    if not force and outputs_are_current():
        print(f"Index already current ({MERGED_INDEX_PATH}). Use force=True to rebuild.")
        return {"skipped": True}

    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer

    for d in (DATA_DIR, INDEX_DIR, EMBEDDINGS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    print(f"Loading embedding model {model_name}...")
    model = SentenceTransformer(model_name)
    if max_seq_length:
        model.max_seq_length = max_seq_length
    dim = model.get_sentence_embedding_dimension()
    print(f"  device={model.device}  dim={dim}  max_seq_length={model.max_seq_length}")

    merged = faiss.IndexFlatIP(dim)
    all_articles: list[dict] = []
    counts: dict[str, int] = {}

    for lang in LANG_CODES:
        parsed = parse_language(lang)
        if not parsed:
            print(f"[{lang.upper()}] nothing parsed, skipping.")
            continue
        with open(parsed_path(lang), "w", encoding="utf-8") as f:
            json.dump(parsed, f, ensure_ascii=False, indent=2)

        articles = [a for a in parsed if is_searchable(a)]
        print(f"[{lang.upper()}] parsed {len(parsed)} -> {len(articles)} searchable "
              f"(dropped {sum(a['transitional'] for a in parsed)} transitional, "
              f"{sum(a['repealed'] and not a['transitional'] for a in parsed)} repealed)")
        with open(articles_path(lang), "w", encoding="utf-8") as f:
            json.dump(articles, f, ensure_ascii=False, indent=2)

        print(f"[{lang.upper()}] embedding {len(articles)} articles...")
        emb = model.encode(
            [a["retrieval_text"] for a in articles],
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
        ).astype("float32")
        np.save(EMBEDDINGS_DIR / f"swiss_laws_{lang}_bge_m3.npy", emb)

        lang_index = faiss.IndexFlatIP(dim)
        lang_index.add(emb)
        faiss.write_index(lang_index, str(index_path(lang)))
        merged.add(emb)
        all_articles.extend(articles)
        counts[lang] = len(articles)

    faiss.write_index(merged, str(MERGED_INDEX_PATH))
    with open(MERGED_ARTICLES_PATH, "w", encoding="utf-8") as f:
        json.dump(all_articles, f, ensure_ascii=False, indent=2)

    print(f"Merged index: {merged.ntotal} vectors  ({counts})")
    return {"skipped": False, "vectors": merged.ntotal, "per_language": counts}


def build_corpus_articles() -> Path:
    """Write ``artifacts/corpus_articles.json``: valid article numbers per law abbreviation.

    ``evaluation.metrics.citation_metrics`` uses it to flag hallucinated citations
    (article number absent from the law) and to restrict scoring to indexed laws.
    Built from the *parsed* files, so repealed articles count as existing.
    """
    valid: dict[str, set[str]] = defaultdict(set)
    for lang in LANG_CODES:
        with open(parsed_path(lang), encoding="utf-8") as f:
            for a in json.load(f):
                if a.get("transitional"):
                    continue          # amending-act provisions are not articles of the law itself
                law = a.get("law")
                num = (a.get("article_num") or "").strip()
                if law and num and _VALID_NUM_RE.match(num):
                    valid[law].add(num)   # repealed articles still exist (they are not "invented")

    out = {
        law: sorted(nums, key=lambda x: (int(re.sub(r"[a-z]", "", x) or 0), x))
        for law, nums in valid.items()
    }
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with open(CORPUS_ARTICLES_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    from .laws import LAW_SPECS

    for spec in LAW_SPECS:     # one line per law; the JSON holds every language's abbreviation as a key
        others = sorted({a for a in (*spec.abbrevs.values(), spec.code) if a != spec.code})
        print(f"  {spec.code:5} SR {spec.sr:8} {len(out[spec.code]):5} valid article numbers   (also under {', '.join(others)})")
    print(f"  -> {len(out)} keys (every abbreviation of the {len(LAW_SPECS)} laws)")
    return CORPUS_ARTICLES_PATH


def load_corpus_articles() -> dict[str, set[str]]:
    """Load ``corpus_articles.json`` as ``{law_abbrev: {article_num, ...}}``."""
    with open(CORPUS_ARTICLES_PATH, encoding="utf-8") as f:
        return {law: set(nums) for law, nums in json.load(f).items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--force", action="store_true", help="rebuild even if outputs exist")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-seq-length", type=int, default=None,
                    help="cap embedder context (only if you run out of memory)")
    args = ap.parse_args()
    build_index(force=args.force, batch_size=args.batch_size, max_seq_length=args.max_seq_length)
    build_corpus_articles()


if __name__ == "__main__":
    main()
