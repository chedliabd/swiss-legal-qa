from bs4 import BeautifulSoup
import json
import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

XML_PATH = "RS-220-01012026-FR.xml"
ARTICLES_PATH = "legal_rag/data/sr220_articles_fr.json"
INDEX_PATH = "legal_rag/indexes/sr220_fr_bge_m3.index"
EMBEDDINGS_PATH = "legal_rag/embeddings/sr220_fr_bge_m3.npy"

os.makedirs("legal_rag/data", exist_ok=True)
os.makedirs("legal_rag/indexes", exist_ok=True)
os.makedirs("legal_rag/embeddings", exist_ok=True)

with open(XML_PATH, "r", encoding="utf-8") as f:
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

        paragraphs.append({
            "paragraph_num": para_num,
            "text": text
        })

    full_text = "\n".join(
        f"{p['paragraph_num']} {p['text']}" if p["paragraph_num"] else p["text"]
        for p in paragraphs
    )

    retrieval_text = f"Code des obligations suisse. {citation}. {full_text}"

    parsed_articles.append({
        "article_id": article_id,
        "article_num": article_num,
        "citation": citation,
        "language": "fr",
        "source": "SR220",
        "text": full_text,
        "retrieval_text": retrieval_text,
        "paragraphs": paragraphs
    })

with open(ARTICLES_PATH, "w", encoding="utf-8") as f:
    json.dump(parsed_articles, f, ensure_ascii=False, indent=2)

print(f"Saved {len(parsed_articles)} articles.")

texts = [
    article.get("retrieval_text", article["text"])
    for article in parsed_articles
]

embedding_model = SentenceTransformer("BAAI/bge-m3")

embeddings = embedding_model.encode(
    texts,
    batch_size=16,
    show_progress_bar=True,
    normalize_embeddings=True
)

embeddings = np.array(embeddings).astype("float32")

dimension = embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(embeddings)

faiss.write_index(index, INDEX_PATH)
np.save(EMBEDDINGS_PATH, embeddings)

print("Indexed articles:", index.ntotal)
print("Saved FAISS index, embeddings, and article metadata.")