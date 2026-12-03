"""
index_chromadb.py
Stage 3 — Index cleaned skincare products and knowledge/ pages into ChromaDB
using sentence-transformers/all-MiniLM-L6-v2 (free, local embeddings).

Usage:
    python ML/rag/index_chromadb.py
"""

import os
import sys
import json
import pickle
import pathlib
import re

import torch  # Import torch before numpy/pandas/chromadb on Windows to avoid c10.dll WinError 1114
import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

CHROMA_DIR    = ROOT / "ML" / "chroma_db"
PRODUCTS_PKL  = ROOT / "ML" / "models" / "products_clean.pkl"
KNOWLEDGE_DIR = ROOT / "knowledge"
EMBED_MODEL   = "all-MiniLM-L6-v2"


def build_product_document(row: pd.Series) -> str:
    parts = [
        f"Product: {row.get('product_name', '')}",
        f"Brand: {row.get('brand', '')}",
        f"Category: {row.get('category', '')}",
    ]
    if pd.notna(row.get("price_inr")):
        parts.append(f"Price: INR {float(row['price_inr']):.0f}")
    actives = row.get("active_ingredients")
    if isinstance(actives, list) and actives:
        parts.append(f"Key Actives: {', '.join(actives)}")
    cautions = row.get("ingredient_cautions")
    if isinstance(cautions, list) and cautions:
        parts.append(f"Cautions: {'; '.join(cautions)}")
    ing = str(row.get("ingredients") or "").strip()
    if ing:
        parts.append(f"Ingredients / Description: {ing[:900]}")
    revs = str(row.get("reviews_combined") or "").strip()
    if revs:
        parts.append(f"Customer Reviews (up to 5): {revs[:600]}")
    return "\n".join(parts)


def extract_sources(md_text: str) -> str:
    urls = re.findall(r"https?://[^\s\)]+", md_text)
    return " | ".join(dict.fromkeys(urls))


def index_all():
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[RAG] Loading embedding model: {EMBED_MODEL}...")
    model = SentenceTransformer(EMBED_MODEL)

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # 1. Index Knowledge Pages
    for col_name in ["skincare_knowledge", "skincare_products"]:
        try:
            client.delete_collection(col_name)
        except Exception:
            pass

    kb_col = client.create_collection(
        name="skincare_knowledge",
        metadata={"hnsw:space": "cosine"},
    )

    kb_files = sorted(KNOWLEDGE_DIR.glob("*.md"))
    kb_ids, kb_docs, kb_metas = [], [], []
    for fpath in kb_files:
        text = fpath.read_text(encoding="utf-8").strip()
        first_line = text.splitlines()[0].lstrip("# ").strip() if text else fpath.stem
        kb_ids.append(f"kb_{fpath.stem}")
        kb_docs.append(text)
        kb_metas.append({
            "doc_type": "knowledge",
            "topic": fpath.stem,
            "title": first_line,
            "source_file": f"knowledge/{fpath.name}",
            "sources": extract_sources(text),
        })

    if kb_docs:
        kb_embs = model.encode(kb_docs, show_progress_bar=False, normalize_embeddings=True).tolist()
        kb_col.add(ids=kb_ids, documents=kb_docs, embeddings=kb_embs, metadatas=kb_metas)
    print(f"[RAG] Indexed {len(kb_docs)} knowledge pages into 'skincare_knowledge'.")

    # 2. Index Products
    if not PRODUCTS_PKL.exists():
        raise FileNotFoundError(f"Missing {PRODUCTS_PKL}. Run preprocess_products.py first.")

    with open(PRODUCTS_PKL, "rb") as f:
        df = pickle.load(f)

    prod_col = client.create_collection(
        name="skincare_products",
        metadata={"hnsw:space": "cosine"},
    )

    p_ids, p_docs, p_metas = [], [], []
    seen_ids = set()
    for idx, row in df.iterrows():
        base_pid = str(row.get("product_id") or f"prod_{idx}")
        pid = base_pid if base_pid not in seen_ids else f"{base_pid}_{idx}"
        seen_ids.add(pid)
        has_inr = bool(pd.notna(row.get("price_inr")))
        price_val = float(row["price_inr"]) if has_inr else -1.0
        doc = build_product_document(row)
        p_ids.append(pid)
        p_docs.append(doc)
        p_metas.append({
            "doc_type": "product",
            "product_id": pid,
            "product_name": str(row.get("product_name", "")),
            "brand": str(row.get("brand", "")),
            "category": str(row.get("category", "")),
            "price_inr": price_val,
            "has_inr_price": has_inr,
            "product_url": str(row.get("product_url", "") or ""),
            "amazon_search_url": str(row.get("amazon_search_url", "") or ""),
            "source_dataset": str(row.get("source_dataset", "") or ""),
            "has_fragrance": bool(row.get("has_fragrance", False)),
            "has_eu_allergen": bool(row.get("has_eu_allergen", False)),
            "has_pregnancy_caution": bool(row.get("has_pregnancy_caution", False)),
            "ingredients_lower": f"{row.get('ingredients', '')} {row.get('product_description', '')}".lower()[:1500],
        })

    batch_size = 128
    for start in range(0, len(p_docs), batch_size):
        end = start + batch_size
        embs = model.encode(p_docs[start:end], show_progress_bar=False, normalize_embeddings=True).tolist()
        prod_col.add(
            ids=p_ids[start:end],
            documents=p_docs[start:end],
            embeddings=embs,
            metadatas=p_metas[start:end],
        )

    print(f"[RAG] Indexed {len(p_docs)} products into 'skincare_products'.")
    print(f"[DONE] ChromaDB persisted at {CHROMA_DIR}")


if __name__ == "__main__":
    index_all()
