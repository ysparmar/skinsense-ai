"""
rag_service.py — ChromaDB retrieval + Python-side allergy & budget filtering.
"""

import pathlib
from typing import Optional

import torch  # Import before chromadb/sentence_transformers on Windows
import chromadb
from sentence_transformers import SentenceTransformer

from ML.training.recommendation_engine import RecommendationEngine

ROOT = pathlib.Path(__file__).resolve().parents[2]
CHROMA_DIR = ROOT / "ML" / "chroma_db"
EMBED_MODEL = "all-MiniLM-L6-v2"


class RAGService:
    _instance = None

    def __init__(self, chroma_dir: pathlib.Path = CHROMA_DIR):
        self.chroma_dir = pathlib.Path(chroma_dir)
        self._client = None
        self._embedder = None
        self._kb_col = None
        self._prod_col = None

    @classmethod
    def get_instance(cls) -> "RAGService":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _ensure_loaded(self):
        if not self.is_ready:
            from ML.rag.index_chromadb import index_all
            index_all()
        if self._client is None:
            if not self.chroma_dir.exists():
                raise FileNotFoundError(
                    f"ChromaDB directory not found at {self.chroma_dir}. "
                    "Run: python ML/rag/index_chromadb.py"
                )
            self._client = chromadb.PersistentClient(path=str(self.chroma_dir))
            self._kb_col = self._client.get_collection("skincare_knowledge")
            self._prod_col = self._client.get_collection("skincare_products")
        if self._embedder is None:
            try:
                self._embedder = SentenceTransformer(EMBED_MODEL, local_files_only=True)
            except Exception:
                self._embedder = SentenceTransformer(EMBED_MODEL)

    @property
    def is_ready(self) -> bool:
        return self.chroma_dir.exists() and (self.chroma_dir / "chroma.sqlite3").exists()

    def _embed(self, text: str) -> list:
        self._ensure_loaded()
        return self._embedder.encode([text], show_progress_bar=False, normalize_embeddings=True)[0].tolist()

    @staticmethod
    def _passes_python_filters(meta: dict, doc: str, skin_profile: Optional[dict]) -> bool:
        if not skin_profile:
            return True

        allergies = [a.lower().strip() for a in skin_profile.get("allergies", []) if a]
        ing_text = (meta.get("ingredients_lower") or doc or "").lower()
        for allergen in allergies:
            if RecommendationEngine._contains_active_allergen(ing_text, allergen):
                return False
        if "fragrance" in allergies and (meta.get("has_fragrance") or meta.get("has_eu_allergen")):
            return False

        max_budget_inr = skin_profile.get("max_budget_inr")
        if max_budget_inr is not None and meta.get("has_inr_price"):
            try:
                price_inr = float(meta.get("price_inr", -1))
                if price_inr >= 0 and price_inr > float(max_budget_inr):
                    return False
            except (TypeError, ValueError):
                pass

        return True

    def retrieve(
        self,
        query: str,
        skin_profile: Optional[dict] = None,
        n_knowledge: int = 3,
        n_products: int = 5,
    ) -> dict:
        self._ensure_loaded()
        q_emb = self._embed(query)

        # 1. Knowledge retrieval
        kb_res = self._kb_col.query(
            query_embeddings=[q_emb],
            n_results=n_knowledge,
            include=["documents", "metadatas", "distances"],
        )
        knowledge_hits = []
        if kb_res and kb_res.get("documents"):
            for doc, meta, dist in zip(
                kb_res["documents"][0],
                kb_res["metadatas"][0],
                kb_res["distances"][0],
            ):
                sim = round(1.0 - float(dist), 4)
                knowledge_hits.append({
                    "source_type": "knowledge",
                    "title": meta.get("title", meta.get("topic", "Knowledge")),
                    "source_file": meta.get("source_file", ""),
                    "sources": meta.get("sources", ""),
                    "similarity": sim,
                    "content": doc,
                })

        # 2. Product retrieval with Python-side allergy & INR budget filtering BEFORE returning
        fetch_k = max(n_products * 5, 25)
        prod_res = self._prod_col.query(
            query_embeddings=[q_emb],
            n_results=fetch_k,
            include=["documents", "metadatas", "distances"],
        )
        product_hits = []
        if prod_res and prod_res.get("documents"):
            for doc, meta, dist in zip(
                prod_res["documents"][0],
                prod_res["metadatas"][0],
                prod_res["distances"][0],
            ):
                if not self._passes_python_filters(meta, doc, skin_profile):
                    continue
                sim = round(1.0 - float(dist), 4)
                has_inr = bool(meta.get("has_inr_price", False))
                price_inr = float(meta["price_inr"]) if has_inr and float(meta.get("price_inr", -1)) >= 0 else None
                product_hits.append({
                    "source_type": "product",
                    "product_id": meta.get("product_id", ""),
                    "product_name": meta.get("product_name", ""),
                    "brand": meta.get("brand", ""),
                    "category": meta.get("category", ""),
                    "price_inr": price_inr,
                    "product_url": meta.get("product_url", ""),
                    "amazon_search_url": meta.get("amazon_search_url", ""),
                    "source_dataset": meta.get("source_dataset", ""),
                    "similarity": sim,
                    "content": doc,
                })
                if len(product_hits) >= n_products:
                    break

        return {
            "knowledge": knowledge_hits,
            "products": product_hits,
        }
