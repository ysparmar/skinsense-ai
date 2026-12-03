"""
chat.py — POST /api/chat route for RAG-grounded skincare Q&A via Gemini free tier.
"""

from flask import Blueprint, request, jsonify
from backend.services.rag_service import RAGService
from backend.services.gemini_service import (
    DISCLAIMER,
    GeminiConfigError,
    GeminiRateLimitError,
    GeminiAPIError,
    generate_chat_answer,
)

chat_bp = Blueprint("chat", __name__)

SEVERE_TERMS = {"bleeding", "oozing", "severe pain", "eye pain", "blurred vision", "hives", "swelling"}


@chat_bp.route("/chat", methods=["POST"])
def chat():
    """
    POST /api/chat
    Body: { "question": str, "skin_profile": dict (optional), "product_name": str (optional) }
    Retrieves relevant knowledge + allergy-filtered products from ChromaDB,
    then generates a grounded response via Gemini free tier.
    """
    data = request.get_json(silent=True)
    if not data:
        return jsonify({
            "success": False,
            "error": "invalid_json",
            "message": "Request body must be valid JSON.",
            "disclaimer": DISCLAIMER,
        }), 400

    question = str(data.get("question") or "").strip()
    if not question:
        return jsonify({
            "success": False,
            "error": "missing_question",
            "message": "question is required.",
            "disclaimer": DISCLAIMER,
        }), 422

    # Strip any accidental image fields — never send face photos to Gemini
    raw_profile = data.get("skin_profile") or {}
    safe_profile = {
        k: raw_profile[k]
        for k in ("skin_type", "primary_concerns", "sensitivity", "acne_severity", "allergies", "max_budget_inr")
        if k in raw_profile
    }

    product_name = str(data.get("product_name") or "").strip()
    raw_history = data.get("history") or []
    history = [
        {"role": str(m.get("role", "user")), "text": str(m.get("text", ""))[:500]}
        for m in raw_history[-4:]
        if isinstance(m, dict) and m.get("role") in {"user", "assistant"} and m.get("text")
    ]
    retrieval_query = f"{question} {product_name}".strip() if product_name else question
    if safe_profile.get("primary_concerns"):
        retrieval_query += " " + " ".join(safe_profile["primary_concerns"])

    rag = RAGService.get_instance()
    if not rag.is_ready:
        return jsonify({
            "success": False,
            "error": "rag_unavailable",
            "message": "Vector index not found. Run: python ML/rag/index_chromadb.py",
            "disclaimer": DISCLAIMER,
        }), 503

    retrieved = rag.retrieve(
        query=retrieval_query,
        skin_profile=safe_profile,
        n_knowledge=3,
        n_products=5,
    )

    # Check if severe case referral should be highlighted
    sev = str(safe_profile.get("acne_severity") or "").lower()
    q_lower = question.lower()
    refer_dermatologist = (sev in {"severe", "very severe"}) or any(t in q_lower for t in SEVERE_TERMS)

    try:
        result = generate_chat_answer(question, safe_profile, retrieved, history=history)
    except GeminiConfigError as e:
        return jsonify({
            "success": False,
            "error": "gemini_not_configured",
            "message": str(e),
            "disclaimer": DISCLAIMER,
        }), 503
    except GeminiRateLimitError as e:
        return jsonify({
            "success": False,
            "error": "rate_limit_exceeded",
            "message": str(e),
            "disclaimer": DISCLAIMER,
        }), 429
    except GeminiAPIError as e:
        return jsonify({
            "success": False,
            "error": "gemini_api_error",
            "message": str(e),
            "disclaimer": DISCLAIMER,
        }), 502

    sources = [
        {
            "type": "knowledge",
            "title": k["title"],
            "source_file": k["source_file"],
            "urls": [u for u in k["sources"].split(" | ") if u],
            "similarity": k["similarity"],
        }
        for k in retrieved["knowledge"]
    ] + [
        {
            "type": "product",
            "title": f"{p['product_name']} ({p['brand']})",
            "price_inr": p["price_inr"],
            "url": p["product_url"] or p["amazon_search_url"],
            "similarity": p["similarity"],
        }
        for p in retrieved["products"]
    ]

    return jsonify({
        "success": True,
        "answer": result["answer"],
        "model": result["model"],
        "refer_dermatologist": refer_dermatologist,
        "disclaimer": result["disclaimer"],
        "sources": sources,
    }), 200
