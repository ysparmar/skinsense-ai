"""
test_rag_and_chat.py — Tests for ChromaDB retrieval, Python-side allergy filtering,
and POST /api/chat (mocking Gemini).
"""

import pathlib
import sys
from unittest.mock import patch

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app import create_app
from backend.services.rag_service import RAGService
from backend.services.gemini_service import (
    GeminiConfigError,
    GeminiRateLimitError,
    GeminiAPIError,
    build_grounded_prompt,
)


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_rag_retrieval_knowledge_and_allergy_filter():
    rag = RAGService.get_instance()
    assert rag.is_ready, "ChromaDB index must exist before running retrieval tests"

    profile = {
        "skin_type": "sensitive",
        "primary_concerns": ["acne", "redness"],
        "allergies": ["fragrance", "salicylic acid"],
        "max_budget_inr": 800,
    }
    res = rag.retrieve("salicylic acid for acne and redness", skin_profile=profile, n_knowledge=3, n_products=5)
    assert len(res["knowledge"]) > 0
    assert any("acne" in k["source_file"] or "redness" in k["source_file"] for k in res["knowledge"])

    for p in res["products"]:
        text_lower = p["content"].lower()
        assert "salicylic acid" not in text_lower or "free of salicylic acid" in text_lower
        if p["price_inr"] is not None:
            assert p["price_inr"] <= 800


def test_chat_missing_question(client):
    res = client.post("/api/chat", json={"skin_profile": {"skin_type": "oily"}})
    assert res.status_code == 422
    assert res.get_json()["error"] == "missing_question"


def test_chat_missing_api_key(client, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    res = client.post("/api/chat", json={"question": "What helps with acne?"})
    assert res.status_code == 503
    data = res.get_json()
    assert data["error"] == "gemini_not_configured"
    assert "disclaimer" in data


def test_chat_rate_limit_429(client):
    with patch("backend.routes.chat.generate_chat_answer", side_effect=GeminiRateLimitError("429 quota exceeded")):
        res = client.post("/api/chat", json={"question": "What helps with dryness?"})
    assert res.status_code == 429
    assert res.get_json()["error"] == "rate_limit_exceeded"


def test_chat_api_error_502(client):
    with patch("backend.routes.chat.generate_chat_answer", side_effect=GeminiAPIError("upstream failure")):
        res = client.post("/api/chat", json={"question": "What helps with dryness?"})
    assert res.status_code == 502
    assert res.get_json()["error"] == "gemini_api_error"


def test_chat_success_grounded_and_no_photo_sent(client):
    captured = {}

    def fake_generate(question, skin_profile, retrieved, history=None):
        captured["question"] = question
        captured["skin_profile"] = skin_profile
        captured["retrieved"] = retrieved
        prompt = build_grounded_prompt(question, skin_profile, retrieved)
        captured["prompt"] = prompt
        return {
            "answer": "Niacinamide and gentle cleansers can help. [knowledge/acne.md]",
            "model": "gemini-2.5-flash",
            "disclaimer": "Educational skincare guidance only — not a medical diagnosis.",
        }

    payload = {
        "question": "Which ingredients help with acne?",
        "skin_profile": {
            "skin_type": "oily",
            "primary_concerns": ["acne"],
            "acne_severity": "Severe",
            "allergies": ["fragrance"],
            "image_base64": "SHOULD_NEVER_BE_SENT",
            "photo_path": "C:/fake/face.jpg",
        },
    }
    with patch("backend.routes.chat.generate_chat_answer", side_effect=fake_generate):
        res = client.post("/api/chat", json=payload)

    assert res.status_code == 200
    data = res.get_json()
    assert data["success"] is True
    assert data["refer_dermatologist"] is True
    assert len(data["sources"]) > 0
    assert "SHOULD_NEVER_BE_SENT" not in captured["prompt"]
    assert "face.jpg" not in captured["prompt"]
    assert "image_base64" not in captured["skin_profile"]
