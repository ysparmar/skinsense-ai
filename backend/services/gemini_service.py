"""
gemini_service.py — Free-tier Gemini client wrapper with strict grounding and error handling.
Never sends face photos or raw API keys.
"""

import os
from google import genai
from google.genai import types

DISCLAIMER = (
    "Educational skincare guidance only — not a medical diagnosis. "
    "Consult a licensed dermatologist for clinical evaluation, severe acne, or persistent skin symptoms."
)

SYSTEM_INSTRUCTION = """You are SkinSenseAI Assistant, a cautious skincare information assistant.

STRICT RULES:
1. Answer ONLY using the provided [Knowledge Sources] and [Safe Product Sources] below.
2. If the provided sources do not contain enough information to answer the question, reply clearly with: "I don't know based on the available skincare sources." Do NOT invent facts, ingredients, prices, or URLs.
3. NEVER diagnose any medical condition. Always remind users that this is educational guidance, not a medical diagnosis.
4. If the user has Severe or Very Severe acne, or describes painful cysts, bleeding, oozing, swelling, hives, or eye symptoms, advise them to see a licensed dermatologist promptly.
5. Respect the user's allergies (products containing their allergens have already been filtered out in Python — do not recommend allergens).
6. Cite sources using clear human-readable names (e.g., [Acne Guide] or [Product Name]) rather than raw file paths, and list them cleanly at the end of your answer.
7. Keep responses concise, structured, and easy to read."""


class GeminiConfigError(Exception):
    pass


class GeminiRateLimitError(Exception):
    pass


class GeminiAPIError(Exception):
    pass


def _get_client_and_model():
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise GeminiConfigError(
            "GEMINI_API_KEY is not configured in .env. Add a free-tier Gemini API key to enable chat."
        )
    model = (os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite").strip()
    client = genai.Client(api_key=api_key)
    return client, model


def build_grounded_prompt(question: str, skin_profile: dict, retrieved: dict, history: list = None) -> str:
    # Only include safe text profile fields — never face photos or image data
    profile_lines = []
    if skin_profile:
        if skin_profile.get("skin_type"):
            profile_lines.append(f"- Skin Type: {skin_profile['skin_type']}")
        if skin_profile.get("primary_concerns"):
            profile_lines.append(f"- Concerns: {', '.join(skin_profile['primary_concerns'])}")
        if skin_profile.get("sensitivity"):
            profile_lines.append(f"- Sensitivity: {skin_profile['sensitivity']}")
        if skin_profile.get("acne_severity"):
            profile_lines.append(f"- Acne Severity (local model): {skin_profile['acne_severity']}")
        if skin_profile.get("allergies"):
            profile_lines.append(f"- Allergies (excluded): {', '.join(skin_profile['allergies'])}")
        if skin_profile.get("max_budget_inr"):
            profile_lines.append(f"- Max Budget: INR {skin_profile['max_budget_inr']}")

    kb_blocks = []
    for k in retrieved.get("knowledge", []):
        kb_blocks.append(f"[Guide: {k['title']}]\n{k['content']}")

    prod_blocks = []
    for p in retrieved.get("products", []):
        price_str = f"INR {p['price_inr']:.0f}" if p.get("price_inr") is not None else "Price not available"
        prod_blocks.append(
            f"[Product: {p['product_name']} by {p['brand']} | {price_str}]\n{p['content']}"
        )

    history_lines = []
    if history:
        for msg in history[-4:]:
            role = "User" if msg.get("role") == "user" else "Assistant"
            text = str(msg.get("text") or "").strip()
            if text:
                history_lines.append(f"{role}: {text[:350]}")

    return (
        "USER SKIN PROFILE (no photo sent):\n"
        + ("\n".join(profile_lines) if profile_lines else "- Not provided")
        + ("\n\nRECENT CONVERSATION:\n" + "\n".join(history_lines) if history_lines else "")
        + "\n\n[Knowledge Sources]\n"
        + ("\n\n".join(kb_blocks) if kb_blocks else "None retrieved.")
        + "\n\n[Safe Product Sources (allergy-filtered)]\n"
        + ("\n\n".join(prod_blocks) if prod_blocks else "None retrieved.")
        + f"\n\nUSER QUESTION:\n{question}"
    )


def generate_chat_answer(question: str, skin_profile: dict, retrieved: dict, history: list = None) -> dict:
    client, model = _get_client_and_model()
    prompt = build_grounded_prompt(question, skin_profile, retrieved, history=history)

    try:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.2,
                max_output_tokens=600,
            ),
        )
        answer = (response.text or "").strip()
        if not answer:
            answer = "I don't know based on the available skincare sources."
        return {
            "answer": answer,
            "model": model,
            "disclaimer": DISCLAIMER,
        }
    except Exception as exc:
        msg = str(exc)
        lower = msg.lower()
        if "429" in msg or "resource_exhausted" in lower or "rate limit" in lower or "quota" in lower:
            raise GeminiRateLimitError(
                "Gemini free-tier rate limit reached. Please wait a moment and try again."
            ) from exc
        if "api key" in lower or "permission_denied" in lower or "unauthenticated" in lower:
            raise GeminiConfigError(
                "Invalid or unauthorized GEMINI_API_KEY. Please check your .env file."
            ) from exc
        if "404" in msg or "not_found" in lower:
            raise GeminiAPIError(
                f"Configured GEMINI_MODEL ('{model}') was not found or is unavailable. Try gemini-3.5-flash-lite in .env."
            ) from exc
        raise GeminiAPIError("Unable to reach Gemini API right now. Please try again later.") from exc
