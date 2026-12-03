"""
test_recommender.py
Stage 8 — Unit tests for RecommendationEngine & allergen negation logic.
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ML.training.recommendation_engine import RecommendationEngine


def test_allergen_negation_detection():
    # "Formulated without artificial fragrances" should NOT be flagged as containing fragrance
    text_safe = "formulated without artificial fragrances and colors, parabens, sulfates, alcohol"
    assert RecommendationEngine._contains_active_allergen(text_safe, "fragrance") is False
    assert RecommendationEngine._contains_active_allergen(text_safe, "alcohol") is False

    # Actual presence should be flagged
    text_unsafe = "ingredients: water, glycerin, fragrance, limonene"
    assert RecommendationEngine._contains_active_allergen(text_unsafe, "fragrance") is True


def test_query_text_builder():
    engine = RecommendationEngine()
    profile = {
        "skin_type": "oily",
        "primary_concerns": ["acne", "pigmentation"],
        "sensitivity": "sensitive",
        "acne_severity": "Moderate",
    }
    q = engine._build_query_text(profile)
    assert "salicylic acid" in q
    assert "niacinamide" in q
    assert "centella asiatica" in q


def test_sort_by_price_and_reviews():
    engine = RecommendationEngine()
    engine.load()
    profile = {
        "skin_type": "oily",
        "primary_concerns": ["acne"],
        "sensitivity": "normal",
    }
    asc = engine.recommend(profile, max_results=10, sort_by="price_asc")
    inr_asc = [r["price_inr"] for r in asc if r["price_inr"] is not None]
    assert inr_asc == sorted(inr_asc)

    desc = engine.recommend(profile, max_results=10, sort_by="price_desc")
    inr_desc = [r["price_inr"] for r in desc if r["price_inr"] is not None]
    assert inr_desc == sorted(inr_desc, reverse=True)

    revs = engine.recommend(profile, max_results=10, sort_by="reviews")
    rev_counts = [r["review_count"] for r in revs]
    assert rev_counts == sorted(rev_counts, reverse=True)


def test_inr_budget_filtering_only_where_real_inr_exists():
    engine = RecommendationEngine()
    engine.load()
    profile = {
        "skin_type": "dry",
        "primary_concerns": ["dryness"],
        "sensitivity": "normal",
        "max_budget_inr": 400,
    }
    results = engine.recommend(profile, max_results=20)
    for r in results:
        if r["price_inr"] is not None:
            assert r["price_inr"] <= 400
