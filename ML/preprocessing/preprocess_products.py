"""
preprocess_products.py
Stage 1 (GenAI RAG Upgrade) — Clean and merge skincare product datasets.

Combines:
  1. download/Nykaa_Product_Review.csv (Indian skincare, INR prices, Nykaa URLs, INCI Product Contents)
  2. ML/datasets/skin_care_products/productlist.csv + productReviews.csv (up to 5 reviews each, no INR price, Amazon India search link)
  3. download/marketing_sample_for_amazon_in-ecommerce__20191001_20191031__30k_data.csv (clean topical skincare subset with INR prices & ASIN links)
  4. download/ingredient-flags.csv (ingredient cautions: fragrance, EU allergens, pregnancy caution, actives)

Usage:
    python ML/preprocessing/preprocess_products.py
"""

import sys
import json
import pickle
import pathlib
import re
import urllib.parse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

PRODUCTS_DIR = ROOT / "ML" / "datasets" / "skin_care_products"
DOWNLOAD_DIR = ROOT / "download"
MODELS_DIR   = ROOT / "ML" / "models"
EVAL_DIR     = ROOT / "ML" / "evaluation"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
EVAL_DIR.mkdir(parents=True, exist_ok=True)


def amazon_search_url(brand: str, product_name: str) -> str:
    query = f"{brand or ''} {product_name or ''}".strip()
    return f"https://www.amazon.in/s?k={urllib.parse.quote_plus(query)}"


def _extract_price(val):
    if pd.isna(val):
        return np.nan
    cleaned = str(val).replace(",", "")
    nums = re.findall(r"\d+\.?\d*", cleaned)
    return float(nums[0]) if nums else np.nan


def _normalize_category(raw_cat: str, name: str = "") -> str:
    text = f"{raw_cat or ''} {name or ''}".lower()
    if any(k in text for k in ["sunscreen", "sun protection", "spf", "sunblock"]):
        return "Sun Protection"
    if any(k in text for k in ["cleanser", "face wash", "facewash", "micellar"]):
        return "Cleanser"
    if any(k in text for k in ["toner", "mist"]):
        return "Toner"
    if any(k in text for k in ["serum", "ampoule", "essence"]):
        return "Serum"
    if any(k in text for k in ["exfoliator", "peel", "scrub"]):
        return "Exfoliator"
    if any(k in text for k in ["sheet mask", "mask", "pack"]):
        return "Mask"
    if any(k in text for k in ["eye cream", "eye treatment", "under eye"]):
        return "Eye Treatment"
    if any(k in text for k in ["spot treatment", "acne patch", "pimple"]):
        return "Spot Treatment"
    if any(k in text for k in ["moisturizer", "moisturiser", "cream", "lotion", "gel"]):
        return "Moisturizer"
    return str(raw_cat).split(">")[-1].strip() if raw_cat else "Skincare"


def load_nykaa_skincare() -> pd.DataFrame:
    path = DOWNLOAD_DIR / "Nykaa_Product_Review.csv"
    if not path.exists():
        print(f"[WARN] Nykaa dataset not found at {path}")
        return pd.DataFrame()

    df = pd.read_csv(path, low_memory=False)
    cat_tags = df["Product Category"].fillna("") + " " + df["Product Tags"].fillna("")
    is_skin = cat_tags.str.contains(
        r"Skin|Moisturi|Cleanser|Face Wash|Facewash|Serum|Toner|Sunscreen|Pigmentation|Acne|Pore|Dry Skin|Oily Skin|Combination Skin|Normal Skin|Sensitive",
        case=False, regex=True,
    )
    is_non_skin = cat_tags.str.contains(
        r"Makeup|Lipstick|Foundation|Concealer|Blush|Contour|Highlighter|Mascara|Eyeliner|Nail Polish|Shampoo|Conditioner|Hair|Maternity|Deodorant|Perfume|Fragrance",
        case=False, regex=True,
    )
    df = df[is_skin & ~is_non_skin].copy()

    # Prefer rows with real Product Contents (INCI) or rich description
    df["ingredients_raw"] = df["Product Contents"].fillna("").astype(str).str.strip()
    df["desc_raw"] = df["Product Description"].fillna("").astype(str).str.strip()
    df["ingredients"] = np.where(df["ingredients_raw"].str.len() > 10, df["ingredients_raw"], df["desc_raw"])
    df["has_real_inci"] = df["ingredients_raw"].str.len() > 10

    records = []
    for _, row in df.iterrows():
        brand = str(row.get("Product Brand") or "Unknown").strip()
        name = str(row.get("Product Name") or "").strip()
        if not name or len(str(row["ingredients"])) < 15:
            continue
        price_inr = _extract_price(row.get("Product Price"))
        url = str(row.get("Product Url") or "").strip()
        if not url or url.lower() == "nan":
            url = amazon_search_url(brand, name)
        rating = pd.to_numeric(row.get("Product Rating"), errors="coerce")
        rev_cnt = pd.to_numeric(row.get("Product Reviews Count"), errors="coerce")

        records.append({
            "product_id": f"nykaa_{row.get('Product Id', '')}",
            "product_name": name,
            "brand": brand,
            "category": _normalize_category(str(row.get("Product Category") or ""), name),
            "price_inr": float(price_inr) if pd.notna(price_inr) else np.nan,
            "price_currency": "INR" if pd.notna(price_inr) else None,
            "product_url": url,
            "amazon_search_url": amazon_search_url(brand, name),
            "product_description": str(row["desc_raw"])[:1000],
            "ingredients": str(row["ingredients"]),
            "has_real_inci": bool(row["has_real_inci"]),
            "rating": float(rating) if pd.notna(rating) else np.nan,
            "review_count": int(rev_cnt) if pd.notna(rev_cnt) else 0,
            "reviews_list": [],
            "reviews_combined": "",
            "review_text": "",
            "review_skin_mentions": {},
            "source_dataset": "Nykaa India",
        })

    out = pd.DataFrame(records)
    print(f"[INFO] Nykaa skincare loaded: {len(out)} products ({int(out['has_real_inci'].sum()) if len(out) else 0} with real INCI)")
    return out


def load_korean_skincare() -> pd.DataFrame:
    prod_path = PRODUCTS_DIR / "productlist.csv"
    rev_path = PRODUCTS_DIR / "productReviews.csv"
    if not prod_path.exists():
        print(f"[WARN] Korean productlist.csv not found at {prod_path}")
        return pd.DataFrame()

    products = pd.read_csv(prod_path, low_memory=False)
    products = products.loc[:, ~products.columns.str.startswith("Unnamed:")]
    products["product_id_str"] = products["product_ID"].astype(str).str.strip()

    rev_map = {}
    if rev_path.exists():
        reviews = pd.read_csv(rev_path, low_memory=False)
        reviews = reviews.loc[:, ~reviews.columns.str.startswith("Unnamed:")]
        reviews["product_id_str"] = reviews["product_id"].astype(str).str.strip()
        reviews = reviews.dropna(subset=["review"]).copy()
        for pid, grp in reviews.groupby("product_id_str"):
            rev_texts = [str(r).strip() for r in grp["review"].tolist() if str(r).strip()]
            top5 = rev_texts[:5]
            all_series = pd.Series(rev_texts).str.lower()
            mentions = {
                kw: int(all_series.str.contains(rf"\b{kw}\b", regex=True).sum())
                for kw in ["oily", "dry", "sensitive", "combination", "acne"]
            }
            rev_map[pid] = {
                "review_count": len(rev_texts),
                "reviews_list": top5,
                "reviews_combined": " | ".join(top5),
                "review_text": top5[0] if top5 else "",
                "review_skin_mentions": mentions,
            }

    records = []
    for _, row in products.iterrows():
        pid = row["product_id_str"]
        brand = str(row.get("product_brand") or "Unknown").strip()
        name = str(row.get("product_name") or "").strip()
        desc = str(row.get("product_description") or "").strip()
        if not name or len(desc) < 15:
            continue
        rinfo = rev_map.get(pid, {})
        records.append({
            "product_id": f"kr_{pid}",
            "product_name": name,
            "brand": brand,
            "category": _normalize_category(str(row.get("product_type") or ""), name),
            "price_inr": np.nan,          # No INR price available; leave empty per user rule
            "price_currency": None,
            "product_url": amazon_search_url(brand, name),
            "amazon_search_url": amazon_search_url(brand, name),
            "product_description": desc[:1000],
            "ingredients": desc,
            "has_real_inci": False,
            "rating": np.nan,
            "review_count": int(rinfo.get("review_count", 0)),
            "reviews_list": rinfo.get("reviews_list", []),
            "reviews_combined": rinfo.get("reviews_combined", ""),
            "review_text": rinfo.get("review_text", ""),
            "review_skin_mentions": rinfo.get("review_skin_mentions", {}),
            "source_dataset": "Skincare Catalog",
        })

    out = pd.DataFrame(records)
    print(f"[INFO] Existing skincare catalog loaded: {len(out)} products (up to 5 reviews each, no INR price)")
    return out


def load_amazon_india_skincare(max_items: int = 300) -> pd.DataFrame:
    path = DOWNLOAD_DIR / "marketing_sample_for_amazon_in-ecommerce__20191001_20191031__30k_data.csv"
    if not path.exists():
        print(f"[WARN] Amazon India dataset not found at {path}")
        return pd.DataFrame()

    df = pd.read_csv(path, low_memory=False)
    df = df[df["Category"] == "Skin Care"].copy()
    title_desc = (df["Product Title"].fillna("") + " " + df["Product Description"].fillna("")).str.lower()
    is_tool = title_desc.str.contains(
        r"derma roller|microneedle|needle|massager|brush|sponge|applicator|towel|machine|device|razor|trimmer|wax|pack of \d{2,}",
        regex=True,
    )
    has_active = title_desc.str.contains(
        r"salicylic|niacinamide|hyaluronic|retinol|vitamin c|glycolic|lactic|ceramide|aloe|tea tree|glycerin|kojic|azelaic|zinc|spf",
        regex=True,
    )
    df = df[~is_tool & has_active].copy()
    df["price_inr"] = df["Price"].apply(_extract_price)
    df = df[df["price_inr"].notna() & (df["price_inr"] >= 40) & (df["price_inr"] <= 15000)].copy()
    df = df[df["Product Description"].fillna("").str.len() >= 40].copy()
    df = df.drop_duplicates(subset=["Product Title"]).head(max_items)

    records = []
    for _, row in df.iterrows():
        brand = str(row.get("Brand") or "Unknown").strip()
        name = str(row.get("Product Title") or "").strip()
        desc = str(row.get("Product Description") or "").strip()
        asin = str(row.get("Product Asin") or "").strip()
        url = f"https://www.amazon.in/dp/{asin}" if asin and asin.lower() != "nan" else amazon_search_url(brand, name)
        records.append({
            "product_id": f"amz_{row.get('Uniq Id', asin)}",
            "product_name": name,
            "brand": brand,
            "category": _normalize_category("Skin Care", name),
            "price_inr": float(row["price_inr"]),
            "price_currency": "INR",
            "product_url": url,
            "amazon_search_url": amazon_search_url(brand, name),
            "product_description": desc[:1000],
            "ingredients": desc,
            "has_real_inci": False,
            "rating": np.nan,
            "review_count": 0,
            "reviews_list": [],
            "reviews_combined": "",
            "review_text": "",
            "review_skin_mentions": {},
            "source_dataset": "Amazon India",
        })

    out = pd.DataFrame(records)
    print(f"[INFO] Amazon India clean topical skincare loaded: {len(out)} products")
    return out


def load_ingredient_flags() -> list:
    path = DOWNLOAD_DIR / "ingredient-flags.csv"
    if not path.exists():
        print(f"[WARN] ingredient-flags.csv not found at {path}")
        return []
    df = pd.read_csv(path)
    flags = []
    for _, r in df.iterrows():
        inci = str(r.get("inci_name") or "").strip().lower()
        if not inci or len(inci) < 3:
            continue
        flags.append({
            "inci_name": inci,
            "display_name": str(r.get("display_name") or inci).strip(),
            "function": str(r.get("function") or "").strip() if pd.notna(r.get("function")) else "",
            "is_active": int(r.get("is_active", 0)) == 1,
            "fa_trigger": pd.notna(r.get("fa_trigger")) and float(r.get("fa_trigger")) == 1.0,
            "comedogenic": int(r["comedogenic"]) if pd.notna(r.get("comedogenic")) else 0,
            "fragrance": int(r.get("fragrance", 0)) == 1,
            "eu_allergen": int(r.get("eu_allergen", 0)) == 1,
            "alcohol_type": str(r.get("alcohol_type")).strip() if pd.notna(r.get("alcohol_type")) else "",
            "pregnancy_caution": int(r.get("pregnancy_caution", 0)) == 1,
        })
    print(f"[INFO] Loaded {len(flags)} ingredient flag records.")
    return flags


def annotate_ingredient_flags(df: pd.DataFrame, flags: list) -> pd.DataFrame:
    if not flags or df.empty:
        df["active_ingredients"] = [[] for _ in range(len(df))]
        df["ingredient_cautions"] = [[] for _ in range(len(df))]
        df["has_fragrance"] = False
        df["has_eu_allergen"] = False
        df["has_pregnancy_caution"] = False
        return df

    # Pre-compile quick lookups for common flagged ingredients (avoid 1-2 char false positives)
    active_list = [f for f in flags if f["is_active"] and len(f["inci_name"]) >= 5]
    caution_list = [
        f for f in flags
        if (f["fragrance"] or f["eu_allergen"] or f["pregnancy_caution"] or f["comedogenic"] >= 3)
        and len(f["inci_name"]) >= 4
    ]

    actives_col, cautions_col = [], []
    frag_col, eu_col, preg_col = [], [], []

    for _, row in df.iterrows():
        text = f"{row.get('ingredients', '')} {row.get('product_description', '')}".lower()
        found_actives = []
        for f in active_list:
            if f["inci_name"] in text:
                found_actives.append(f["display_name"])
                if len(found_actives) >= 8:
                    break

        found_cautions = []
        has_frag = False
        has_eu = False
        has_preg = False

        for f in caution_list:
            if f["inci_name"] not in text:
                continue
            # Respect negation context like "fragrance-free" or "without fragrance"
            idx = text.find(f["inci_name"])
            window = text[max(0, idx - 35):idx + len(f["inci_name"]) + 10]
            if any(neg in window for neg in ["free", "without ", "no "]):
                continue
            if f["fragrance"]:
                has_frag = True
                found_cautions.append(f"Fragrance component ({f['display_name']})")
            if f["eu_allergen"]:
                has_eu = True
                found_cautions.append(f"EU allergen ({f['display_name']})")
            if f["pregnancy_caution"]:
                has_preg = True
                found_cautions.append(f"Pregnancy caution ({f['display_name']})")
            if f["comedogenic"] >= 3:
                found_cautions.append(f"Potentially comedogenic ({f['display_name']})")

        actives_col.append(list(dict.fromkeys(found_actives)))
        cautions_col.append(list(dict.fromkeys(found_cautions))[:6])
        frag_col.append(has_frag)
        eu_col.append(has_eu)
        preg_col.append(has_preg)

    df["active_ingredients"] = actives_col
    df["ingredient_cautions"] = cautions_col
    df["has_fragrance"] = frag_col
    df["has_eu_allergen"] = eu_col
    df["has_pregnancy_caution"] = preg_col
    return df


def preprocess_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_tfidf(df: pd.DataFrame):
    combined = (
        df["product_name"].fillna("") + " " +
        df["category"].fillna("") + " " +
        df["ingredients"].fillna("") + " " +
        df["active_ingredients"].apply(lambda x: " ".join(x) if isinstance(x, list) else "")
    )
    df["ingredients_clean"] = combined.apply(preprocess_text)

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.90,
        sublinear_tf=True,
        stop_words="english",
        strip_accents="unicode",
        analyzer="word",
    )
    feature_matrix = vectorizer.fit_transform(df["ingredients_clean"])
    print(f"[INFO] TF-IDF vocabulary: {len(vectorizer.vocabulary_)} | matrix: {feature_matrix.shape}")
    return vectorizer, feature_matrix


def save_artifacts(df: pd.DataFrame, vectorizer, feature_matrix, flags: list):
    with open(MODELS_DIR / "products_clean.pkl", "wb") as f:
        pickle.dump(df, f)
    with open(MODELS_DIR / "tfidf_vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    with open(MODELS_DIR / "product_features.pkl", "wb") as f:
        pickle.dump(feature_matrix, f)
    with open(MODELS_DIR / "ingredient_flags.json", "w", encoding="utf-8") as f:
        json.dump(flags, f, indent=2)

    inr_prices = df["price_inr"].dropna()
    stats = {
        "total_products": int(len(df)),
        "sources": df["source_dataset"].value_counts().to_dict(),
        "products_with_inr_price": int(len(inr_prices)),
        "products_with_real_inci": int(df["has_real_inci"].sum()),
        "total_reviews_linked": int(df["review_count"].sum()),
        "categories": df["category"].value_counts().to_dict(),
        "inr_price_range": {
            "min": float(inr_prices.min()) if len(inr_prices) else None,
            "max": float(inr_prices.max()) if len(inr_prices) else None,
            "mean": round(float(inr_prices.mean()), 2) if len(inr_prices) else None,
        },
    }
    with open(PRODUCTS_DIR / "dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"[SAVED] {len(df)} merged skincare products -> {MODELS_DIR / 'products_clean.pkl'}")
    print(f"[SAVED] Dataset stats -> {PRODUCTS_DIR / 'dataset_stats.json'}")


def main():
    print("=" * 60)
    print(" SkinSenseAI — Skincare Dataset Merge & Preprocessing")
    print("=" * 60)

    nykaa_df = load_nykaa_skincare()
    korean_df = load_korean_skincare()
    amazon_df = load_amazon_india_skincare(max_items=300)

    frames = [d for d in [nykaa_df, korean_df, amazon_df] if not d.empty]
    merged = pd.concat(frames, ignore_index=True)

    # Deduplicate by lowercase (brand, product_name) keeping entries with real INCI / INR price first
    merged["_dedup_key"] = (
        merged["brand"].str.lower().str.strip() + "::" +
        merged["product_name"].str.lower().str.strip()
    )
    merged = merged.sort_values(by=["has_real_inci", "price_inr"], ascending=[False, True], na_position="last")
    before = len(merged)
    merged = merged.drop_duplicates(subset=["_dedup_key"]).drop(columns=["_dedup_key"]).reset_index(drop=True)
    print(f"[INFO] Deduplicated {before} -> {len(merged)} unique skincare products.")

    flags = load_ingredient_flags()
    merged = annotate_ingredient_flags(merged, flags)
    vectorizer, feature_matrix = build_tfidf(merged)
    save_artifacts(merged, vectorizer, feature_matrix, flags)
    print("[DONE] Product preprocessing complete.")


if __name__ == "__main__":
    main()
