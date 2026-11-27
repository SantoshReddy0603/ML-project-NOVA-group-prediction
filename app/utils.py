"""Shared loaders, Open Food Facts API client, presets, and prediction helpers for Streamlit."""
from pathlib import Path
import json
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import joblib
import numpy as np
import pandas as pd
import requests
import shap
import streamlit as st

from nova.analysis.explain import explain_one
from nova.config import MODELS, RESULTS, TABLES
from nova.features.build import FeatureBuilder, featurize
from nova.models.zoo import SPECS
from nova.rules.off_nova import OffNova

NOVA_DESCRIPTIONS = {
    1: "NOVA 1 — Unprocessed or minimally processed foods",
    2: "NOVA 2 — Processed culinary ingredients",
    3: "NOVA 3 — Processed foods",
    4: "NOVA 4 — Ultra-processed food and drink products",
}
NOVA_COLORS = {1: "#86b6ef", 2: "#3987e5", 3: "#1c5cab", 4: "#0d366b"}
BENCHMARK_MODELS = [
    "lightgbm",
    "xgboost",
    "catboost",
    "sklearn_gb",
    "random_forest",
    "decision_tree",
    "logreg",
    "pca_logreg",
    "adaboost",
]

PRESETS = {
    "NOVA 1 — Plain Rolled Oats": {
        "code": "preset-nova1",
        "product_name": "Organic Rolled Oats",
        "ingredients_text": "100% whole grain rolled oats",
        "ingredients_tags": ["en:oats", "en:rolled-oats", "en:cereal"],
        "ingredients_ordered": ["en:rolled-oats"],
        "ingredients_processing": [],
        "additives_tags": [],
        "categories_tags": ["en:plant-based-foods-and-beverages", "en:cereals-and-potatoes", "en:oat-flakes"],
        "food_groups_tags": ["en:cereals"],
        "countries_tags": ["en:united-kingdom"],
        "labels_tags": ["en:organic"],
        "packaging_tags": ["en:cardboard-box"],
        "brands_tags": ["quaker"],
        "energy_kcal_100g": 375.0,
        "fat_100g": 7.0,
        "saturated_fat_100g": 1.2,
        "carbohydrates_100g": 62.0,
        "sugars_100g": 1.1,
        "fiber_100g": 10.0,
        "proteins_100g": 13.0,
        "salt_100g": 0.01,
        "additives_n": 0,
        "ingredients_n": 1,
        "ingredients_from_palm_oil_n": 0,
        "unknown_ingredients_n": 0,
        "known_ingredients_n": 1,
        "off_stored_nova": 1,
    },
    "NOVA 2 — Extra Virgin Olive Oil": {
        "code": "preset-nova2",
        "product_name": "Extra Virgin Olive Oil",
        "ingredients_text": "",
        "ingredients_tags": [],
        "ingredients_ordered": [],
        "ingredients_processing": [],
        "additives_tags": [],
        "categories_tags": ["en:fats", "en:vegetable-fats", "en:olive-oils", "en:extra-virgin-olive-oils"],
        "food_groups_tags": ["en:fats-and-sauces", "en:fats"],
        "countries_tags": ["en:spain"],
        "labels_tags": [],
        "packaging_tags": ["en:glass-bottle"],
        "brands_tags": ["borges"],
        "energy_kcal_100g": 884.0,
        "fat_100g": 100.0,
        "saturated_fat_100g": 14.0,
        "carbohydrates_100g": 0.0,
        "sugars_100g": 0.0,
        "fiber_100g": 0.0,
        "proteins_100g": 0.0,
        "salt_100g": 0.0,
        "additives_n": 0,
        "ingredients_n": np.nan,
        "ingredients_from_palm_oil_n": 0,
        "unknown_ingredients_n": np.nan,
        "known_ingredients_n": np.nan,
        "off_stored_nova": 2,
    },
    "NOVA 3 — Canned Sweetcorn in Salted Water": {
        "code": "preset-nova3",
        "product_name": "Sweetcorn in Lightly Salted Water",
        "ingredients_text": "Sweetcorn (83%), water, salt.",
        "ingredients_tags": ["en:sweetcorn", "en:corn", "en:vegetable", "en:water", "en:salt"],
        "ingredients_ordered": ["en:sweetcorn", "en:water", "en:salt"],
        "ingredients_processing": [],
        "additives_tags": [],
        "categories_tags": ["en:plant-based-foods", "en:canned-foods", "en:canned-vegetables", "en:canned-sweetcorn"],
        "food_groups_tags": ["en:fruits-and-vegetables", "en:vegetables"],
        "countries_tags": ["en:france"],
        "labels_tags": [],
        "packaging_tags": ["en:steel-can"],
        "brands_tags": ["bonduelle"],
        "energy_kcal_100g": 80.0,
        "fat_100g": 1.2,
        "saturated_fat_100g": 0.2,
        "carbohydrates_100g": 14.0,
        "sugars_100g": 5.0,
        "fiber_100g": 2.4,
        "proteins_100g": 2.9,
        "salt_100g": 0.45,
        "additives_n": 0,
        "ingredients_n": 3,
        "ingredients_from_palm_oil_n": 0,
        "unknown_ingredients_n": 0,
        "known_ingredients_n": 3,
        "off_stored_nova": 3,
    },
    "NOVA 4 — Chocolate Sandwich Biscuits": {
        "code": "preset-nova4",
        "product_name": "Chocolate Creme Sandwich Cookies",
        "ingredients_text": "Wheat flour, sugar, palm oil, fat-reduced cocoa powder, glucose-fructose syrup, raising agents (E500, E503), salt, emulsifier (soy lecithin E322), flavouring.",
        "ingredients_tags": [
            "en:wheat-flour", "en:sugar", "en:palm-oil", "en:cocoa-powder",
            "en:glucose-fructose-syrup", "en:salt", "en:flavouring", "en:emulsifier",
        ],
        "ingredients_ordered": ["en:wheat-flour", "en:sugar", "en:palm-oil", "en:cocoa-powder", "en:glucose-fructose-syrup"],
        "ingredients_processing": [],
        "additives_tags": ["en:e322", "en:e500", "en:e503"],
        "categories_tags": ["en:snacks", "en:sweet-snacks", "en:biscuits-and-cakes", "en:biscuits", "en:chocolate-biscuits"],
        "food_groups_tags": ["en:sugary-snacks", "en:biscuits-and-cakes"],
        "countries_tags": ["en:france"],
        "labels_tags": [],
        "packaging_tags": ["en:plastic-film"],
        "brands_tags": ["oreo"],
        "energy_kcal_100g": 476.0,
        "fat_100g": 20.0,
        "saturated_fat_100g": 9.8,
        "carbohydrates_100g": 68.0,
        "sugars_100g": 38.0,
        "fiber_100g": 2.7,
        "proteins_100g": 5.0,
        "salt_100g": 0.75,
        "additives_n": 3,
        "ingredients_n": 9,
        "ingredients_from_palm_oil_n": 1,
        "unknown_ingredients_n": 0,
        "known_ingredients_n": 9,
        "off_stored_nova": 4,
    },
}


@st.cache_resource
def load_builder():
    builder = FeatureBuilder.load(MODELS / "feature_builder.joblib")
    _, names, group_of = builder.transform(pd.DataFrame([{}]))
    return builder, names, group_of


@st.cache_resource
def load_models():
    return {name: joblib.load(MODELS / f"{name}.joblib") for name in BENCHMARK_MODELS}


@st.cache_resource
def load_rule_replica():
    return OffNova()


@st.cache_resource
def load_lgbm_explainer():
    models = load_models()
    return shap.TreeExplainer(models["lightgbm"])


@st.cache_data
def load_results_table():
    return pd.read_csv(RESULTS / "results_table.csv")


@st.cache_data
def load_all_metrics():
    out = {}
    for f in sorted((RESULTS / "metrics").glob("*.json")):
        out[f.stem] = json.loads(f.read_text())
    return out


@st.cache_data
def load_table(rel_path):
    p = RESULTS / rel_path
    if not p.exists():
        return None
    if p.suffix == ".json":
        return json.loads(p.read_text())
    if "ablation_" in p.name:
        return pd.read_csv(p, keep_default_na=False)
    return pd.read_csv(p)


def _num_or_nan(v, lo=None, hi=None):
    if v is None or v == "":
        return np.nan
    try:
        val = float(v)
    except (TypeError, ValueError):
        return np.nan
    if lo is not None and val < lo:
        return np.nan
    if hi is not None and val > hi:
        return np.nan
    return val


def fetch_off_product(barcode):
    """Fetch a product from Open Food Facts API v2 and map to FeatureBuilder schema."""
    clean_code = re.sub(r"\D+", "", str(barcode))
    if not clean_code:
        raise ValueError("Please enter a numeric barcode.")
    url = f"https://world.openfoodfacts.org/api/v2/product/{clean_code}.json"
    r = requests.get(url, headers={"User-Agent": "NOVA-ML-Project-UI/1.0"}, timeout=12)
    if r.status_code == 404:
        raise LookupError(f"Barcode {clean_code} was not found on Open Food Facts.")
    r.raise_for_status()
    js = r.json()
    if js.get("status") == 0 or "product" not in js:
        raise LookupError(f"Barcode {clean_code} has no active product record on Open Food Facts.")

    p = js["product"]
    nutr = p.get("nutriments") or {}
    salt = _num_or_nan(nutr.get("salt_100g"), 0, 100)
    if np.isnan(salt):
        sodium = _num_or_nan(nutr.get("sodium_100g"), 0, 40)
        if not np.isnan(sodium):
            salt = sodium * 2.5

    fat = _num_or_nan(nutr.get("fat_100g"), 0, 100)
    sat_fat = _num_or_nan(nutr.get("saturated-fat_100g"), 0, 100)
    if not np.isnan(sat_fat) and not np.isnan(fat) and sat_fat > fat + 0.5:
        sat_fat = np.nan

    carbs = _num_or_nan(nutr.get("carbohydrates_100g"), 0, 100)
    sugars = _num_or_nan(nutr.get("sugars_100g"), 0, 100)
    if not np.isnan(sugars) and not np.isnan(carbs) and sugars > carbs + 0.5:
        sugars = np.nan

    ings = p.get("ingredients") or []
    ordered = [str(item["id"]) for item in ings if isinstance(item, dict) and item.get("id")]
    proc = [str(item["processing"]) for item in ings if isinstance(item, dict) and item.get("processing")]

    ing_text = p.get("ingredients_text") or p.get("ingredients_text_en") or ""
    product_dict = {
        "code": str(p.get("code") or clean_code),
        "product_name": str(p.get("product_name") or p.get("product_name_en") or ""),
        "ingredients_text": str(ing_text),
        "additives_tags": p.get("additives_tags") or [],
        "ingredients_tags": p.get("ingredients_tags") or [],
        "ingredients_ordered": ordered,
        "ingredients_processing": proc,
        "ingredients_analysis_tags": p.get("ingredients_analysis_tags") or [],
        "categories_tags": p.get("categories_tags") or [],
        "food_groups_tags": p.get("food_groups_tags") or [],
        "countries_tags": p.get("countries_tags") or [],
        "labels_tags": p.get("labels_tags") or [],
        "packaging_tags": p.get("packaging_tags") or [],
        "brands_tags": p.get("brands_tags") or [],
        "data_quality_warnings_tags": p.get("data_quality_warnings_tags") or [],
        "data_quality_info_tags": p.get("data_quality_info_tags") or [],
        "additives_n": _num_or_nan(p.get("additives_n")),
        "ingredients_n": _num_or_nan(p.get("ingredients_n")),
        "ingredients_from_palm_oil_n": _num_or_nan(p.get("ingredients_from_palm_oil_n")),
        "unknown_ingredients_n": _num_or_nan(p.get("unknown_ingredients_n")),
        "known_ingredients_n": _num_or_nan(p.get("known_ingredients_n")),
        "energy_kcal_100g": _num_or_nan(nutr.get("energy-kcal_100g"), 0, 900),
        "fat_100g": fat,
        "saturated_fat_100g": sat_fat,
        "carbohydrates_100g": carbs,
        "sugars_100g": sugars,
        "fiber_100g": _num_or_nan(nutr.get("fiber_100g"), 0, 100),
        "proteins_100g": _num_or_nan(nutr.get("proteins_100g"), 0, 100),
        "salt_100g": salt,
    }
    off_meta = {
        "code": product_dict["code"],
        "product_name": product_dict["product_name"] or "(Unnamed product)",
        "brands": str(p.get("brands") or ""),
        "stored_nova_group": int(p["nova_group"]) if str(p.get("nova_group", "")).isdigit() else None,
        "image_url": p.get("image_front_small_url") or "",
        "nutriscore_grade": str(p.get("nutriscore_grade") or "").upper(),
    }
    return product_dict, off_meta


def parse_manual_tags(ingredients_text, builder):
    """Best-effort canonical en: tag extraction from plain manual ingredient text."""
    ing_vocab = builder.vocabs["ingredients_tags"].index
    add_vocab = builder.vocabs["additives_tags"].index
    ing_tags, add_tags = [], []
    tokens = [t.strip().lower() for t in re.split(r"[,;()\n]+", ingredients_text or "") if t.strip()]
    for tok in tokens:
        slug = re.sub(r"[^a-z0-9]+", "-", tok).strip("-")
        if not slug:
            continue
        e_match = re.search(r"\be[- ]?(\d{3,4}[a-z]?)\b", tok)
        if e_match:
            etag = f"en:e{e_match.group(1)}"
            if etag in add_vocab and etag not in add_tags:
                add_tags.append(etag)
        cand = f"en:{slug}"
        if cand in ing_vocab and cand not in ing_tags:
            ing_tags.append(cand)
        if cand in add_vocab and cand not in add_tags:
            add_tags.append(cand)
    return ing_tags, add_tags


def predict_all(product_dict, primary_model="lightgbm", top_k=12):
    """Featurize one product dict and run every model + rule replica + TreeSHAP."""
    builder, names, group_of = load_builder()
    models = load_models()
    rule = load_rule_replica()
    explainer = load_lgbm_explainer()

    X, _ = featurize(product_dict, builder)
    rows = []
    probs_map = {}
    for name in BENCHMARK_MODELS:
        proba = SPECS[name].predict_proba(models[name], X)[0]
        probs_map[name] = proba
        pred = int(np.argmax(proba)) + 1
        rows.append(
            {
                "model": name,
                "label": SPECS[name].label,
                "pred_nova": pred,
                "confidence": float(np.max(proba)),
                "p1": float(proba[0]),
                "p2": float(proba[1]),
                "p3": float(proba[2]),
                "p4": float(proba[3]),
            }
        )

    verdict_gated = rule.assign(product_dict, gate=True)
    verdict_ungated = rule.assign(product_dict, gate=False)

    exp_model = models[primary_model] if primary_model in ("lightgbm", "xgboost", "catboost") else models["lightgbm"]
    exp_arg = explainer if exp_model is models["lightgbm"] else None
    shap_info = explain_one(exp_model, X, names, group_of=group_of, explainer=exp_arg, top_k=top_k)

    return {
        "X": X,
        "all_models_df": pd.DataFrame(rows),
        "primary_proba": probs_map[primary_model],
        "primary_pred": int(np.argmax(probs_map[primary_model])) + 1,
        "verdict_gated": verdict_gated,
        "verdict_ungated": verdict_ungated,
        "shap": shap_info,
        "explainer_model": primary_model if primary_model in ("lightgbm", "xgboost", "catboost") else "lightgbm",
    }
