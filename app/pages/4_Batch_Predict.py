"""Page 4: Batch CSV Scoring with LightGBM & Rule Replica."""
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from nova.models.zoo import SPECS
from utils import NOVA_COLORS, load_builder, load_models, load_rule_replica, parse_manual_tags

st.set_page_config(page_title="Batch Predict — NOVA Classifier", layout="wide")
st.title("Batch CSV Predictor")
st.caption("Upload a product CSV to predict NOVA 1–4, probabilities, and rule-replica verdicts in bulk.")

SAMPLE_CSV = """code,product_name,ingredients_text,additives_tags,ingredients_tags,categories_tags,countries_tags,energy_kcal_100g,fat_100g,saturated_fat_100g,carbohydrates_100g,sugars_100g,fiber_100g,proteins_100g,salt_100g
100001,Organic Rolled Oats,100% rolled oats,,en:oats|en:rolled-oats,en:oat-flakes,en:united-kingdom,375,7,1.2,62,1.1,10,13,0.01
100002,Salted Peanuts,"peanuts, peanut oil, salt",,en:peanut|en:salt,en:salted-peanuts,en:france,590,49,7,16,4,8,25,1.1
100003,Vanilla Ice Cream,"milk, sugar, cream, glucose syrup, E471, E412, flavouring",en:e471|en:e412,en:milk|en:sugar|en:glucose-syrup|en:flavouring,en:ice-creams,en:france,210,11,7,24,22,0,3.5,0.15
"""

st.download_button(
    "Download sample CSV template",
    data=SAMPLE_CSV,
    file_name="nova_batch_template.csv",
    mime="text/csv",
)

uploaded = st.file_uploader("Upload product CSV", type=["csv"])


def _split_tags(val):
    if pd.isna(val) or str(val).strip() == "":
        return []
    return [t.strip() for t in str(val).replace(",", "|").split("|") if t.strip()]


if uploaded is not None:
    raw_df = pd.read_csv(uploaded)
    st.write(f"Loaded **{len(raw_df):,}** rows.")
    builder, _, _ = load_builder()
    models = load_models()
    rule = load_rule_replica()

    model_pick = st.selectbox("Model", list(models.keys()), format_func=lambda m: SPECS[m].label)

    records = []
    for i, r in raw_df.iterrows():
        ing_text = "" if pd.isna(r.get("ingredients_text")) else str(r.get("ingredients_text"))
        adds = _split_tags(r.get("additives_tags"))
        ings = _split_tags(r.get("ingredients_tags"))
        if not ings and ing_text:
            auto_ings, auto_adds = parse_manual_tags(ing_text, builder)
            ings = auto_ings
            if not adds:
                adds = auto_adds
        cats = _split_tags(r.get("categories_tags"))
        ctrys = _split_tags(r.get("countries_tags"))
        rec = {
            "code": str(r.get("code", i)),
            "product_name": "" if pd.isna(r.get("product_name")) else str(r.get("product_name")),
            "ingredients_text": ing_text,
            "additives_tags": adds,
            "ingredients_tags": ings,
            "ingredients_ordered": ings,
            "ingredients_processing": [],
            "categories_tags": cats,
            "countries_tags": ctrys,
            "additives_n": len(adds),
            "ingredients_n": len(ings) if ing_text.strip() else np.nan,
        }
        for col in ("energy_kcal_100g", "fat_100g", "saturated_fat_100g", "carbohydrates_100g",
                    "sugars_100g", "fiber_100g", "proteins_100g", "salt_100g"):
            rec[col] = r.get(col, np.nan)
        records.append(rec)

    feat_df = pd.DataFrame(records)
    X, _, _ = builder.transform(feat_df)
    proba = SPECS[model_pick].predict_proba(models[model_pick], X)
    preds = proba.argmax(1) + 1
    rep_verdicts = [rule.assign(rec, gate=False).group for rec in records]

    out_df = raw_df.copy()
    out_df["predicted_nova"] = preds
    out_df["confidence"] = proba.max(1)
    for k in range(4):
        out_df[f"p_nova{k + 1}"] = np.round(proba[:, k], 4)
    out_df["rule_replica_nova"] = rep_verdicts

    counts = out_df["predicted_nova"].value_counts().reindex([1, 2, 3, 4], fill_value=0).reset_index()
    counts.columns = ["NOVA", "Count"]
    counts["NOVA_lbl"] = counts["NOVA"].map(lambda g: f"NOVA {g}")
    fig = px.bar(
        counts,
        x="NOVA_lbl",
        y="Count",
        color="NOVA_lbl",
        color_discrete_map={f"NOVA {i}": NOVA_COLORS[i] for i in (1, 2, 3, 4)},
        text_auto=True,
    )
    fig.update_layout(showlegend=False, height=280, margin=dict(t=15, b=15))
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(out_df, use_container_width=True, hide_index=True)
    st.download_button(
        "Download Predictions CSV",
        data=out_df.to_csv(index=False),
        file_name="nova_predictions.csv",
        mime="text/csv",
        type="primary",
    )
