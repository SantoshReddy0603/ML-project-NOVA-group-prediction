"""NOVA Group Prediction — Main Predict App.

Run from the repository root:
    PYTHONPATH=src streamlit run app/streamlit_app.py
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import (
    BENCHMARK_MODELS,
    NOVA_COLORS,
    NOVA_DESCRIPTIONS,
    PRESETS,
    fetch_off_product,
    load_builder,
    parse_manual_tags,
    predict_all,
)
from nova.models.zoo import SPECS

st.set_page_config(page_title="NOVA Food Processing Classifier", layout="wide")

st.title("How Processed Is This Food? — NOVA Group Predictor")
st.caption(
    "Predicts NOVA groups 1–4 using the shared FeatureBuilder pipeline, all 9 trained models, "
    "our Open Food Facts rule replica, and TreeSHAP explanations."
)

builder, _, _ = load_builder()

with st.sidebar:
    st.header("Prediction Controls")
    primary_model = st.selectbox(
        "Primary model",
        BENCHMARK_MODELS,
        index=0,
        format_func=lambda m: SPECS[m].label,
    )
    input_mode = st.radio(
        "Input source",
        ["Live OFF Barcode Lookup", "Offline Example Presets", "Manual Product Form"],
    )
    st.markdown("---")
    st.markdown(
        "**Pages**\n"
        "- **Predict** (this page)\n"
        "- **Benchmark**: test metrics, confusion matrices, DT/PCA & Pareto frontier\n"
        "- **Insights**: Task A ablation, Task E error & mislabel browser, Task F SHAP\n"
        "- **What-If**: toggle markers & sliders live\n"
        "- **Batch Predict**: score CSV uploads"
    )

product_dict = None
off_meta = None

if input_mode == "Live OFF Barcode Lookup":
    c1, c2 = st.columns([3, 1])
    with c1:
        barcode_in = st.text_input(
            "Open Food Facts barcode",
            value=st.session_state.get("barcode_val", "3017620422003"),
            help="Examples: 3017620422003 (Nutella, NOVA 4), 3083680085304 (Bonduelle sweetcorn, NOVA 3), 3270190207924 / 737628064502",
        )
    with c2:
        st.write("")
        st.write("")
        fetch_clicked = st.button("Lookup & Predict", type="primary", use_container_width=True)

    if fetch_clicked or "last_barcode_data" not in st.session_state:
        try:
            with st.spinner(f"Fetching barcode {barcode_in} from Open Food Facts..."):
                product_dict, off_meta = fetch_off_product(barcode_in)
            st.session_state["barcode_val"] = barcode_in
            st.session_state["last_barcode_data"] = (product_dict, off_meta)
        except Exception as exc:
            st.error(str(exc))
            if "last_barcode_data" in st.session_state:
                product_dict, off_meta = st.session_state["last_barcode_data"]
    else:
        product_dict, off_meta = st.session_state["last_barcode_data"]

elif input_mode == "Offline Example Presets":
    preset_key = st.selectbox("Choose a curated offline product", list(PRESETS.keys()))
    p = dict(PRESETS[preset_key])
    off_stored = p.pop("off_stored_nova", None)
    product_dict = p
    off_meta = {
        "code": p["code"],
        "product_name": p["product_name"],
        "brands": ", ".join(p.get("brands_tags", [])),
        "stored_nova_group": off_stored,
        "image_url": "",
        "nutriscore_grade": "",
    }

else:
    st.subheader("Manual Product Specification")
    top_cats = list(builder.vocabs["categories_tags"].index.keys())[:150]
    top_adds = list(builder.vocabs["additives_tags"].index.keys())[:150]
    top_ings = list(builder.vocabs["ingredients_tags"].index.keys())[:200]

    with st.form("manual_product_form"):
        col_a, col_b = st.columns(2)
        with col_a:
            pname = st.text_input("Product name", value="Strawberry Yogurt Snack")
            ing_text = st.text_area(
                "Ingredients text",
                value="milk, sugar, strawberries, modified corn starch, natural flavouring, E440",
                height=90,
            )
            sel_cats = st.multiselect("Category tags (OFF taxonomy)", top_cats, default=[c for c in ["en:yogurts"] if c in top_cats])
            sel_adds = st.multiselect("Additive tags", top_adds, default=[a for a in ["en:e440"] if a in top_adds])
            sel_ings = st.multiselect("Additional ingredient tags (auto-extracted from text too)", top_ings)
            country = st.selectbox("Country tag", ["en:france", "en:united-states", "en:united-kingdom", "en:germany", "en:india", "en:spain"])
        with col_b:
            n_col1, n_col2 = st.columns(2)
            with n_col1:
                kcal = st.number_input("Energy (kcal / 100 g)", min_value=0.0, max_value=900.0, value=95.0)
                fat = st.number_input("Fat (g / 100 g)", min_value=0.0, max_value=100.0, value=2.5)
                sat = st.number_input("Saturated fat (g / 100 g)", min_value=0.0, max_value=100.0, value=1.5)
                carbs = st.number_input("Carbohydrates (g / 100 g)", min_value=0.0, max_value=100.0, value=14.0)
            with n_col2:
                sugars = st.number_input("Sugars (g / 100 g)", min_value=0.0, max_value=100.0, value=12.0)
                fiber = st.number_input("Fiber (g / 100 g)", min_value=0.0, max_value=100.0, value=0.2)
                proteins = st.number_input("Proteins (g / 100 g)", min_value=0.0, max_value=100.0, value=3.8)
                salt = st.number_input("Salt (g / 100 g)", min_value=0.0, max_value=100.0, value=0.12)
        submitted = st.form_submit_button("Predict NOVA Group", type="primary")

    auto_ings, auto_adds = parse_manual_tags(ing_text, builder)
    all_ings = list(dict.fromkeys(list(sel_ings) + auto_ings))
    all_adds = list(dict.fromkeys(list(sel_adds) + auto_adds))
    product_dict = {
        "code": "manual",
        "product_name": pname,
        "ingredients_text": ing_text,
        "ingredients_tags": all_ings,
        "ingredients_ordered": all_ings,
        "ingredients_processing": [],
        "additives_tags": all_adds,
        "categories_tags": sel_cats,
        "food_groups_tags": [],
        "countries_tags": [country],
        "labels_tags": [],
        "packaging_tags": [],
        "brands_tags": [],
        "additives_n": len(all_adds),
        "ingredients_n": len(all_ings) if ing_text.strip() else np.nan,
        "ingredients_from_palm_oil_n": int("en:palm-oil" in all_ings),
        "unknown_ingredients_n": 0,
        "known_ingredients_n": len(all_ings),
        "energy_kcal_100g": kcal,
        "fat_100g": fat,
        "saturated_fat_100g": min(sat, fat),
        "carbohydrates_100g": carbs,
        "sugars_100g": min(sugars, carbs),
        "fiber_100g": fiber,
        "proteins_100g": proteins,
        "salt_100g": salt,
    }
    off_meta = {
        "code": "manual",
        "product_name": pname,
        "brands": "",
        "stored_nova_group": None,
        "image_url": "",
        "nutriscore_grade": "",
    }

if product_dict is not None:
    res = predict_all(product_dict, primary_model=primary_model, top_k=12)
    pred_cls = res["primary_pred"]
    proba = res["primary_proba"]
    v_gated = res["verdict_gated"]
    v_ungated = res["verdict_ungated"]

    st.markdown("---")
    hdr_cols = st.columns([3.5, 1.5, 1.5, 1.5])
    with hdr_cols[0]:
        st.subheader(off_meta["product_name"] or "Product")
        st.write(f"**Barcode:** `{off_meta['code']}` | **Brand:** {off_meta['brands'] or '—'}")
        if product_dict.get("ingredients_text"):
            st.caption(f"Ingredients: {product_dict['ingredients_text'][:260]}")
        else:
            st.caption("Ingredients text: *missing / empty*")
    with hdr_cols[1]:
        st.metric(f"{SPECS[primary_model].label} Prediction", f"NOVA {pred_cls}", f"{proba[pred_cls - 1]:.1%} conf.")
    with hdr_cols[2]:
        stored = off_meta.get("stored_nova_group")
        st.metric("OFF Stored Label", f"NOVA {stored}" if stored else "Not available",
                  "Matches model" if stored == pred_cls else ("Differs" if stored else None))
    with hdr_cols[3]:
        rep_txt = f"NOVA {v_ungated.group}"
        if v_gated.group is None:
            rep_sub = f"Gated: abstains ({v_gated.reason})"
        else:
            rep_sub = f"Gated: NOVA {v_gated.group}"
        st.metric("OFF Rule Replica", rep_txt, rep_sub)

    st.info(NOVA_DESCRIPTIONS[pred_cls])

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("#### Class Probability Distribution")
        prob_df = pd.DataFrame({
            "NOVA": [f"NOVA {i}" for i in (1, 2, 3, 4)],
            "Probability": proba,
            "Color": [NOVA_COLORS[i] for i in (1, 2, 3, 4)],
        })
        fig_p = px.bar(
            prob_df, x="NOVA", y="Probability", text_auto=".1%",
            color="NOVA", color_discrete_map={f"NOVA {i}": NOVA_COLORS[i] for i in (1, 2, 3, 4)},
        )
        fig_p.update_layout(showlegend=False, yaxis_range=[0, 1.08], height=330, margin=dict(t=15, b=15))
        st.plotly_chart(fig_p, use_container_width=True)

        st.markdown("#### Rule Replica Markers Found")
        markers_flat = []
        for g, items in sorted(v_ungated.markers.items()):
            for kind, tag in items:
                markers_flat.append({"Marker NOVA": g, "Source": kind, "Tag": tag})
        if markers_flat:
            st.dataframe(pd.DataFrame(markers_flat), use_container_width=True, hide_index=True)
        else:
            st.write("No NOVA 2/3/4 markers found -> defaults to NOVA 1 (unless abstained).")

    with col_right:
        st.markdown(f"#### Top TreeSHAP Drivers ({SPECS[res['explainer_model']].label}, Class NOVA {res['shap']['pred_class']})")
        drv = pd.DataFrame(res["shap"]["top_drivers"])
        drv["label"] = drv.apply(
            lambda r: f"{r['feature']} ({'NaN' if r['value'] is None else f'{r['value']:.2g}'})", axis=1
        )
        drv["direction"] = np.where(drv["shap"] >= 0, "Pushes toward class", "Pushes away")
        fig_s = go.Figure(
            go.Bar(
                y=drv["label"][::-1],
                x=drv["shap"][::-1],
                orientation="h",
                marker_color=[NOVA_COLORS[4] if v >= 0 else "#eb6834" for v in drv["shap"][::-1]],
                text=[f"{v:+.3f}" for v in drv["shap"][::-1]],
                textposition="outside",
            )
        )
        fig_s.update_layout(
            xaxis_title="SHAP contribution (log-odds)",
            height=420,
            margin=dict(t=15, b=20, l=10, r=40),
        )
        st.plotly_chart(fig_s, use_container_width=True)

    st.markdown("#### All 9 Benchmark Models Side-by-Side")
    all_df = res["all_models_df"].copy()
    all_df["Matches OFF"] = all_df["pred_nova"].map(
        lambda p: "—" if off_meta.get("stored_nova_group") is None else ("Yes" if p == off_meta["stored_nova_group"] else "No")
    )
    st.dataframe(
        all_df[["label", "pred_nova", "confidence", "p1", "p2", "p3", "p4", "Matches OFF"]].style.format(
            {"confidence": "{:.2%}", "p1": "{:.3f}", "p2": "{:.3f}", "p3": "{:.3f}", "p4": "{:.3f}"}
        ),
        use_container_width=True,
        hide_index=True,
    )
