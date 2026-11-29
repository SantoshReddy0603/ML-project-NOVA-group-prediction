"""Page 3: Interactive What-If Counterfactual Lab."""
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import copy
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils import NOVA_COLORS, PRESETS, fetch_off_product, predict_all

st.set_page_config(page_title="What-If Lab — NOVA Classifier", layout="wide")
st.title("What-If Counterfactual Lab")
st.caption(
    "Start from a real barcode or preset, flip additives/ingredient markers, drop ingredient text, "
    "or adjust nutrition values to see how LightGBM, Decision Tree, LogReg, and the OFF Rule Replica react."
)

TOGGLE_ADDITIVES = [
    ("en:e322", "E322 Lecithins (emulsifier)"),
    ("en:e415", "E415 Xanthan gum (thickener)"),
    ("en:e471", "E471 Mono- and diglycerides"),
    ("en:e950", "E950 Acesulfame K (sweetener)"),
    ("en:e330", "E330 Citric acid (NOVA 1/3 benign check)"),
]
TOGGLE_INGREDIENTS = [
    ("en:flavouring", "Flavouring"),
    ("en:maltodextrin", "Maltodextrin"),
    ("en:modified-starch", "Modified starch"),
    ("en:glucose-fructose-syrup", "Glucose-fructose syrup"),
    ("en:palm-oil", "Palm oil"),
]

src_col1, src_col2 = st.columns([2, 2])
with src_col1:
    source_kind = st.radio("Base product source", ["Offline Preset", "Live OFF Barcode"], horizontal=True)
with src_col2:
    if source_kind == "Offline Preset":
        p_key = st.selectbox("Preset", list(PRESETS.keys()), index=2)
        base_product = copy.deepcopy(PRESETS[p_key])
        base_product.pop("off_stored_nova", None)
    else:
        bc = st.text_input("Barcode", value="3083680085304")
        if st.button("Load Barcode") or "whatif_bc" not in st.session_state or st.session_state["whatif_bc_code"] != bc:
            try:
                base_product, _ = fetch_off_product(bc)
                st.session_state["whatif_bc"] = base_product
                st.session_state["whatif_bc_code"] = bc
            except Exception as exc:
                st.error(str(exc))
                base_product = copy.deepcopy(PRESETS["NOVA 3 — Canned Sweetcorn in Salted Water"])
        else:
            base_product = copy.deepcopy(st.session_state["whatif_bc"])

mod_product = copy.deepcopy(base_product)
cur_adds = set(mod_product.get("additives_tags") or [])
cur_ings = set(mod_product.get("ingredients_tags") or [])

c_ctrl, c_res = st.columns([1.0, 1.35])

with c_ctrl:
    st.subheader("Perturbations")
    keep_text = st.checkbox(
        "Has ingredient text (unchecking tests the NOVA-2 missing-text shortcut)",
        value=bool(str(mod_product.get("ingredients_text") or "").strip()),
    )
    if not keep_text:
        mod_product["ingredients_text"] = ""
        mod_product["ingredients_tags"] = []
        mod_product["ingredients_ordered"] = []
        mod_product["ingredients_n"] = np.nan
    else:
        if not str(mod_product.get("ingredients_text") or "").strip():
            mod_product["ingredients_text"] = "water, food ingredient"

    st.markdown("**Additives (E-numbers)**")
    new_adds = set(cur_adds)
    for tag, lbl in TOGGLE_ADDITIVES:
        checked = st.checkbox(lbl, value=(tag in cur_adds), key=f"add_{tag}")
        if checked:
            new_adds.add(tag)
        else:
            new_adds.discard(tag)
    mod_product["additives_tags"] = sorted(new_adds)
    mod_product["additives_n"] = len(new_adds)

    st.markdown("**Ingredient Markers**")
    new_ings = set(mod_product.get("ingredients_tags") or [])
    for tag, lbl in TOGGLE_INGREDIENTS:
        checked = st.checkbox(lbl, value=(tag in cur_ings), key=f"ing_{tag}")
        if checked:
            new_ings.add(tag)
        else:
            new_ings.discard(tag)
    if keep_text:
        mod_product["ingredients_tags"] = sorted(new_ings)
        mod_product["ingredients_n"] = max(len(new_ings), int(mod_product.get("ingredients_n") or 0) if pd.notna(mod_product.get("ingredients_n")) else len(new_ings))

    st.markdown("**Nutrients (per 100 g)**")
    def _val(k, default=0.0):
        v = mod_product.get(k)
        return float(default if v is None or (isinstance(v, float) and np.isnan(v)) else v)

    mod_product["sugars_100g"] = st.slider("Sugars (g)", 0.0, 80.0, min(80.0, _val("sugars_100g")), 0.5)
    mod_product["salt_100g"] = st.slider("Salt (g)", 0.0, 15.0, min(15.0, _val("salt_100g")), 0.1)
    mod_product["fat_100g"] = st.slider("Fat (g)", 0.0, 100.0, min(100.0, _val("fat_100g")), 0.5)
    mod_product["proteins_100g"] = st.slider("Proteins (g)", 0.0, 60.0, min(60.0, _val("proteins_100g")), 0.5)

base_res = predict_all(base_product, primary_model="lightgbm", top_k=8)
mod_res = predict_all(mod_product, primary_model="lightgbm", top_k=8)

with c_res:
    st.subheader(f"Live Prediction Shift — {mod_product.get('product_name') or 'Product'}")
    m1, m2, m3, m4 = st.columns(4)
    b_lgb, m_lgb = base_res["primary_pred"], mod_res["primary_pred"]
    m1.metric("LightGBM", f"NOVA {m_lgb}", f"was NOVA {b_lgb}" if m_lgb != b_lgb else f"{mod_res['primary_proba'][m_lgb - 1]:.1%} conf.")

    df_m = mod_res["all_models_df"].set_index("model")
    m2.metric("Decision Tree", f"NOVA {int(df_m.loc['decision_tree', 'pred_nova'])}",
              f"{df_m.loc['decision_tree', 'confidence']:.1%}")
    m3.metric("LogReg (dense)", f"NOVA {int(df_m.loc['logreg', 'pred_nova'])}",
              f"{df_m.loc['logreg', 'confidence']:.1%}")
    vg = mod_res["verdict_gated"]
    vu = mod_res["verdict_ungated"]
    m4.metric("Rule Replica", f"NOVA {vu.group}",
              f"Gated: {'abstains (' + vg.reason + ')' if vg.group is None else f'NOVA {vg.group}'}")

    comp_df = pd.DataFrame({
        "NOVA": ["NOVA 1", "NOVA 2", "NOVA 3", "NOVA 4"],
        "Baseline": base_res["primary_proba"],
        "Perturbed": mod_res["primary_proba"],
    })
    fig = go.Figure()
    fig.add_bar(name="Baseline", x=comp_df["NOVA"], y=comp_df["Baseline"], marker_color=NOVA_COLORS[2])
    fig.add_bar(name="Perturbed", x=comp_df["NOVA"], y=comp_df["Perturbed"], marker_color="#eb6834")
    fig.update_layout(barmode="group", yaxis_range=[0, 1.05], height=330, margin=dict(t=20, b=20),
                      yaxis_title="LightGBM Probability")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Perturbed Top TreeSHAP Drivers")
    drv = pd.DataFrame(mod_res["shap"]["top_drivers"])
    st.dataframe(drv, use_container_width=True, hide_index=True)
