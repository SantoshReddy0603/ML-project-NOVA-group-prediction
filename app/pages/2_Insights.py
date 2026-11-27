"""Page 2: Deep Insights — Task A (Ablation), Task E (Errors & Mislabel Browser), Task F (Interpretability)."""
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import pandas as pd
import plotly.express as px
import streamlit as st

from nova.config import FIGURES
from utils import load_table

st.set_page_config(page_title="Insights — NOVA Classifier", layout="wide")
st.title("Analytical Insights: Ablation (A), Errors & Noise (E), Interpretability (F)")

tab_a, tab_e, tab_f = st.tabs([
    "Task A: Feature Ablation & Shapley",
    "Task E: Errors & Flagged Mislabels",
    "Task F: Interpretability & Counterfactuals",
])


def show_fig(subpath, caption=""):
    p = FIGURES / subpath
    if p.exists():
        st.image(str(p), caption=caption, use_container_width=True)
    else:
        st.warning(f"Figure not found yet: {p}")


with tab_a:
    st.subheader("Exact Shapley Attribution Across Information Groups {N, A, I, C, M}")
    shapley = load_table("tables/ablation_shapley.json")
    if shapley:
        macro = shapley["macro_f1"]
        cols = st.columns(5)
        for col, g, name in zip(
            cols,
            ["I", "A", "C", "N", "M"],
            ["Ingredients (I)", "Additives (A)", "Category (C)", "Nutrition (N)", "Metadata (M)"],
        ):
            col.metric(name, f"+{macro[g]['mean']:.4f}", f"±{macro[g]['std']:.4f} SD")

    c1, c2 = st.columns(2)
    with c1:
        show_fig("ablation/shapley_macro_f1.png")
    with c2:
        show_fig("ablation/shapley_by_class.png")

    st.subheader("Cross-Model Ablation Ladder (8 Benchmark Models × 13 Configurations)")
    show_fig("ablation/ladder_heatmap.png")
    c3, c4 = st.columns(2)
    with c3:
        show_fig("ablation/cumulative_curve.png")
    with c4:
        show_fig("ablation/leave_one_out_drop.png")

    ladder_df = load_table("tables/ablation_ladder.csv")
    if ladder_df is not None:
        with st.expander("Raw Ablation Ladder Table"):
            st.dataframe(ladder_df, use_container_width=True, hide_index=True)

with tab_e:
    st.subheader("Error Provenance & Model-Family Differences")
    err_sum = load_table("tables/errors_summary.json")
    if err_sum:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("LightGBM Test Errors", f"{err_sum['lightgbm_test_errors']} / {err_sum['test_rows']:,}")
        c2.metric("Replica Agrees w/ LGBM != Label", f"{err_sum['lightgbm_provenance']['model_agrees_with_replica']}")
        c3.metric("All 9 Models Wrong (Test)", f"{err_sum['all_9_models_wrong']}")
        c4.metric("Confident OOF Flags (Train)", f"{err_sum['oof_label_noise']['total_oof_flagged']:,}")

    c1, c2 = st.columns(2)
    with c1:
        show_fig("errors/label_provenance.png")
    with c2:
        show_fig("errors/error_overlap.png")

    c3, c4 = st.columns(2)
    with c3:
        show_fig("errors/family_comparison.png")
    with c4:
        show_fig("errors/off_live_audit.png")

    show_fig("errors/error_by_characteristics.png")

    audit_df = load_table("tables/errors_off_live_audit.csv")
    if audit_df is not None:
        with st.expander("Live Open Food Facts Verification Audit (50 Flagged Products)"):
            st.dataframe(audit_df, use_container_width=True, hide_index=True)

    cs_df = load_table("tables/errors_case_studies.csv")
    if cs_df is not None:
        with st.expander("NOVA 2 vs 3 & NOVA 3 Boundary Case Studies"):
            st.dataframe(cs_df, use_container_width=True, hide_index=True)

    st.subheader("Flagged Likely Mislabels Browser (Confident Learning on 3-Booster OOF)")
    flagged = load_table("tables/errors_flagged_oof.csv")
    if flagged is not None:
        fc1, fc2, fc3, fc4 = st.columns(4)
        with fc1:
            stored_pick = st.multiselect("Stored NOVA", [1, 2, 3, 4], default=[1, 2, 3, 4])
        with fc2:
            pred_pick = st.multiselect("Ensemble Predicted NOVA", [1, 2, 3, 4], default=[1, 2, 3, 4])
        with fc3:
            rep_only = st.selectbox("Rule Replica Agreement", ["All", "Replica == Ensemble", "Replica != Ensemble"])
        with fc4:
            min_conf = st.slider("Min Ensemble Confidence", 0.50, 0.99, 0.80, 0.01)

        view = flagged[
            flagged["stored_nova"].isin(stored_pick)
            & flagged["ens_pred"].isin(pred_pick)
            & (flagged["ens_conf"] >= min_conf)
        ]
        if rep_only == "Replica == Ensemble":
            view = view[view["replica_matches_ens"] == True]
        elif rep_only == "Replica != Ensemble":
            view = view[view["replica_matches_ens"] == False]
        st.caption(f"Showing {len(view)} of {len(flagged)} top-ranked OOF flagged products")
        st.dataframe(
            view[[
                "code", "product_name", "stored_nova", "ens_pred", "ens_conf",
                "n_boosters_agree", "replica", "replica_matches_ens", "deciding_markers", "ingredients_text",
            ]].head(200),
            use_container_width=True,
            hide_index=True,
        )

with tab_f:
    st.subheader("TreeSHAP Across LightGBM, XGBoost & CatBoost")
    c1, c2 = st.columns(2)
    with c1:
        show_fig("explain/group_shap_vs_ablation.png")
    with c2:
        show_fig("explain/shap_model_agreement.png")

    show_fig("explain/shap_top20_by_class_lgbm.png")
    show_fig("explain/shap_beeswarm_lgbm.png")

    st.subheader("Impurity vs Validation Permutation & Decision Tree vs OFF Rule")
    c3, c4 = st.columns(2)
    with c3:
        show_fig("explain/impurity_vs_permutation.png")
    with c4:
        show_fig("explain/tree_vs_rule.png")

    st.subheader("Input Sensitivity (PDP / ICE) & Pivotal Single-Marker Counterfactuals")
    c5, c6 = st.columns([1.25, 1.0])
    with c5:
        show_fig("explain/pdp_and_sensitivity.png")
    with c6:
        show_fig("explain/pivotal_markers.png")

    cf_df = load_table("tables/explain_counterfactuals.csv")
    if cf_df is not None:
        with st.expander("Single-Feature Removal Counterfactuals (2,000 NOVA 4 Test Products)"):
            st.dataframe(cf_df.head(50), use_container_width=True, hide_index=True)
