"""Page 1: Model Benchmark, Confusion Matrices, Tuning Curves & Efficiency Frontier."""
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from nova.config import FIGURES
from utils import NOVA_COLORS, load_all_metrics, load_results_table, load_table

st.set_page_config(page_title="Benchmark — NOVA Classifier", layout="wide")
st.title("Benchmark, Model Selection & Efficiency")

df = load_results_table().sort_values("macro_f1", ascending=False)
metrics_all = load_all_metrics()

c1, c2, c3, c4 = st.columns(4)
best = df.iloc[0]
c1.metric("Top Model", best["label"])
c2.metric("Test Macro-F1", f"{best['macro_f1']:.4f}", f"95% CI {best['macro_f1_ci']}")
c3.metric("Test Accuracy", f"{best['accuracy']:.4f}")
c4.metric("Test Size", "60,003 products")

st.subheader("Full Test Benchmark Table (60,003 frozen test rows)")
show_cols = [
    "label", "macro_f1", "macro_f1_ci", "accuracy", "weighted_f1", "roc_auc_ovr",
    "ordinal_mae", "qwk", "ece", "upf_recall_at_p95", "train_seconds", "infer_ms_per_1k",
    "size_mb", "macro_f1_tuned_rule",
]
st.dataframe(
    df[show_cols].style.format(
        {
            "macro_f1": "{:.4f}",
            "accuracy": "{:.4f}",
            "weighted_f1": "{:.4f}",
            "roc_auc_ovr": "{:.4f}",
            "ordinal_mae": "{:.4f}",
            "qwk": "{:.4f}",
            "ece": "{:.4f}",
            "upf_recall_at_p95": "{:.4f}",
            "train_seconds": "{:.1f}",
            "infer_ms_per_1k": "{:.2f}",
            "size_mb": "{:.3f}",
            "macro_f1_tuned_rule": lambda v: "—" if pd.isna(v) else f"{v:.4f}",
        }
    ),
    use_container_width=True,
    hide_index=True,
)

col1, col2 = st.columns([1.2, 1.0])
with col1:
    st.subheader("Test Macro-F1 Comparison (Non-Majority Models)")
    non_maj = df[df["model"] != "majority"].sort_values("macro_f1")
    fig_f1 = px.bar(
        non_maj,
        y="label",
        x="macro_f1",
        orientation="h",
        text_auto=".4f",
        color="macro_f1",
        color_continuous_scale=["#86b6ef", "#1c5cab", "#0d366b"],
    )
    fig_f1.update_layout(
        xaxis_range=[0.97, 1.001],
        coloraxis_showscale=False,
        height=390,
        margin=dict(t=15, b=15),
    )
    st.plotly_chart(fig_f1, use_container_width=True)

with col2:
    st.subheader("Inspect Model Confusion Matrix")
    pick = st.selectbox(
        "Model",
        df["model"].tolist(),
        format_func=lambda m: f"{metrics_all[m]['label']} (F1 {metrics_all[m]['macro_f1']:.4f})",
    )
    cm = np.asarray(metrics_all[pick]["confusion"], dtype=int)
    cm_df = pd.DataFrame(cm, index=[f"True {i}" for i in (1, 2, 3, 4)], columns=[f"Pred {i}" for i in (1, 2, 3, 4)])
    fig_cm = px.imshow(cm_df, text_auto=True, color_continuous_scale="Blues", aspect="auto")
    fig_cm.update_layout(height=340, margin=dict(t=15, b=15), coloraxis_showscale=False)
    st.plotly_chart(fig_cm, use_container_width=True)

st.subheader("Task C: Model Efficiency Pareto Frontier")
pareto_fig = FIGURES / "efficiency" / "pareto_frontier.png"
if pareto_fig.exists():
    st.image(str(pareto_fig), use_container_width=True)
pareto_df = load_table("tables/efficiency_pareto.csv")
if pareto_df is not None:
    with st.expander("Pareto Optimality Table"):
        st.dataframe(pareto_df, use_container_width=True, hide_index=True)

st.subheader("Decision Tree Pruning & PCA Pipeline Studies")
c_dt, c_pca = st.columns(2)
with c_dt:
    dt_img = FIGURES / "models" / "decision_tree_tuning.png"
    if dt_img.exists():
        st.image(str(dt_img), caption="1-SE depth & cost-complexity pruning curves", use_container_width=True)
with c_pca:
    pca_img = FIGURES / "models" / "pca_study.png"
    if pca_img.exists():
        st.image(str(pca_img), caption="Explained variance & PCA impact on LogReg vs LightGBM", use_container_width=True)
