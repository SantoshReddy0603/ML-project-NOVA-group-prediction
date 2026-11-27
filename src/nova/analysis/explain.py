"""Task F: Model interpretability & explainability across tree/linear models.

Computes:
  1. Multi-class TreeSHAP across LightGBM, XGBoost, and CatBoost (test sample).
  2. Model explanation agreement (LightGBM/XGBoost/CatBoost SHAP + RF impurity).
  3. Impurity vs permutation importance (Decision Tree & RF on validation fold 0).
  4. Group-level SHAP attribution vs Task A exact Shapley ablation.
  5. Pruned Decision Tree split features vs OFF rule-replica marker logic.
  6. Input sensitivity (PDP/ICE + marker toggles) and single-feature counterfactuals.

Also exposes `explain_one()` for reuse by the Streamlit UI.

    python -m nova.analysis.explain
"""
import json

import joblib
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import shap
from catboost import Pool
from scipy.stats import spearmanr
from sklearn.tree import export_text, plot_tree

from nova.analysis import style
from nova.config import FIGURES, MODELS, SEED, TABLES
from nova.models.data import Dataset, fill_missing
from nova.models.evaluate import macro_f1
from nova.rules.off_nova import load_markers

OUT_FIG = FIGURES / "explain"
OUT_FIG.mkdir(parents=True, exist_ok=True)

GROUP_COLORS = {
    "N": style.NOVA_COLORS[2],
    "A": style.ACCENT,
    "I": style.NOVA_COLORS[4],
    "C": style.NOVA_COLORS[3],
    "M": style.NOVA_COLORS[1],
}
STRUCTURAL_PROXIES = {
    "additives_n",
    "ingredients_n",
    "has_ingredients_text",
    "n_categories",
    "unknown_share",
    "palm_oil_n",
    "n_colour",
    "n_preservative",
    "n_antioxidant_acidity",
    "n_thickener_emulsifier",
    "n_acidity_anticaking",
    "n_flavour_enhancer",
    "n_glazing_gas",
    "n_sweetener",
    "n_misc_900",
    "n_modified_starch_other",
}


def save(fig, name):
    fig.savefig(OUT_FIG / f"{name}.png")
    plt.close(fig)


def infer_group(feature_name):
    if feature_name.startswith("add=") or feature_name == "additives_n" or feature_name.startswith("n_"):
        if feature_name == "n_categories":
            return "C"
        if feature_name == "n_nutrients_present":
            return "N"
        return "A"
    if feature_name.startswith(("ing=", "ana=", "proc_", "ingtext_svd")) or feature_name in (
        "ingredients_n", "unknown_share", "palm_oil_n", "has_ingredients_text"
    ):
        return "I"
    if feature_name.startswith(("cat=", "fg=")):
        return "C"
    if feature_name.startswith(("ctry=", "lab=", "pack=", "name_svd")) or feature_name in ("brand_log_count", "has_brand"):
        return "M"
    return "N"


def _normalize_shap(sv, n_rows, n_feat, n_classes=4):
    """Normalize TreeExplainer shap_values across shap versions to shape (n_rows, n_feat, n_classes)."""
    if isinstance(sv, list):
        arr = np.stack([np.asarray(c, dtype=np.float32) for c in sv], axis=-1)
    else:
        arr = np.asarray(sv, dtype=np.float32)
        if arr.ndim == 2 and n_rows == 1 and arr.shape == (n_feat, n_classes):
            arr = arr[None, :, :]
        elif arr.ndim == 3 and arr.shape == (n_classes, n_rows, n_feat):
            arr = np.transpose(arr, (1, 2, 0))
    assert arr.shape == (n_rows, n_feat, n_classes), f"Unexpected SHAP shape {arr.shape}"
    return arr


def explain_one(model, X_row, feature_names, group_of=None, explainer=None, top_k=10):
    """Compute single-product TreeSHAP drivers for the UI."""
    n_feat = X_row.shape[1]
    proba = model.predict_proba(X_row)[0]
    pred_idx = int(np.argmax(proba))

    if model.__class__.__name__.startswith("CatBoost"):
        raw = model.get_feature_importance(Pool(X_row), type="ShapValues")
        sv_arr = np.transpose(raw[:, :, :-1], (0, 2, 1)).astype(np.float32)
        base_vals = raw[0, :, -1].astype(float).tolist()
    else:
        exp = explainer if explainer is not None else shap.TreeExplainer(model)
        try:
            sv = exp.shap_values(X_row)
        except Exception:
            sv = exp.shap_values(X_row.toarray() if sp.issparse(X_row) else np.asarray(X_row))
        sv_arr = _normalize_shap(sv, X_row.shape[0], n_feat)
        ev = np.asarray(exp.expected_value, dtype=float).ravel()
        base_vals = ev.tolist() if len(ev) == 4 else [float(ev[0])] * 4

    shap_vec = sv_arr[0, :, pred_idx]
    vals = X_row.toarray().ravel() if sp.issparse(X_row) else np.asarray(X_row).ravel()
    order = np.argsort(-np.abs(shap_vec))[:top_k]

    drivers = []
    for j in order:
        fname = str(feature_names[j])
        grp = str(group_of[j]) if group_of is not None else infer_group(fname)
        val = float(vals[j]) if not np.isnan(vals[j]) else None
        drivers.append({"feature": fname, "group": grp, "value": val, "shap": float(shap_vec[j])})

    return {
        "pred_class": pred_idx + 1,
        "proba": [float(p) for p in proba],
        "base_value": float(base_vals[pred_idx]),
        "base_values": base_vals,
        "shap_for_pred": shap_vec,
        "top_drivers": drivers,
    }


def stratified_indices(y, n, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = []
    for c in np.unique(y):
        rows = np.where(y == c)[0]
        k = max(1, int(round(n * len(rows) / len(y))))
        idx.append(rng.choice(rows, min(k, len(rows)), replace=False))
    return np.sort(np.concatenate(idx))


def booster_shap(model_name, model, X_sample):
    n_rows, n_feat = X_sample.shape
    if model_name == "catboost":
        raw = model.get_feature_importance(Pool(X_sample), type="ShapValues")
        return np.transpose(raw[:, :, :-1], (0, 2, 1)).astype(np.float32)
    exp = shap.TreeExplainer(model)
    try:
        sv = exp.shap_values(X_sample)
    except Exception:
        sv = exp.shap_values(X_sample.toarray())
    return _normalize_shap(sv, n_rows, n_feat)


def plot_lgbm_top20(imp_df):
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6))
    for cls, ax in enumerate(axes.flat, start=1):
        sub = imp_df.sort_values(f"lgbm_nova{cls}", ascending=False).head(20)
        y = np.arange(len(sub))
        vals = sub[f"lgbm_nova{cls}"].to_numpy()
        cols = [GROUP_COLORS[g] for g in sub["group"]]
        ax.barh(y, vals, color=cols, height=0.68)
        ax.set_yticks(y, [f"{f} [{g}]" for f, g in zip(sub["feature"], sub["group"])], fontsize=7.6)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Mean |SHAP value|")
        ax.set_title(f"NOVA {cls} — Top 20 LightGBM SHAP drivers")
    handles = [mpl.patches.Patch(color=c, label=f"Group {g}") for g, c in GROUP_COLORS.items()]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=5, fontsize=9)
    fig.suptitle("LightGBM TreeSHAP feature importance by NOVA class (n = 3,000 test sample)",
                 x=0.01, y=0.988, ha="left", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.925])
    save(fig, "shap_top20_by_class_lgbm")


def plot_lgbm_beeswarm(sv_lgbm, X_dense, names, imp_df):
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6))
    cmap = plt.get_cmap("coolwarm")
    for cls, ax in enumerate(axes.flat, start=1):
        top_feats = imp_df.sort_values(f"lgbm_nova{cls}", ascending=False).head(12)["feature"].tolist()
        name_to_idx = {n: i for i, n in enumerate(names)}
        for row_i, fname in enumerate(top_feats):
            j = name_to_idx[fname]
            s = sv_lgbm[:, j, cls - 1]
            v = X_dense[:, j]
            jitter = rng.uniform(-0.24, 0.24, size=len(s))
            nan_mask = np.isnan(v)
            valid = ~nan_mask
            if valid.any():
                lo, hi = np.nanpercentile(v[valid], [2, 98])
                norm_v = np.clip((v[valid] - lo) / (hi - lo + 1e-9), 0, 1) if hi > lo else np.full(valid.sum(), 0.5)
                ax.scatter(s[valid], row_i + jitter[valid], c=norm_v, cmap=cmap, s=5, alpha=0.55,
                           edgecolors="none", rasterized=True)
            if nan_mask.any():
                ax.scatter(s[nan_mask], row_i + jitter[nan_mask], color="#c8c8c8", s=4, alpha=0.45,
                           edgecolors="none", rasterized=True)
        ax.axvline(0, color=style.INK_2, lw=0.8, ls="--")
        ax.set_yticks(range(len(top_feats)), top_feats, fontsize=7.8)
        ax.invert_yaxis()
        ax.set_xlabel(f"SHAP value for NOVA {cls} log-odds")
        ax.grid(axis="y", visible=False)
        ax.set_title(f"NOVA {cls} SHAP distribution (blue = low / 0, red = high / 1, grey = NaN)")
    fig.suptitle("LightGBM SHAP beeswarm across NOVA 1-4 (n = 3,000 test sample)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "shap_beeswarm_lgbm")


def plot_model_agreement(imp_df):
    cols = ["lgbm_mean_abs", "xgb_mean_abs", "cat_mean_abs", "rf_impurity"]
    labels = ["LightGBM SHAP", "XGBoost SHAP", "CatBoost SHAP", "RF Impurity"]
    k = len(cols)
    rho = np.zeros((k, k), dtype=float)
    jacc20 = np.zeros((k, k), dtype=float)
    top20 = {c: set(imp_df.sort_values(c, ascending=False).head(20)["feature"]) for c in cols}
    top50 = {c: set(imp_df.sort_values(c, ascending=False).head(50)["feature"]) for c in cols}
    for i, c1 in enumerate(cols):
        for j, c2 in enumerate(cols):
            rho[i, j] = float(spearmanr(imp_df[c1], imp_df[c2]).statistic)
            u = len(top20[c1] | top20[c2])
            jacc20[i, j] = float(len(top20[c1] & top20[c2]) / u) if u else 1.0

    # Union of top 12 features across the 3 boosters for direct comparison
    top_union = []
    for c in cols[:3]:
        for f in imp_df.sort_values(c, ascending=False).head(8)["feature"]:
            if f not in top_union:
                top_union.append(f)
    sub = imp_df.set_index("feature").loc[top_union[:15], cols].copy()
    sub = sub.div(sub.sum(axis=0), axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6), gridspec_kw={"width_ratios": [1.0, 1.35]})
    im = axes[0].imshow(jacc20, cmap=style.SEQ_CMAP, vmin=0, vmax=1, aspect="equal")
    axes[0].set_xticks(range(k), labels, rotation=22, ha="right", fontsize=8)
    axes[0].set_yticks(range(k), labels, fontsize=8)
    for i in range(k):
        for j in range(k):
            axes[0].text(j, i, f"J={jacc20[i, j]:.2f}\nρ={rho[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                         color="white" if jacc20[i, j] > 0.55 else style.INK)
    axes[0].grid(False)
    axes[0].set_title("Top-20 Jaccard & global Spearman ρ")
    fig.colorbar(im, ax=axes[0], fraction=0.035, pad=0.03)

    y = np.arange(len(sub))
    h = 0.2
    pal = [style.ACCENT, style.NOVA_COLORS[4], style.NOVA_COLORS[3], style.NOVA_COLORS[1]]
    for i, (c, lbl) in enumerate(zip(cols, labels)):
        axes[1].barh(y + (i - 1.5) * h, sub[c].to_numpy(), height=h * 0.9, color=pal[i], label=lbl)
    axes[1].set_yticks(y, sub.index, fontsize=7.8)
    axes[1].invert_yaxis()
    axes[1].grid(axis="y", visible=False)
    axes[1].set_xlabel("Share of importance within union of top features")
    axes[1].set_title("Cross-model consensus on leading drivers")
    axes[1].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    save(fig, "shap_model_agreement")

    agree_json = {
        "spearman_matrix": pd.DataFrame(rho, index=labels, columns=labels).round(4).to_dict(),
        "top20_jaccard": pd.DataFrame(jacc20, index=labels, columns=labels).round(4).to_dict(),
        "top50_lgbm_vs_xgb_jaccard": round(len(top50["lgbm_mean_abs"] & top50["xgb_mean_abs"]) / len(top50["lgbm_mean_abs"] | top50["xgb_mean_abs"]), 4),
        "top50_lgbm_vs_cat_jaccard": round(len(top50["lgbm_mean_abs"] & top50["cat_mean_abs"]) / len(top50["lgbm_mean_abs"] | top50["cat_mean_abs"]), 4),
        "top50_lgbm_vs_rf_jaccard": round(len(top50["lgbm_mean_abs"] & top50["rf_impurity"]) / len(top50["lgbm_mean_abs"] | top50["rf_impurity"]), 4),
    }
    (TABLES / "explain_model_agreement.json").write_text(json.dumps(agree_json, indent=2))
    return agree_json


def analyse_impurity_vs_permutation(ds, imp_df):
    val_pool = np.where(ds.fold == 0)[0]
    val_sub = stratified_indices(ds.y_train[val_pool], 5000, seed=SEED)
    idx = val_pool[val_sub]
    X_val = fill_missing(ds.X_train[idx]).toarray().astype(np.float32)
    y_val = ds.y_train[idx]

    dt = joblib.load(MODELS / "decision_tree.joblib")
    rf = joblib.load(MODELS / "random_forest.joblib")

    dt_used = np.unique(dt.tree_.feature[dt.tree_.feature >= 0])
    rf_top80 = np.argsort(-rf.feature_importances_)[:80]
    lgb_top40 = imp_df.sort_values("lgbm_mean_abs", ascending=False).head(40).index.to_numpy()
    rf_cand = np.unique(np.concatenate([rf_top80, lgb_top40]))

    rng = np.random.default_rng(SEED)
    rows = []
    for mname, model, cand in (("decision_tree", dt, dt_used), ("random_forest", rf, rf_cand)):
        base = macro_f1(y_val, model.predict(X_val))
        mdi = model.feature_importances_
        X_work = X_val.copy()
        for j in cand:
            orig = X_work[:, j].copy()
            drops = []
            for _ in range(5):
                X_work[:, j] = rng.permutation(orig)
                drops.append(base - macro_f1(y_val, model.predict(X_work)))
            X_work[:, j] = orig
            rows.append(
                {
                    "model": mname,
                    "feature": str(ds.names[j]),
                    "group": str(ds.group_of[j]),
                    "mdi_importance": float(mdi[j]),
                    "perm_f1_drop_mean": float(np.mean(drops)),
                    "perm_f1_drop_std": float(np.std(drops, ddof=1)),
                }
            )
    perm_df = pd.DataFrame(rows)
    perm_df.to_csv(TABLES / "explain_impurity_vs_permutation.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
    for ax, mname, title in zip(
        axes,
        ("decision_tree", "random_forest"),
        ("Decision Tree (pruned)", "Random Forest"),
    ):
        sub = perm_df[perm_df["model"] == mname].copy()
        sub["mdi_norm"] = sub["mdi_importance"] / max(sub["mdi_importance"].sum(), 1e-9)
        pos_perm = sub["perm_f1_drop_mean"].clip(lower=0)
        sub["perm_norm"] = pos_perm / max(pos_perm.sum(), 1e-9)
        sub["comb"] = sub["mdi_norm"] + sub["perm_norm"]
        top = sub.sort_values("comb", ascending=False).head(15)
        y = np.arange(len(top))
        h = 0.36
        ax.barh(y - h / 2, top["mdi_norm"], height=h, color=style.NOVA_COLORS[2], label="Train MDI impurity (norm.)")
        ax.barh(y + h / 2, top["perm_norm"], height=h, color=style.ACCENT, label="Val permutation F1 drop (norm.)")
        ax.set_yticks(y, top["feature"], fontsize=7.8)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Share of importance")
        ax.set_title(f"{title}: Impurity vs Validation Permutation")
        ax.legend(loc="lower right", fontsize=8)
    fig.suptitle("Impurity vs permutation importance on held-out validation fold 0 (n = 5,000)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "impurity_vs_permutation")
    return perm_df


def analyse_group_shap_vs_ablation(imp_df):
    groups = list("NAICM")
    rows = []
    for m in ("lgbm", "xgb", "cat"):
        gsum = imp_df.groupby("group")[f"{m}_mean_abs"].sum().reindex(groups).fillna(0.0)
        tot = float(gsum.sum())
        for g in groups:
            row = {
                "model": m,
                "group": g,
                "sum_mean_abs_shap": float(gsum[g]),
                "share_overall": float(gsum[g] / tot) if tot else 0.0,
            }
            for c in range(1, 5):
                csum = imp_df.groupby("group")[f"{m}_nova{c}"].sum().reindex(groups).fillna(0.0)
                ctot = float(csum.sum())
                row[f"share_nova{c}"] = float(csum[g] / ctot) if ctot else 0.0
            rows.append(row)
    gshap_df = pd.DataFrame(rows)
    gshap_df.to_csv(TABLES / "explain_group_shap.csv", index=False)

    shapley_path = TABLES / "ablation_shapley.json"
    if not shapley_path.exists():
        return gshap_df

    ab = json.loads(shapley_path.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))

    # Panel 1: Overall share comparison
    methods = [("ablation", "Task A Shapley (LGBM)"), ("lgbm", "LightGBM TreeSHAP"),
               ("xgb", "XGBoost TreeSHAP"), ("cat", "CatBoost TreeSHAP")]
    x = np.arange(len(groups))
    w = 0.19
    pal = [style.INK, style.ACCENT, style.NOVA_COLORS[4], style.NOVA_COLORS[2]]
    ab_tot = sum(max(ab["macro_f1"][g]["mean"], 0) for g in groups)
    ab_shares = [max(ab["macro_f1"][g]["mean"], 0) / ab_tot if ab_tot else 0 for g in groups]

    for i, (mkey, mlbl) in enumerate(methods):
        if mkey == "ablation":
            vals = ab_shares
        else:
            vals = gshap_df[gshap_df["model"] == mkey].set_index("group").reindex(groups)["share_overall"].to_numpy()
        axes[0].bar(x + (i - 1.5) * w, vals, width=w * 0.92, color=pal[i], label=mlbl)
    axes[0].set_xticks(x, groups)
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    axes[0].grid(axis="x", visible=False)
    axes[0].set_ylabel("Share of total attribution")
    axes[0].set_title("Group shares: Task A Shapley ablation vs TreeSHAP")
    axes[0].legend(loc="upper right", fontsize=8)

    # Panel 2: Per-class share comparison (LightGBM TreeSHAP vs Task A per-class Shapley)
    classes = [1, 2, 3, 4]
    cx = np.arange(len(classes))
    lgb_g = gshap_df[gshap_df["model"] == "lgbm"].set_index("group")
    bottom_s = np.zeros(len(classes))
    for g in ["I", "A", "C", "N", "M"]:
        vals = np.array([lgb_g.loc[g, f"share_nova{c}"] for c in classes])
        axes[1].bar(cx - 0.18, vals, bottom=bottom_s, width=0.34, color=GROUP_COLORS[g], edgecolor="white", lw=0.6,
                    label=f"Group {g}")
        bottom_s += vals
    bottom_a = np.zeros(len(classes))
    for g in ["I", "A", "C", "N", "M"]:
        vals = []
        for c in classes:
            ctot = sum(max(ab[f"f1_nova{c}"][gg]["mean"], 0) for gg in groups)
            vals.append(max(ab[f"f1_nova{c}"][g]["mean"], 0) / ctot if ctot else 0)
        vals = np.array(vals)
        axes[1].bar(cx + 0.18, vals, bottom=bottom_a, width=0.34, color=GROUP_COLORS[g], edgecolor="white", lw=0.6,
                    alpha=0.65, hatch="//")
        bottom_a += vals
    axes[1].set_xticks(cx, [f"NOVA {c}\n(SHAP | Abl)" for c in classes])
    axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    axes[1].set_ylim(0, 1.15)
    axes[1].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axes[1].grid(axis="x", visible=False)
    axes[1].set_title("Per-class shares: LightGBM SHAP (solid) vs Shapley ablation (hatched)")
    axes[1].legend(loc="upper center", fontsize=7.5, ncol=5)

    fig.tight_layout()
    save(fig, "group_shap_vs_ablation")
    return gshap_df


def classify_feature_against_off_markers(feat_name, markers):
    cfg = markers["config"]
    tax = markers["taxonomy"]
    prefix_map = {"add=": "additives", "ing=": "ingredients", "cat=": "categories"}
    for pfx, kind in prefix_map.items():
        if feat_name.startswith(pfx):
            tag = feat_name[len(pfx):]
            if f"{kind}/{tag}" in cfg:
                return "exact_off_marker", int(cfg[f"{kind}/{tag}"])
            if tag in tax.get(kind, {}):
                return "exact_off_marker", int(tax[kind][tag])
    if feat_name.startswith("proc_"):
        tag = "en:" + feat_name[len("proc_"):]
        if tag in tax.get("ingredients_processing", {}):
            return "exact_off_marker", int(tax["ingredients_processing"][tag])
    if feat_name in STRUCTURAL_PROXIES:
        return "rule_structural_proxy", None
    return "other_feature", None


def analyse_tree_vs_rule(ds):
    dt = joblib.load(MODELS / "decision_tree.joblib")
    markers = load_markers()

    rules_txt = export_text(dt, feature_names=list(ds.names), max_depth=4)
    (TABLES / "explain_tree_top_rules.txt").write_text(rules_txt)

    tree_feats = dt.tree_.feature
    used_idx = np.unique(tree_feats[tree_feats >= 0])
    used_rows = []
    for j in used_idx:
        fname = str(ds.names[j])
        cat, marker_g = classify_feature_against_off_markers(fname, markers)
        used_rows.append(
            {
                "feature": fname,
                "group": str(ds.group_of[j]),
                "impurity_importance": float(dt.feature_importances_[j]),
                "n_splits": int((tree_feats == j).sum()),
                "off_relation": cat,
                "off_marker_group": marker_g,
            }
        )
    used_df = pd.DataFrame(used_rows).sort_values("impurity_importance", ascending=False).reset_index(drop=True)
    used_df["off_marker_group"] = [int(x) if pd.notna(x) else None for x in used_df["off_marker_group"]]
    top25 = used_df.head(25)
    top20 = used_df.head(20)

    # Walk top depth-3 split nodes explicitly
    depth3_indices = set()

    def walk(node, d):
        if d > 3 or dt.tree_.feature[node] < 0:
            return
        depth3_indices.add(int(dt.tree_.feature[node]))
        walk(dt.tree_.children_left[node], d + 1)
        walk(dt.tree_.children_right[node], d + 1)

    walk(0, 0)
    depth3_df = used_df[used_df["feature"].isin([str(ds.names[j]) for j in depth3_indices])]

    summary = {
        "total_nodes": int(dt.tree_.node_count),
        "n_leaves": int(dt.get_n_leaves()),
        "max_depth": int(dt.get_depth()),
        "unique_split_features": int(len(used_df)),
        "all_splits_breakdown": used_df["off_relation"].value_counts().to_dict(),
        "top25_breakdown": top25["off_relation"].value_counts().to_dict(),
        "depth3_unique_features": int(len(depth3_df)),
        "depth3_breakdown": depth3_df["off_relation"].value_counts().to_dict(),
        "top20_features": [
            {**rec, "off_marker_group": None if pd.isna(rec["off_marker_group"]) else int(rec["off_marker_group"])}
            for rec in top20.to_dict("records")
        ],
    }
    (TABLES / "explain_tree_vs_rule.json").write_text(json.dumps(summary, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.8), gridspec_kw={"width_ratios": [0.95, 1.55]})
    rel_colors = {
        "exact_off_marker": style.ACCENT,
        "rule_structural_proxy": style.NOVA_COLORS[3],
        "other_feature": style.NOVA_COLORS[1],
    }
    rel_labels = {
        "exact_off_marker": "Exact OFF NOVA marker",
        "rule_structural_proxy": "Rule structural proxy (additives_n, has_text, …)",
        "other_feature": "Other correlated tag / nutrient",
    }
    y = np.arange(len(top20))
    axes[0].barh(y, top20["impurity_importance"], color=[rel_colors[r] for r in top20["off_relation"]], height=0.66)
    axes[0].set_yticks(y, top20["feature"], fontsize=7.8)
    axes[0].invert_yaxis()
    axes[0].grid(axis="y", visible=False)
    axes[0].set_xlabel("Decision Tree Gini importance")
    axes[0].set_title("Top 20 pruned DT splits vs OFF rule marker list")
    handles = [mpl.patches.Patch(color=rel_colors[k], label=rel_labels[k]) for k in rel_labels]
    axes[0].legend(handles=handles, loc="lower right", fontsize=7.8)

    plot_tree(
        dt,
        max_depth=2,
        feature_names=list(ds.names),
        class_names=["N1", "N2", "N3", "N4"],
        filled=True,
        proportion=True,
        rounded=True,
        fontsize=6,
        impurity=False,
        ax=axes[1],
    )
    axes[1].set_title("Top levels (depth 0-2) of the pruned Decision Tree")
    fig.tight_layout()
    save(fig, "tree_vs_rule")
    return summary


def analyse_pdp_and_counterfactuals(ds, lgb, xgb, cat):
    name_to_idx = {str(n): i for i, n in enumerate(ds.names)}
    pdp_idx = stratified_indices(ds.y_test, 1000, seed=SEED)
    X_pdp = ds.X_test[pdp_idx].toarray().astype(np.float32)

    cont_specs = [
        ("additives_n", np.arange(0, 11, dtype=np.float32), "Additives count"),
        ("ingredients_n", np.array([0, 1, 2, 3, 5, 8, 12, 16, 22, 30], dtype=np.float32), "Ingredients count"),
        ("sugars", np.linspace(0, 80, 9, dtype=np.float32), "Sugars (g / 100 g)"),
        ("salt", np.linspace(0, 10, 9, dtype=np.float32), "Salt (g / 100 g)"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(13.6, 7.6))
    for ax, (fname, grid, title) in zip(axes.flat[:4], cont_specs):
        j = name_to_idx[fname]
        X_tmp = X_pdp.copy()
        ice_curves = np.zeros((40, len(grid)), dtype=float)
        lgb_mean, xgb_mean, cat_mean = [], [], []
        for gi, val in enumerate(grid):
            X_tmp[:, j] = val
            p_l = lgb.predict_proba(X_tmp)[:, 3]
            p_x = xgb.predict_proba(sp.csr_matrix(X_tmp))[:, 3]
            p_c = cat.predict_proba(X_tmp)[:, 3]
            lgb_mean.append(float(p_l.mean()))
            xgb_mean.append(float(p_x.mean()))
            cat_mean.append(float(p_c.mean()))
            ice_curves[:, gi] = p_l[:40]
        for r in range(40):
            ax.plot(grid, ice_curves[r], color=style.NOVA_COLORS[1], alpha=0.18, lw=0.7)
        ax.plot(grid, lgb_mean, color=style.ACCENT, lw=2.3, marker="o", ms=4, label="LightGBM PDP")
        ax.plot(grid, xgb_mean, color=style.NOVA_COLORS[4], lw=1.7, ls="--", label="XGBoost PDP")
        ax.plot(grid, cat_mean, color="#2a9d8f", lw=1.7, ls=":", label="CatBoost PDP")
        ax.set_xlabel(title)
        ax.set_ylabel("Mean P(NOVA 4)")
        ax.set_ylim(0, 1.04)
        ax.set_title(f"PDP + 40 ICE: {title}")
    axes.flat[0].legend(loc="lower right", fontsize=7.8)

    # Panel 5: Marker toggles on non-NOVA-4 products -> jump in P(NOVA 4)
    non4_rows = X_pdp[ds.y_test[pdp_idx] != 3]
    toggle_markers = ["add=en:e322", "ing=en:flavouring", "ing=en:maltodextrin", "add=en:e415", "ing=en:modified-starch"]
    toggle_markers = [t for t in toggle_markers if t in name_to_idx]
    deltas4 = []
    for t in toggle_markers:
        j = name_to_idx[t]
        x0, x1 = non4_rows.copy(), non4_rows.copy()
        x0[:, j] = 0.0
        x1[:, j] = 1.0
        deltas4.append(
            {
                "marker": t,
                "lgbm": float((lgb.predict_proba(x1)[:, 3] - lgb.predict_proba(x0)[:, 3]).mean()),
                "xgb": float((xgb.predict_proba(sp.csr_matrix(x1))[:, 3] - xgb.predict_proba(sp.csr_matrix(x0))[:, 3]).mean()),
                "cat": float((cat.predict_proba(x1)[:, 3] - cat.predict_proba(x0)[:, 3]).mean()),
            }
        )
    t_df = pd.DataFrame(deltas4)
    y = np.arange(len(t_df))
    h = 0.25
    axes.flat[4].barh(y - h, t_df["lgbm"], height=h, color=style.ACCENT, label="LightGBM")
    axes.flat[4].barh(y, t_df["xgb"], height=h, color=style.NOVA_COLORS[4], label="XGBoost")
    axes.flat[4].barh(y + h, t_df["cat"], height=h, color="#2a9d8f", label="CatBoost")
    axes.flat[4].set_yticks(y, t_df["marker"], fontsize=8)
    axes.flat[4].invert_yaxis()
    axes.flat[4].set_xlim(0, 1.02)
    axes.flat[4].grid(axis="y", visible=False)
    axes.flat[4].set_xlabel("Mean Δ P(NOVA 4) when toggled 0 -> 1")
    axes.flat[4].set_title("Single NOVA-4 marker toggle on non-NOVA-4 foods")
    axes.flat[4].legend(loc="lower right", fontsize=8)

    # Panel 6: Removing ingredient text on NOVA 1/3 products -> shortcut to NOVA 2
    n13_rows = X_pdp[np.isin(ds.y_test[pdp_idx], [0, 2])]
    j_txt = name_to_idx["has_ingredients_text"]
    x_on, x_off = n13_rows.copy(), n13_rows.copy()
    x_on[:, j_txt] = 1.0
    x_off[:, j_txt] = 0.0
    txt_deltas = [
        float((lgb.predict_proba(x_off)[:, 1] - lgb.predict_proba(x_on)[:, 1]).mean()),
        float((xgb.predict_proba(sp.csr_matrix(x_off))[:, 1] - xgb.predict_proba(sp.csr_matrix(x_on))[:, 1]).mean()),
        float((cat.predict_proba(x_off)[:, 1] - cat.predict_proba(x_on)[:, 1]).mean()),
    ]
    bars = axes.flat[5].bar(
        np.arange(3),
        txt_deltas,
        color=[style.ACCENT, style.NOVA_COLORS[4], "#2a9d8f"],
        width=0.52,
    )
    for b, v in zip(bars, txt_deltas):
        axes.flat[5].text(b.get_x() + b.get_width() / 2, v + 0.012, f"+{v:.3f}", ha="center", fontsize=8.5, color=style.INK)
    axes.flat[5].set_xticks(np.arange(3), ["LightGBM", "XGBoost", "CatBoost"])
    axes.flat[5].set_ylim(0, max(max(txt_deltas) * 1.28, 0.2))
    axes.flat[5].grid(axis="x", visible=False)
    axes.flat[5].set_ylabel("Mean Δ P(NOVA 2)")
    axes.flat[5].set_title("Shortcut test: flipping has_ingredients_text 1 -> 0 on NOVA 1/3")

    fig.suptitle("How input perturbations shift predicted NOVA probabilities (n = 1,000 test sample)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "pdp_and_sensitivity")

    # Single-feature removal counterfactuals on 2,000 NOVA-4 products
    lgb_test_pred = lgb.predict(ds.X_test)
    n4_pool = np.where((ds.y_test == 3) & (lgb_test_pred == 3))[0]
    rng = np.random.default_rng(SEED)
    cf_idx = np.sort(rng.choice(n4_pool, min(2000, len(n4_pool)), replace=False))
    X_cf = ds.X_test[cf_idx].tolil()

    binary_mask = np.array([str(n).startswith(("add=", "ing=", "cat=", "fg=", "ana=", "proc_")) for n in ds.names])
    cand_rows, cand_cols = [], []
    active_counts = np.zeros(len(ds.names), dtype=int)
    for r_i in range(X_cf.shape[0]):
        cols = [c for c in X_cf.rows[r_i] if binary_mask[c]]
        for c in cols:
            active_counts[c] += 1
            cand_rows.append(r_i)
            cand_cols.append(c)

    # Build sparse perturbed matrix in one pass for vectorized LightGBM prediction
    X_cf_csr = ds.X_test[cf_idx].tocsr()
    markers = load_markers()
    batch_size = 5000
    flip_counts = np.zeros(len(ds.names), dtype=int)
    flip_to = {j: [] for j in range(len(ds.names))}

    for start in range(0, len(cand_rows), batch_size):
        end = min(start + batch_size, len(cand_rows))
        sub_r = np.array(cand_rows[start:end], dtype=int)
        sub_c = np.array(cand_cols[start:end], dtype=int)
        X_batch = X_cf_csr[sub_r].tolil()
        for k, col in enumerate(sub_c):
            X_batch[k, col] = 0.0
        preds = lgb.predict(X_batch.tocsr())
        flipped = np.where(preds != 3)[0]
        for k in flipped:
            col = int(sub_c[k])
            flip_counts[col] += 1
            flip_to[col].append(int(preds[k]) + 1)

    cf_rows = []
    for j in np.where(flip_counts > 0)[0]:
        fname = str(ds.names[j])
        cat_rel, mg = classify_feature_against_off_markers(fname, markers)
        dest_counts = pd.Series(flip_to[j]).value_counts()
        cf_rows.append(
            {
                "feature": fname,
                "group": str(ds.group_of[j]),
                "active_in_2k_nova4": int(active_counts[j]),
                "single_removal_flips": int(flip_counts[j]),
                "flip_rate": float(flip_counts[j] / max(active_counts[j], 1)),
                "top_destination_nova": int(dest_counts.index[0]),
                "off_relation": cat_rel,
                "off_marker_group": mg,
            }
        )
    cf_df = pd.DataFrame(cf_rows).sort_values("single_removal_flips", ascending=False).reset_index(drop=True)
    cf_df.to_csv(TABLES / "explain_counterfactuals.csv", index=False)

    top_cf = cf_df.head(15)
    if not top_cf.empty:
        fig, ax = plt.subplots(figsize=(8.6, 4.4))
        y = np.arange(len(top_cf))
        cols = [style.ACCENT if r == "exact_off_marker" else style.NOVA_COLORS[3] for r in top_cf["off_relation"]]
        ax.barh(y, top_cf["single_removal_flips"], color=cols, height=0.64)
        for i, (_, r) in enumerate(top_cf.iterrows()):
            ax.text(
                r["single_removal_flips"] + 1.5,
                i,
                f"{int(r['single_removal_flips'])} / {int(r['active_in_2k_nova4'])} ({r['flip_rate']:.0%} -> N{int(r['top_destination_nova'])})",
                va="center",
                fontsize=7.6,
                color=style.INK_2,
            )
        ax.set_yticks(y, top_cf["feature"], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, top_cf["single_removal_flips"].max() * 1.38)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Products flipped out of NOVA 4 when removing single feature alone (out of 2,000)")
        ax.set_title("Most pivotal single-feature counterfactuals (orange = exact OFF marker)")
        fig.tight_layout()
        save(fig, "pivotal_markers")

    return t_df, cf_df


def main():
    style.apply()
    ds = Dataset()
    lgb = joblib.load(MODELS / "lightgbm.joblib")
    xgb = joblib.load(MODELS / "xgboost.joblib")
    cat = joblib.load(MODELS / "catboost.joblib")
    rf = joblib.load(MODELS / "random_forest.joblib")

    sample_idx = stratified_indices(ds.y_test, 3000, seed=SEED)
    X_s = ds.X_test[sample_idx]

    print("Computing TreeSHAP for LightGBM, XGBoost, CatBoost on 3,000 test rows...", flush=True)
    sv_lgb = booster_shap("lightgbm", lgb, X_s)
    sv_xgb = booster_shap("xgboost", xgb, X_s)
    sv_cat = booster_shap("catboost", cat, X_s)

    imp_data = {
        "feature": [str(n) for n in ds.names],
        "group": [str(g) for g in ds.group_of],
        "lgbm_mean_abs": np.abs(sv_lgb).mean(axis=(0, 2)),
        "xgb_mean_abs": np.abs(sv_xgb).mean(axis=(0, 2)),
        "cat_mean_abs": np.abs(sv_cat).mean(axis=(0, 2)),
        "rf_impurity": rf.feature_importances_,
    }
    for mkey, sv in (("lgbm", sv_lgb), ("xgb", sv_xgb), ("cat", sv_cat)):
        for c in range(4):
            imp_data[f"{mkey}_nova{c + 1}"] = np.abs(sv[:, :, c]).mean(axis=0)
    imp_df = pd.DataFrame(imp_data)
    imp_df.to_csv(TABLES / "explain_shap_importance.csv", index=False)

    plot_lgbm_top20(imp_df)
    plot_lgbm_beeswarm(sv_lgb, X_s.toarray().astype(np.float32), ds.names, imp_df)
    agree_json = plot_model_agreement(imp_df)
    print("Model agreement:", json.dumps(agree_json["top20_jaccard"]), flush=True)

    print("Running impurity vs permutation importance (fold 0, n=5,000)...", flush=True)
    analyse_impurity_vs_permutation(ds, imp_df)

    print("Comparing group SHAP vs Task A Shapley ablation...", flush=True)
    gshap_df = analyse_group_shap_vs_ablation(imp_df)
    print(gshap_df[["model", "group", "share_overall"]].pivot(index="model", columns="group", values="share_overall").round(4))

    print("Analysing pruned Decision Tree vs OFF markers...", flush=True)
    dt_summary = analyse_tree_vs_rule(ds)
    print("DT top25 breakdown:", dt_summary["top25_breakdown"], flush=True)

    print("Running PDP/ICE + single-marker counterfactuals...", flush=True)
    _, cf_df = analyse_pdp_and_counterfactuals(ds, lgb, xgb, cat)
    print("Counterfactual flips found:", len(cf_df), "top 5:\n", cf_df.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
