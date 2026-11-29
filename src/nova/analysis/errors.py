"""Task E: Error analysis, label provenance, OOF label-noise flagging & live OFF audit.

Joins frozen test/train predictions with our OFF rule replica and product metadata
to distinguish genuine model errors from stale labels, taxonomy drift, and
single-marker boundaries. Outputs live in results/figures/errors/ and
results/tables/errors_*.

    python -m nova.analysis.errors
"""
import json
import time

import duckdb
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

from nova.analysis import style
from nova.config import CLEAN, DATA, FIGURES, MODELS, RESULTS, SEED, TABLES
from nova.features.build import as_list
from nova.models.data import PREDS, Dataset
from nova.models.evaluate import load_all

OUT_FIG = FIGURES / "errors"
OUT_FIG.mkdir(parents=True, exist_ok=True)
REPLICA_PATH = DATA / "replica.parquet"

MODEL_ORDER = [
    "lightgbm",
    "xgboost",
    "sklearn_gb",
    "catboost",
    "random_forest",
    "decision_tree",
    "logreg",
    "pca_logreg",
    "adaboost",
    "majority",
]
NON_MAJORITY = [m for m in MODEL_ORDER if m != "majority"]
SHORT_LABEL = {
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "sklearn_gb": "Sklearn GB",
    "catboost": "CatBoost",
    "random_forest": "Random Forest",
    "decision_tree": "Decision Tree",
    "logreg": "LogReg",
    "pca_logreg": "PCA+LogReg",
    "adaboost": "AdaBoost",
    "majority": "Majority",
}
FAM_MODELS = ["lightgbm", "random_forest", "decision_tree", "logreg"]


def save(fig, name):
    fig.savefig(OUT_FIG / f"{name}.png")
    plt.close(fig)


def load_test_preds():
    preds = {}
    for m in MODEL_ORDER:
        proba = np.load(PREDS / f"{m}_test.npy")
        preds[m] = proba.argmax(1) + 1  # 1..4
    return preds


def fetch_meta_for_codes(codes):
    """Fetch product metadata + rule replica aligned exactly to `codes`."""
    codes_df = pd.DataFrame({"idx": np.arange(len(codes)), "code": pd.Series(codes, dtype=str)})
    con = duckdb.connect()
    con.execute("SET memory_limit = '2000MB'; SET threads TO 4;")
    con.register("target_codes", codes_df)
    df = con.execute(
        f"""
        SELECT t.idx,
               t.code,
               c.product_name,
               c.ingredients_text,
               c.ingredients_n,
               c.additives_n,
               c.completeness,
               c.countries_tags,
               c.additives_tags,
               c.categories_tags,
               c.nova_group AS stored_nova,
               r.replica,
               r.replica_gated,
               r.abstain_reason,
               r.n_deciding_markers,
               r.deciding_sources,
               r.deciding_markers
        FROM target_codes t
        JOIN '{CLEAN}' c USING (code)
        JOIN '{REPLICA_PATH}' r USING (code)
        ORDER BY t.idx
        """
    ).df()
    assert len(df) == len(codes), f"Row mismatch: {len(df)} != {len(codes)}"
    assert np.array_equal(df["code"].to_numpy(str), np.asarray(codes, dtype=str))
    for col in ("product_name", "ingredients_text", "abstain_reason"):
        df[col] = df[col].fillna("").astype(str)
    for col in ("countries_tags", "additives_tags", "categories_tags", "deciding_sources", "deciding_markers"):
        df[col] = df[col].map(as_list)
    return df


def plot_confusion_grid(metrics_all):
    fig, axes = plt.subplots(2, 5, figsize=(15.5, 6.2), sharex=True, sharey=True)
    for ax, m in zip(axes.flat, MODEL_ORDER):
        info = metrics_all[m]
        cm = np.asarray(info["confusion"], dtype=int)
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
        norm = cm / row_sums
        ax.imshow(norm, cmap=style.SEQ_CMAP, vmin=0, vmax=1, aspect="equal")
        for i in range(4):
            for j in range(4):
                pct = 100.0 * norm[i, j]
                col = "white" if norm[i, j] > 0.52 else style.INK
                txt = f"{cm[i, j]:,}\n({pct:.1f}%)" if cm[i, j] > 0 else "0"
                ax.text(j, i, txt, ha="center", va="center", fontsize=6.4, color=col)
        ax.set_title(f"{SHORT_LABEL[m]} ({info['macro_f1']:.4f})", fontsize=9)
        ax.set_xticks(range(4), ["1", "2", "3", "4"])
        ax.set_yticks(range(4), ["1", "2", "3", "4"])
        ax.grid(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("True NOVA")
    for ax in axes[1, :]:
        ax.set_xlabel("Predicted NOVA")
    fig.suptitle("Test confusion matrices across all 10 benchmark models (row-normalised, n = 60,003)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "confusion_matrices")


def analyse_error_overlap(y_true, preds, meta):
    wrong_mat = np.column_stack([(preds[m] != y_true) for m in NON_MAJORITY])
    n_wrong = wrong_mat.sum(axis=1)
    rep_disagrees = (meta["replica"].to_numpy() != y_true)

    rows = []
    for k in range(1, len(NON_MAJORITY) + 1):
        mask = n_wrong == k
        n = int(mask.sum())
        n_rep = int((mask & rep_disagrees).sum())
        rows.append(
            {
                "n_models_wrong": k,
                "total_products": n,
                "replica_disagrees_label": n_rep,
                "replica_agrees_label": n - n_rep,
                "share_replica_disagrees": float(n_rep / n) if n else 0.0,
            }
        )
    ov_df = pd.DataFrame(rows)

    k_m = len(NON_MAJORITY)
    jacc = np.zeros((k_m, k_m), dtype=float)
    for i in range(k_m):
        for j in range(k_m):
            a, b = wrong_mat[:, i], wrong_mat[:, j]
            union = int((a | b).sum())
            jacc[i, j] = float((a & b).sum() / union) if union else 1.0
    jacc_df = pd.DataFrame(jacc, index=NON_MAJORITY, columns=NON_MAJORITY)
    ov_df.to_csv(TABLES / "errors_overlap.csv", index=False)
    jacc_df.round(4).to_csv(TABLES / "errors_jaccard_matrix.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3), gridspec_kw={"width_ratios": [1.05, 1.15]})
    ks = ov_df["n_models_wrong"].to_numpy()
    agree = ov_df["replica_agrees_label"].to_numpy()
    disagree = ov_df["replica_disagrees_label"].to_numpy()

    axes[0].bar(ks, disagree, color=style.ACCENT, label="Rule replica != stored label")
    axes[0].bar(ks, agree, bottom=disagree, color=style.NOVA_COLORS[3], label="Rule replica == stored label")
    for k, tot, d in zip(ks, ov_df["total_products"], disagree):
        pct = f" ({100 * d / tot:.0f}%)" if tot and d else ""
        axes[0].text(k, tot + 12, f"{tot}{pct}", ha="center", fontsize=7.5, color=style.INK_2)
    axes[0].set_xticks(ks)
    axes[0].set_xlabel("Number of models misclassifying product (out of 9)")
    axes[0].set_ylabel("Test products")
    axes[0].grid(axis="x", visible=False)
    axes[0].set_title("Error consensus & rule-replica disagreement")
    axes[0].legend(loc="upper right", fontsize=8)

    im = axes[1].imshow(jacc, cmap=style.SEQ_CMAP, vmin=0, vmax=1, aspect="equal")
    labels = [SHORT_LABEL[m] for m in NON_MAJORITY]
    axes[1].set_xticks(range(k_m), labels, rotation=30, ha="right", fontsize=8)
    axes[1].set_yticks(range(k_m), labels, fontsize=8)
    for i in range(k_m):
        for j in range(k_m):
            axes[1].text(j, i, f"{jacc[i, j]:.2f}", ha="center", va="center", fontsize=7,
                         color="white" if jacc[i, j] > 0.55 else style.INK)
    axes[1].grid(False)
    axes[1].set_title("Pairwise Jaccard overlap of test errors")
    fig.colorbar(im, ax=axes[1], fraction=0.035, pad=0.03)
    fig.tight_layout()
    save(fig, "error_overlap")
    return ov_df, jacc_df


def analyse_family_comparison(ds, y_true, preds, meta):
    models = ["lightgbm", "random_forest", "decision_tree", "logreg", "adaboost"]
    pairs = [(a, b) for a in (1, 2, 3, 4) for b in (1, 2, 3, 4) if a != b]
    rows = []
    for a, b in pairs:
        row = {"pair": f"{a}->{b}", "true": a, "pred": b}
        for m in models:
            row[m] = int(((y_true == a) & (preds[m] == b)).sum())
        rows.append(row)
    fam_df = pd.DataFrame(rows)
    fam_df.to_csv(TABLES / "errors_family_comparison.csv", index=False)

    # Why does LogReg fail where LightGBM succeeds? DenseBlock(400) drops 2,045 rare binary columns.
    logreg_pipe = joblib.load(MODELS / "logreg.joblib")
    kept_cols = set(logreg_pipe[0].columns_.tolist())
    kept_names = set(ds.names[logreg_pipe[0].columns_])
    outside_cols = np.array([j for j in range(ds.X_test.shape[1]) if j not in kept_cols], dtype=int)

    def _marker_to_feat(m):
        kind, tag = m.split("/", 1)
        pfx = {"additives": "add=", "ingredients": "ing=", "categories": "cat="}.get(kind)
        return f"{pfx}{tag}" if pfx else f"proc_{tag.removeprefix('en:')}"

    all_deciders_dropped = np.array(
        [
            bool(ms) and not any(_marker_to_feat(m) in kept_names for m in ms)
            for ms in meta["deciding_markers"]
        ],
        dtype=bool,
    )

    lgb_ok = preds["lightgbm"] == y_true
    lr_only = (preds["logreg"] != y_true) & lgb_ok
    dt_only = (preds["decision_tree"] != y_true) & lgb_ok

    n_dec = meta["n_deciding_markers"].to_numpy()
    rep_eq = meta["replica"].to_numpy() == y_true

    family_stats = {
        "logreg_total_errors": int((preds["logreg"] != y_true).sum()),
        "logreg_only_vs_lgbm": int(lr_only.sum()),
        "logreg_only_all_deciders_dropped_count": int((lr_only & all_deciders_dropped).sum()),
        "logreg_only_all_deciders_dropped_share": round(float((lr_only & all_deciders_dropped).sum() / max(lr_only.sum(), 1)), 4),
        "all_test_all_deciders_dropped_share": round(float(all_deciders_dropped.mean()), 4),
        "dt_total_errors": int((preds["decision_tree"] != y_true).sum()),
        "dt_only_vs_lgbm": int(dt_only.sum()),
        "dt_only_all_deciders_dropped_share": round(float((dt_only & all_deciders_dropped).sum() / max(dt_only.sum(), 1)), 4),
        "dt_only_single_marker_share": round(float((dt_only & rep_eq & (n_dec == 1)).sum() / max(dt_only.sum(), 1)), 4),
        "outside_denseblock_cols_count": int(len(outside_cols)),
    }

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2), gridspec_kw={"width_ratios": [1.5, 1.0]})
    x = np.arange(len(fam_df))
    w = 0.16
    palette = [style.NOVA_COLORS[4], style.NOVA_COLORS[3], style.NOVA_COLORS[2], style.ACCENT, "#6c757d"]
    for i, m in enumerate(models):
        axes[0].bar(x + (i - 2) * w, fam_df[m], width=w * 0.92, color=palette[i], label=SHORT_LABEL[m])
    axes[0].set_xticks(x, fam_df["pair"], rotation=30, ha="right", fontsize=8)
    axes[0].set_ylabel("Misclassified test products")
    axes[0].grid(axis="x", visible=False)
    axes[0].set_title("Error counts by (true -> predicted) pair across model families")
    axes[0].legend(loc="upper left", fontsize=8)

    cats = ["All test\nproducts", "LogReg errors\nwhere LGBM right", "DT errors\nwhere LGBM right"]
    dropped_shares = [
        float(all_deciders_dropped.mean()),
        float((lr_only & all_deciders_dropped).sum() / max(lr_only.sum(), 1)),
        float((dt_only & all_deciders_dropped).sum() / max(dt_only.sum(), 1)),
    ]
    bars = axes[1].bar(np.arange(len(cats)), dropped_shares, color=[style.NOVA_COLORS[2], style.ACCENT, style.NOVA_COLORS[4]],
                       width=0.55)
    for b, v in zip(bars, dropped_shares):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.1%}", ha="center", fontsize=8.5, color=style.INK)
    axes[1].set_xticks(np.arange(len(cats)), cats, fontsize=8.5)
    axes[1].set_ylim(0, 0.85)
    axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    axes[1].grid(axis="x", visible=False)
    axes[1].set_ylabel("Share whose deciding OFF markers are outside DenseBlock(400)")
    axes[1].set_title("Why LogReg fails where trees succeed")

    fig.tight_layout()
    save(fig, "family_comparison")
    return fam_df, family_stats


def analyse_characteristics(ds, y_true, preds, meta):
    ing_n = meta["ingredients_n"].to_numpy(dtype=float)
    has_text = meta["ingredients_text"].fillna("").str.len().to_numpy() > 0
    miss_col_idx = np.array([i for i, n in enumerate(ds.names) if n.startswith("missing_")])
    n_miss_nutr = np.asarray(ds.X_test[:, miss_col_idx].sum(axis=1)).ravel().astype(int)
    comp = meta["completeness"].to_numpy(dtype=float)

    ing_bin = np.where(
        ~has_text | np.isnan(ing_n) | (ing_n <= 0), "0 / missing",
        np.where(ing_n <= 3, "1-3",
                 np.where(ing_n <= 10, "4-10", np.where(ing_n <= 20, "11-20", "21+"))),
    )
    text_bin = np.where(has_text, "Has text", "No text")
    nutr_bin = np.where(
        n_miss_nutr == 0, "0 missing",
        np.where(n_miss_nutr <= 3, "1-3 missing", np.where(n_miss_nutr <= 7, "4-7 missing", "All 8 missing")),
    )
    comp_bin = np.where(
        np.isnan(comp) | (comp < 0.5), "<0.50",
        np.where(comp < 0.75, "0.50-0.75", np.where(comp < 0.90, "0.75-0.90", ">=0.90")),
    )

    def primary_country(tags):
        for t in tags:
            if t != "en:world":
                return str(t)
        return "unknown"

    countries_ser = meta["countries_tags"].map(primary_country)
    top8 = countries_ser.value_counts().head(8).index.tolist()
    ctry_bin = np.where(countries_ser.isin(top8), countries_ser.str.removeprefix("en:"), "other")

    panels = [
        ("ingredient_count", ing_bin, ["0 / missing", "1-3", "4-10", "11-20", "21+"], "Ingredient count"),
        ("has_ingredients_text", text_bin, ["Has text", "No text"], "Ingredient text present"),
        ("missing_nutrients", nutr_bin, ["0 missing", "1-3 missing", "4-7 missing", "All 8 missing"], "Missing nutrients"),
        ("completeness", comp_bin, ["<0.50", "0.50-0.75", "0.75-0.90", ">=0.90"], "OFF completeness"),
        ("country", ctry_bin, [c.removeprefix("en:") for c in top8] + ["other"], "Primary country"),
    ]

    all_rows = []
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 7.2))
    palette = {
        "lightgbm": style.ACCENT,
        "random_forest": style.NOVA_COLORS[4],
        "decision_tree": style.NOVA_COLORS[3],
        "logreg": style.NOVA_COLORS[2],
    }

    for ax, (dim, arr, cats, title) in zip(axes.flat, panels):
        x = np.arange(len(cats))
        w = 0.19
        counts = [int((arr == c).sum()) for c in cats]
        for i, m in enumerate(FAM_MODELS):
            rates = []
            for c, n in zip(cats, counts):
                mask = arr == c
                err = float((preds[m][mask] != y_true[mask]).mean()) if n else 0.0
                rates.append(err * 100.0)
                all_rows.append({"dimension": dim, "bucket": c, "n_products": n, "model": m, "error_rate_pct": err * 100.0})
            ax.bar(x + (i - 1.5) * w, rates, width=w * 0.92, color=palette[m], label=SHORT_LABEL[m])
        ctry_abbr = {
            "united-states": "US",
            "united-kingdom": "UK",
            "switzerland": "CH",
            "netherlands": "NL",
            "germany": "DE",
            "france": "FR",
            "spain": "ES",
            "italy": "IT",
            "belgium": "BE",
        }
        if dim == "country":
            xlabels = [f"{ctry_abbr.get(c, c)}\n({n:,})" for c, n in zip(cats, counts)]
            ax.set_xticks(x, xlabels, rotation=28, ha="right", fontsize=7.0)
        else:
            xlabels = [f"{c}\n({n:,})" for c, n in zip(cats, counts)]
            ax.set_xticks(x, xlabels, fontsize=7.2)
        ax.set_ylabel("Test error rate (%)")
        ax.grid(axis="x", visible=False)
        ax.set_title(title)

    axes.flat[-1].axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles, labels, loc="center", fontsize=10, title="Model family")
    fig.suptitle("Test error rate by product characteristics (bucket counts in parentheses)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "error_by_characteristics")

    char_df = pd.DataFrame(all_rows)
    char_df.to_csv(TABLES / "errors_by_characteristics.csv", index=False)
    return char_df


def analyse_provenance(y_true, preds, meta):
    rep = meta["replica"].to_numpy()
    gated = meta["replica_gated"].to_numpy()
    n_dec = meta["n_deciding_markers"].to_numpy()

    rows = []
    for m in NON_MAJORITY:
        p = preds[m]
        err = p != y_true
        n_err = int(err.sum())
        agrees_rep = err & (p == rep)
        abstains = err & (~agrees_rep) & (gated == 0)
        single_mk = err & (~agrees_rep) & (~abstains) & (rep == y_true) & (n_dec == 1)
        genuine = err & (~agrees_rep) & (~abstains) & (~single_mk)
        assert agrees_rep.sum() + abstains.sum() + single_mk.sum() + genuine.sum() == n_err
        rows.append(
            {
                "model": m,
                "label": SHORT_LABEL[m],
                "total_errors": n_err,
                "model_agrees_with_replica": int(agrees_rep.sum()),
                "replica_abstains": int(abstains.sum()),
                "single_marker_boundary": int(single_mk.sum()),
                "genuine_model_error": int(genuine.sum()),
                "share_agrees_with_replica": float(agrees_rep.sum() / n_err),
                "share_label_artefact_or_boundary": float((agrees_rep.sum() + abstains.sum() + single_mk.sum()) / n_err),
            }
        )
    prov_df = pd.DataFrame(rows)
    prov_df.to_csv(TABLES / "errors_provenance.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.6, 4.1))
    y = np.arange(len(prov_df))
    tot = prov_df["total_errors"].to_numpy()
    cats = [
        ("model_agrees_with_replica", "Model == Rule replica != label (stale/drift)", style.ACCENT),
        ("replica_abstains", "OFF rule replica abstains (quality gate)", style.NOVA_COLORS[1]),
        ("single_marker_boundary", "Single-marker NOVA boundary", style.NOVA_COLORS[2]),
        ("genuine_model_error", "Genuine model error", style.NOVA_COLORS[4]),
    ]
    left = np.zeros(len(prov_df))
    for col, lbl, color in cats:
        vals = prov_df[col].to_numpy() / tot
        ax.barh(y, vals, left=left, color=color, height=0.62, label=lbl, edgecolor="white", lw=0.7)
        left += vals
    for i, n in enumerate(tot):
        ax.text(1.01, i, f"{n:,} errs", va="center", fontsize=8, color=style.INK_2)
    ax.set_yticks(y, prov_df["label"])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.14)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="y", visible=False)
    ax.set_title("Provenance of test misclassifications across all 9 non-majority models")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.11), ncol=2, fontsize=8)
    fig.tight_layout()
    save(fig, "label_provenance")
    return prov_df


def analyse_oof_label_noise(ds):
    lgb = np.load(PREDS / "lightgbm_oof.npy")
    xgb = np.load(PREDS / "xgboost_oof.npy")
    cat = np.load(PREDS / "catboost_oof.npy")
    ens = (lgb + xgb + cat) / 3.0

    y0 = ds.y_train  # 0..3
    thresholds = np.array([float(ens[y0 == c, c].mean()) for c in range(4)])
    pred0 = ens.argmax(1)
    conf = ens.max(1)
    agree_cnt = (
        (lgb.argmax(1) == pred0).astype(int)
        + (xgb.argmax(1) == pred0).astype(int)
        + (cat.argmax(1) == pred0).astype(int)
    )
    strict_mask = (pred0 != y0) & (conf >= thresholds[pred0])
    broad_mask = (pred0 != y0) & ((conf >= 0.80) | strict_mask)
    broad_idx = np.where(broad_mask)[0]

    codes_flagged = ds.code_train[broad_idx]
    meta_broad = fetch_meta_for_codes(codes_flagged)
    meta_broad["stored_nova"] = y0[broad_idx] + 1
    meta_broad["ens_pred"] = pred0[broad_idx] + 1
    meta_broad["ens_conf"] = conf[broad_idx]
    meta_broad["n_boosters_agree"] = agree_cnt[broad_idx]
    meta_broad["replica_matches_ens"] = meta_broad["replica"] == meta_broad["ens_pred"]
    meta_broad["passes_self_conf_thr"] = strict_mask[broad_idx]
    meta_broad["fold"] = ds.fold[broad_idx]
    meta_broad = meta_broad.sort_values("ens_conf", ascending=False).reset_index(drop=True)

    save_cols = [
        "code", "product_name", "stored_nova", "ens_pred", "ens_conf", "passes_self_conf_thr",
        "n_boosters_agree", "replica", "replica_gated", "replica_matches_ens", "n_deciding_markers",
        "abstain_reason", "deciding_markers", "ingredients_text", "fold",
    ]
    meta_broad[save_cols].head(2000).to_csv(TABLES / "errors_flagged_oof.csv", index=False)
    meta_flag = meta_broad[meta_broad["passes_self_conf_thr"]].copy()

    # Off-diagonal matrix of strict flagged counts and replica-agreement rate
    cj = np.zeros((4, 4), dtype=int)
    cj_rep = np.zeros((4, 4), dtype=int)
    for _, r in meta_flag.iterrows():
        i, j = int(r["stored_nova"]) - 1, int(r["ens_pred"]) - 1
        cj[i, j] += 1
        if r["replica_matches_ens"]:
            cj_rep[i, j] += 1

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3), gridspec_kw={"width_ratios": [1.1, 1.0]})
    im = axes[0].imshow(cj, cmap=style.SEQ_CMAP, aspect="equal")
    axes[0].set_xticks(range(4), ["Pred 1", "Pred 2", "Pred 3", "Pred 4"])
    axes[0].set_yticks(range(4), ["Label 1", "Label 2", "Label 3", "Label 4"])
    vmax = cj.max() if cj.max() else 1
    for i in range(4):
        for j in range(4):
            if i == j:
                axes[0].text(j, i, "-", ha="center", va="center", color=style.INK_2)
                continue
            c = cj[i, j]
            rep_pct = 100.0 * cj_rep[i, j] / c if c else 0.0
            col = "white" if c > 0.55 * vmax else style.INK
            axes[0].text(j, i, f"{c}\n({rep_pct:.0f}% rep)", ha="center", va="center", fontsize=7.8, color=col)
    axes[0].grid(False)
    axes[0].set_title(f"Confident-learning OOF flags (n = {len(meta_flag):,} / {len(y0):,})")
    fig.colorbar(im, ax=axes[0], fraction=0.035, pad=0.03)

    by_rep = meta_flag.groupby("n_boosters_agree")["replica_matches_ens"].agg(
        total="count", rep_match="sum"
    ).reindex([3, 2, 1], fill_value=0)
    by_rep["rep_other"] = by_rep["total"] - by_rep["rep_match"]
    x = np.arange(len(by_rep))
    axes[1].bar(x, by_rep["rep_match"], color=style.ACCENT, width=0.55, label="Replica agrees with ensemble")
    axes[1].bar(x, by_rep["rep_other"], bottom=by_rep["rep_match"], color=style.NOVA_COLORS[3], width=0.55,
                label="Replica disagrees / abstains")
    top_y = max(int(by_rep["total"].max()), 10)
    for idx_b, (tot, rm) in enumerate(zip(by_rep["total"], by_rep["rep_match"])):
        pct = 100.0 * rm / tot if tot else 0.0
        axes[1].text(idx_b, tot + top_y * 0.03, f"{tot} ({pct:.0f}% rep)", ha="center", fontsize=8, color=style.INK)
    axes[1].set_ylim(0, top_y * 1.18)
    axes[1].set_xticks(x, [f"{k}/3 boosters" for k in by_rep.index])
    axes[1].set_ylabel("Flagged train products")
    axes[1].grid(axis="x", visible=False)
    axes[1].set_title("Booster consensus among flagged OOF products")
    axes[1].legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    save(fig, "label_noise_oof")

    oof_stats = {
        "train_rows": int(len(y0)),
        "per_class_thresholds_nova1_to_4": [round(float(t), 5) for t in thresholds],
        "total_oof_errors_raw": int((pred0 != y0).sum()),
        "total_oof_flagged": int(len(meta_flag)),
        "total_oof_conf_ge_090": int(((pred0 != y0) & (conf >= 0.90)).sum()),
        "total_oof_conf_ge_080": int(len(meta_broad)),
        "flagged_share_of_train": round(float(len(meta_flag) / len(y0)), 5),
        "flagged_replica_agrees_with_ensemble": int(meta_flag["replica_matches_ens"].sum()),
        "flagged_share_replica_agrees": round(float(meta_flag["replica_matches_ens"].mean()), 4),
        "flagged_by_stored_nova": meta_flag["stored_nova"].value_counts().sort_index().to_dict(),
        "flagged_by_predicted_nova": meta_flag["ens_pred"].value_counts().sort_index().to_dict(),
    }
    return meta_flag, oof_stats


def query_off_live(code, session=None):
    url = (
        f"https://world.openfoodfacts.org/api/v2/product/{code}.json"
        "?fields=code,product_name,nova_group,nova_groups_tags,ingredients_text,additives_tags,categories_tags,last_modified_t"
    )
    client = session or requests
    last_err = ""
    for attempt in range(3):
        try:
            r = client.get(url, headers={"User-Agent": "NOVA-ML-Project-Audit/1.0"}, timeout=15)
            if r.status_code == 404:
                return {"http_status": 404, "api_status": 0, "live_nova": None, "live_name": ""}
            if r.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(1.5 * (attempt + 1))
                continue
            r.raise_for_status()
            js = r.json()
            if js.get("status") == 0 or "product" not in js:
                return {"http_status": r.status_code, "api_status": 0, "live_nova": None, "live_name": ""}
            p = js["product"]
            nova = p.get("nova_group")
            try:
                nova = int(nova) if nova is not None else None
            except (TypeError, ValueError):
                nova = None
            return {
                "http_status": r.status_code,
                "api_status": 1,
                "live_nova": nova,
                "live_name": str(p.get("product_name") or "")[:80],
                "live_last_modified_t": p.get("last_modified_t"),
            }
        except Exception as exc:
            last_err = str(exc)[:60]
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
    return {"http_status": -1, "api_status": -1, "live_nova": None, "live_name": last_err}


def run_live_audit(meta_flag, y_test, lgb_pred_test, test_meta):
    rng = np.random.default_rng(SEED)

    # 35 OOF-flagged stratified across error pairs + 15 LightGBM test errors
    picked_parts = []
    for _, grp in meta_flag.groupby(["stored_nova", "ens_pred"]):
        picked_parts.append(grp.head(4))
    strat = pd.concat(picked_parts, ignore_index=True).drop_duplicates("code")
    if len(strat) < 35:
        rest = meta_flag[~meta_flag["code"].isin(strat["code"])].head(35 - len(strat))
        strat = pd.concat([strat, rest], ignore_index=True)
    oof_sample = strat.sort_values("ens_conf", ascending=False).head(35).copy()
    oof_sample["split"] = "train_oof"
    oof_sample["model_pred"] = oof_sample["ens_pred"]

    # 15 LightGBM test errors
    err_mask = lgb_pred_test != y_test
    lgb_proba = np.load(PREDS / "lightgbm_test.npy")
    test_err = test_meta[err_mask].copy()
    test_err["model_pred"] = lgb_pred_test[err_mask]
    test_err["ens_conf"] = lgb_proba[err_mask].max(1)
    test_err["replica_matches_ens"] = test_err["replica"] == test_err["model_pred"]
    test_err = test_err.sort_values("ens_conf", ascending=False)
    idx_pick = rng.choice(len(test_err), min(15, len(test_err)), replace=False)
    test_sample = test_err.iloc[idx_pick].copy()
    test_sample["split"] = "test_lgbm"

    combined = pd.concat(
        [
            oof_sample[["code", "split", "product_name", "stored_nova", "model_pred", "ens_conf",
                        "replica", "replica_gated", "deciding_markers", "ingredients_text"]],
            test_sample[["code", "split", "product_name", "stored_nova", "model_pred", "ens_conf",
                         "replica", "replica_gated", "deciding_markers", "ingredients_text"]],
        ],
        ignore_index=True,
    )

    session = requests.Session()
    audit_rows = []
    for _, r in combined.iterrows():
        live = query_off_live(r["code"], session=session)
        time.sleep(0.55)
        ln = live["live_nova"]
        stored = int(r["stored_nova"])
        pred = int(r["model_pred"])
        rep = int(r["replica"])

        if live["api_status"] == -1:
            verdict = "http_error"
        elif live["api_status"] == 0 or ln is None:
            verdict = "live_off_withheld_or_missing"
        elif ln == pred:
            verdict = "live_off_matches_model"
        elif ln == stored and rep == pred:
            verdict = "live_off_still_old_but_replica_matches_model"
        elif ln == stored:
            verdict = "confirmed_model_error"
        else:
            verdict = "live_off_other_nova"

        audit_rows.append(
            {
                "code": r["code"],
                "split": r["split"],
                "product_name": str(r["product_name"] or live["live_name"] or "")[:70],
                "stored_nova": stored,
                "model_pred": pred,
                "model_conf": round(float(r["ens_conf"]), 4),
                "replica": rep,
                "live_nova": ln,
                "http_status": live["http_status"],
                "verdict": verdict,
                "ingredients_snippet": str(r["ingredients_text"] or "")[:120],
            }
        )

    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(TABLES / "errors_off_live_audit.csv", index=False)

    counts = audit_df["verdict"].value_counts()
    labels_order = [
        "live_off_matches_model",
        "live_off_withheld_or_missing",
        "live_off_still_old_but_replica_matches_model",
        "confirmed_model_error",
        "live_off_other_nova",
        "http_error",
    ]
    present = [lbl for lbl in labels_order if counts.get(lbl, 0) > 0]
    vals = [int(counts[lbl]) for lbl in present]
    pretty = {
        "live_off_matches_model": "Live OFF now matches model\n(stale label fixed)",
        "live_off_withheld_or_missing": "Live OFF now abstains /\nproduct removed",
        "live_off_still_old_but_replica_matches_model": "Live OFF still old;\nrule replica == model",
        "confirmed_model_error": "Live OFF & replica support\nstored label (model error)",
        "live_off_other_nova": "Live OFF changed to\nother NOVA",
        "http_error": "HTTP / timeout error",
    }
    colors = {
        "live_off_matches_model": style.ACCENT,
        "live_off_withheld_or_missing": style.NOVA_COLORS[2],
        "live_off_still_old_but_replica_matches_model": style.NOVA_COLORS[3],
        "confirmed_model_error": style.NOVA_COLORS[4],
        "live_off_other_nova": style.NOVA_COLORS[1],
        "http_error": "#8d99ae",
    }

    fig, ax = plt.subplots(figsize=(7.8, 3.5))
    y = np.arange(len(present))
    ax.barh(y, vals, color=[colors[p] for p in present], height=0.58)
    for i, v in enumerate(vals):
        ax.text(v + 0.5, i, f"{v} ({100 * v / len(audit_df):.0f}%)", va="center", fontsize=8.5, color=style.INK)
    ax.set_yticks(y, [pretty[p] for p in present])
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.25 if vals else 10)
    ax.set_xlabel(f"Audited products (n = {len(audit_df)})")
    ax.grid(axis="y", visible=False)
    ax.set_title("Live Open Food Facts verification of flagged training & test disagreements")
    fig.tight_layout()
    save(fig, "off_live_audit")
    return audit_df


def build_case_studies(y_test, preds, test_meta):
    lgb_proba = np.load(PREDS / "lightgbm_test.npy")
    df = test_meta.copy()
    df["lgbm_pred"] = preds["lightgbm"]
    df["dt_pred"] = preds["decision_tree"]
    df["logreg_pred"] = preds["logreg"]
    df["lgbm_conf"] = lgb_proba.max(1)
    df["stored_nova"] = y_test

    targets = [
        (2, 3, "NOVA 2 stored, LightGBM predicts 3"),
        (3, 2, "NOVA 3 stored, LightGBM predicts 2"),
        (3, 1, "NOVA 3 stored, LightGBM predicts 1"),
        (3, 4, "NOVA 3 stored, LightGBM predicts 4"),
        (4, 3, "NOVA 4 stored, LightGBM predicts 3"),
    ]
    rows = []
    session = requests.Session()
    for true_g, pred_g, note in targets:
        sub = df[(df["stored_nova"] == true_g) & (df["lgbm_pred"] == pred_g)].copy()
        if sub.empty:
            continue
        sub["has_name"] = sub["product_name"].fillna("").str.len() > 0
        sub = sub.sort_values(["has_name", "lgbm_conf"], ascending=[False, False])
        r = sub.iloc[0]
        live = query_off_live(r["code"], session=session)
        time.sleep(0.55)
        rows.append(
            {
                "case_type": note,
                "barcode": r["code"],
                "product_name": str(r["product_name"] or live["live_name"] or "")[:70],
                "stored_nova": int(r["stored_nova"]),
                "lgbm_pred": int(r["lgbm_pred"]),
                "lgbm_conf": round(float(r["lgbm_conf"]), 4),
                "dt_pred": int(r["dt_pred"]),
                "logreg_pred": int(r["logreg_pred"]),
                "replica_ungated": int(r["replica"]),
                "replica_gated": int(r["replica_gated"]),
                "abstain_reason": str(r["abstain_reason"] or ""),
                "deciding_markers": ", ".join(r["deciding_markers"]),
                "ingredients_text_snippet": str(r["ingredients_text"] or "")[:140],
                "live_off_nova": live["live_nova"],
            }
        )
    cs_df = pd.DataFrame(rows)
    cs_df.to_csv(TABLES / "errors_case_studies.csv", index=False)
    return cs_df


def main():
    style.apply()
    ds = Dataset()
    y_test = ds.y_test + 1
    metrics_all = load_all()
    preds = load_test_preds()
    test_meta = fetch_meta_for_codes(ds.code_test)

    plot_confusion_grid(metrics_all)
    ov_df, _ = analyse_error_overlap(y_test, preds, test_meta)
    _, fam_stats = analyse_family_comparison(ds, y_test, preds, test_meta)
    analyse_characteristics(ds, y_test, preds, test_meta)
    prov_df = analyse_provenance(y_test, preds, test_meta)
    meta_flag, oof_stats = analyse_oof_label_noise(ds)
    audit_df = run_live_audit(meta_flag, y_test, preds["lightgbm"], test_meta)
    cs_df = build_case_studies(y_test, preds, test_meta)

    lgb_prov = prov_df[prov_df["model"] == "lightgbm"].iloc[0].to_dict()
    summary = {
        "test_rows": int(len(y_test)),
        "lightgbm_test_errors": int((preds["lightgbm"] != y_test).sum()),
        "any_of_9_models_wrong": int(ov_df["total_products"].sum()),
        "all_9_models_wrong": int(ov_df.loc[ov_df["n_models_wrong"] == len(NON_MAJORITY), "total_products"].sum()),
        "all_9_wrong_replica_disagrees": int(
            ov_df.loc[ov_df["n_models_wrong"] == len(NON_MAJORITY), "replica_disagrees_label"].sum()
        ),
        "lightgbm_provenance": lgb_prov,
        "family_comparison": fam_stats,
        "oof_label_noise": oof_stats,
        "live_off_audit_counts": audit_df["verdict"].value_counts().to_dict(),
        "live_off_audit_total": int(len(audit_df)),
        "case_studies_count": int(len(cs_df)),
    }
    (TABLES / "errors_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
