"""Visualise Task A ablation outputs (Shapley attribution + cross-model ladder).

Reads results/tables/ablation_subsets.csv, ablation_shapley.json, and
ablation_ladder.csv and writes figures to results/figures/ablation/ plus the
leave-one-out summary table results/tables/ablation_loo_drops.csv.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nova.analysis import style
from nova.config import FIGURES, TABLES

OUT = FIGURES / "ablation"
OUT.mkdir(parents=True, exist_ok=True)

GROUP_LABELS = {
    "N": "Nutrition (N)",
    "A": "Additives (A)",
    "I": "Ingredients (I)",
    "C": "Category (C)",
    "M": "Metadata (M)",
}
GROUP_COLORS = {
    "I": style.NOVA_COLORS[4],
    "A": style.ACCENT,
    "C": style.NOVA_COLORS[3],
    "N": style.NOVA_COLORS[2],
    "M": style.NOVA_COLORS[1],
}
MODEL_LABELS = {
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "catboost": "CatBoost",
    "sklearn_gb": "Sklearn GB",
    "random_forest": "Random Forest",
    "decision_tree": "Decision Tree",
    "logreg": "LogReg (dense)",
    "adaboost": "AdaBoost",
}
LADDER_ORDER = ["N", "A", "I", "C", "M", "NA", "NAI", "NAIC", "NAICM", "AICM", "NICM", "NACM", "NAIM"]
CUM_ORDER = ["N", "NA", "NAI", "NAIC", "NAICM"]
LOO_MAP = [("N", "AICM"), ("A", "NICM"), ("I", "NACM"), ("C", "NAIM"), ("M", "NAIC")]


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def plot_shapley_overall(shapley_data, subsets_df):
    macro = shapley_data["macro_f1"]
    order = sorted(macro.keys(), key=lambda g: macro[g]["mean"], reverse=True)
    means = np.array([macro[g]["mean"] for g in order])
    stds = np.array([macro[g]["std"] for g in order])
    total = means.sum()

    full_mean = subsets_df.loc[subsets_df["subset"] == "NAICM", "macro_f1"].mean()
    empty_mean = subsets_df.loc[subsets_df["subset"] == "", "macro_f1"].mean()

    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    y = np.arange(len(order))
    colors = [GROUP_COLORS[g] for g in order]
    ax.barh(y, means, xerr=stds, color=colors, height=0.6, capsize=3, error_kw={"ecolor": style.INK_2, "lw": 1.1})
    for i, (m, s) in enumerate(zip(means, stds)):
        pct = 100.0 * m / total if total > 0 else 0.0
        ax.text(m + s + 0.008, i, f"+{m:.4f} ({pct:.1f}%)", va="center", fontsize=8.5, color=style.INK)
    ax.set_yticks(y, [GROUP_LABELS[g] for g in order])
    ax.invert_yaxis()
    ax.set_xlim(0, max(means + stds) * 1.28)
    ax.set_xlabel("Exact Shapley contribution to validation macro-F1 (fold 0, 3 seeds)")
    ax.grid(axis="y", visible=False)
    ax.set_title(
        f"Information-group Shapley attribution (sum = +{total:.4f}; full {full_mean:.4f} vs baseline {empty_mean:.4f})"
    )
    fig.tight_layout()
    save(fig, "shapley_macro_f1")


def plot_shapley_by_class(shapley_data):
    groups = ["I", "A", "C", "N", "M"]
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.2), sharex=True, sharey=True)
    x = np.arange(len(groups))
    for idx, ax in enumerate(axes.flat, start=1):
        d = shapley_data[f"f1_nova{idx}"]
        means = np.array([d[g]["mean"] for g in groups])
        stds = np.array([d[g]["std"] for g in groups])
        bars = ax.bar(
            x,
            means,
            yerr=stds,
            color=[GROUP_COLORS[g] for g in groups],
            width=0.62,
            capsize=2.5,
            error_kw={"ecolor": style.INK_2, "lw": 1},
        )
        for b, m, s in zip(bars, means, stds):
            ax.text(
                b.get_x() + b.get_width() / 2,
                max(m, 0) + s + 0.012,
                f"{m:.3f}",
                ha="center",
                fontsize=7.5,
                color=style.INK_2,
            )
        ax.axhline(0, color=style.INK_2, lw=0.7)
        ax.set_title(f"NOVA {idx} F1 Shapley values")
        ax.set_xticks(x, groups)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(-0.03, 0.50)
    axes[0, 0].set_ylabel("Shapley F1 gain")
    axes[1, 0].set_ylabel("Shapley F1 gain")
    fig.suptitle("Per-class Shapley attribution across the 5 information groups", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "shapley_by_class")


def plot_ladder_heatmap(ladder_df):
    piv = ladder_df.pivot(index="model", columns="subset", values="macro_f1")
    cols = [c for c in LADDER_ORDER if c in piv.columns]
    piv = piv[cols]
    if "NAICM" in piv.columns:
        piv = piv.sort_values("NAICM", ascending=False)

    vals = piv.to_numpy()
    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    im = ax.imshow(vals, cmap=style.SEQ_CMAP, vmin=0.45, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(cols)), cols, rotation=25, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(piv)), [MODEL_LABELS.get(m, m) for m in piv.index], fontsize=9)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            if np.isnan(v):
                txt, col = "-", style.INK_2
            else:
                txt = f"{v:.3f}"
                col = "white" if v >= 0.80 else style.INK
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.5, color=col)
    for split_x in (4.5, 8.5):
        ax.axvline(split_x, color="white", lw=2.2)
    ax.grid(False)
    ax.set_title("Cross-model ablation ladder (validation macro-F1 on fold 0): Single | Cumulative | Leave-One-Out")
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02, label="Macro-F1")
    fig.tight_layout()
    save(fig, "ladder_heatmap")


def plot_cumulative_curve(ladder_df):
    piv = ladder_df.pivot(index="model", columns="subset", values="macro_f1")
    cols = [c for c in CUM_ORDER if c in piv.columns]
    piv = piv[cols]
    if "NAICM" in piv.columns:
        piv = piv.sort_values("NAICM", ascending=False)

    palette = [
        style.ACCENT,
        style.NOVA_COLORS[4],
        style.NOVA_COLORS[3],
        style.NOVA_COLORS[2],
        "#2a9d8f",
        "#6c757d",
        "#b56576",
        "#8d99ae",
    ]
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    x = np.arange(len(cols))
    for i, (m, row) in enumerate(piv.iterrows()):
        is_top = m == "lightgbm"
        ax.plot(
            x,
            row.to_numpy(),
            marker="o",
            ms=6 if is_top else 4.5,
            lw=2.6 if is_top else 1.5,
            color=palette[i % len(palette)],
            label=MODEL_LABELS.get(m, m),
            zorder=5 if is_top else 3,
        )
    ax.set_xticks(x, ["N\n(Nutrition)", "+A\n(Additives)", "+I\n(Ingredients)", "+C\n(Category)", "+M\n(Metadata)"])
    ax.set_ylabel("Validation macro-F1 (fold 0)")
    ax.set_ylim(0.41, 1.02)
    ax.grid(axis="x", visible=False)
    ax.set_title("Cumulative feature recovery across all 8 benchmark models")
    ax.legend(loc="lower right", fontsize=8, ncol=2)
    fig.tight_layout()
    save(fig, "cumulative_curve")


def plot_leave_one_out(ladder_df):
    piv = ladder_df.pivot(index="model", columns="subset", values="macro_f1")
    if "NAICM" in piv.columns:
        piv = piv.sort_values("NAICM", ascending=False)

    rows = []
    for model, row in piv.iterrows():
        full = row.get("NAICM", np.nan)
        for g, loo_subset in LOO_MAP:
            loo_val = row.get(loo_subset, np.nan)
            drop = full - loo_val
            rows.append(
                {
                    "model": model,
                    "label": MODEL_LABELS.get(model, model),
                    "dropped_group": g,
                    "group_name": GROUP_LABELS[g],
                    "full_f1": float(full),
                    "loo_f1": float(loo_val),
                    "f1_drop": float(drop),
                }
            )
    loo_df = pd.DataFrame(rows)
    loo_df.to_csv(TABLES / "ablation_loo_drops.csv", index=False)

    models = list(piv.index)
    groups = [g for g, _ in LOO_MAP]
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    x = np.arange(len(groups))
    w = 0.8 / max(len(models), 1)
    palette = [
        style.ACCENT,
        style.NOVA_COLORS[4],
        style.NOVA_COLORS[3],
        style.NOVA_COLORS[2],
        "#2a9d8f",
        "#6c757d",
        "#b56576",
        "#8d99ae",
    ]
    for i, m in enumerate(models):
        sub = loo_df[loo_df["model"] == m].set_index("dropped_group").reindex(groups)
        offset = (i - (len(models) - 1) / 2) * w
        ax.bar(
            x + offset,
            sub["f1_drop"].to_numpy(),
            width=w * 0.92,
            color=palette[i % len(palette)],
            label=MODEL_LABELS.get(m, m),
        )
    ax.axhline(0, color=style.INK_2, lw=0.8)
    ax.set_xticks(x, [f"Drop {g}\n({GROUP_LABELS[g].split()[0]})" for g in groups])
    ax.set_ylabel("Macro-F1 drop (NAICM minus LOO)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Leave-one-out macro-F1 drop by information group across models")
    ax.legend(loc="upper right", fontsize=7.5, ncol=2)
    fig.tight_layout()
    save(fig, "leave_one_out_drop")
    return loo_df


def main():
    style.apply()
    subsets_df = pd.read_csv(TABLES / "ablation_subsets.csv", keep_default_na=False)
    shapley_data = json.loads((TABLES / "ablation_shapley.json").read_text())
    ladder_df = pd.read_csv(TABLES / "ablation_ladder.csv", keep_default_na=False)

    plot_shapley_overall(shapley_data, subsets_df)
    plot_shapley_by_class(shapley_data)
    plot_ladder_heatmap(ladder_df)
    plot_cumulative_curve(ladder_df)
    loo_df = plot_leave_one_out(ladder_df)
    print("Saved ablation figures to", OUT)
    print(loo_df.pivot(index="model", columns="dropped_group", values="f1_drop").round(4).to_string())


if __name__ == "__main__":
    main()
