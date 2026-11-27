"""Task C: Model efficiency frontier (macro-F1 vs compute and footprint).

Reads results/results_table.csv, computes Pareto-optimal sets on test macro-F1
against training seconds, inference latency (ms per 1k products), and
serialized size (MB), and writes results/tables/efficiency_pareto.csv and
results/figures/efficiency/pareto_frontier.png.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nova.analysis import style
from nova.config import FIGURES, RESULTS, TABLES

OUT = FIGURES / "efficiency"
OUT.mkdir(parents=True, exist_ok=True)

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


def pareto_mask(costs, scores):
    """Return boolean mask of points not dominated on (min cost, max score)."""
    costs = np.asarray(costs, dtype=float)
    scores = np.asarray(scores, dtype=float)
    keep = np.ones(len(costs), dtype=bool)
    for i in range(len(costs)):
        for j in range(len(costs)):
            if i == j:
                continue
            if costs[j] <= costs[i] and scores[j] >= scores[i] and (costs[j] < costs[i] or scores[j] > scores[i]):
                keep[i] = False
                break
    return keep


def main():
    style.apply()
    df = pd.read_csv(RESULTS / "results_table.csv")
    df = df[df["model"] != "majority"].copy().reset_index(drop=True)

    metrics = [
        ("train_seconds", "Training time (s, log scale)", "pareto_train"),
        ("infer_ms_per_1k", "Inference time (ms / 1,000 products, log scale)", "pareto_infer"),
        ("size_mb", "Serialized model size (MB, log scale)", "pareto_size"),
    ]
    for col, _, pcol in metrics:
        df[pcol] = pareto_mask(df[col], df["macro_f1"])
    df["pareto_any"] = df[["pareto_train", "pareto_infer", "pareto_size"]].any(axis=1)

    out_cols = ["model", "label", "macro_f1", "train_seconds", "infer_ms_per_1k", "size_mb",
                "pareto_train", "pareto_infer", "pareto_size", "pareto_any"]
    df[out_cols].to_csv(TABLES / "efficiency_pareto.csv", index=False)

    # Hand-tuned offsets per panel so all 9 model labels stay readable without overlap.
    offsets = {
        "train_seconds": {
            "lightgbm": (7, 4),
            "xgboost": (7, -7),
            "sklearn_gb": (-24, 7),
            "catboost": (-18, -13),
            "random_forest": (-36, -13),
            "decision_tree": (7, 3),
            "logreg": (7, 3),
            "pca_logreg": (-4, -12),
            "adaboost": (-20, 7),
        },
        "infer_ms_per_1k": {
            "lightgbm": (7, 4),
            "xgboost": (8, -6),
            "sklearn_gb": (-15, 7),
            "catboost": (-52, -9),
            "random_forest": (7, -9),
            "decision_tree": (7, 3),
            "logreg": (7, 3),
            "pca_logreg": (-6, -12),
            "adaboost": (-15, 7),
        },
        "size_mb": {
            "lightgbm": (-54, 4),
            "xgboost": (8, 5),
            "sklearn_gb": (8, -8),
            "catboost": (-52, -10),
            "random_forest": (-74, -5),
            "decision_tree": (7, 3),
            "logreg": (7, 3),
            "pca_logreg": (7, -5),
            "adaboost": (7, 4),
        },
    }

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=True)
    for ax, (col, xlabel, pcol) in zip(axes, metrics):
        pareto = df[df[pcol]].sort_values(col)
        other = df[~df[pcol]]

        ax.plot(pareto[col], pareto["macro_f1"], ls="--", lw=1.4, color=style.ACCENT, zorder=2, label="Pareto frontier")
        ax.scatter(other[col], other["macro_f1"], s=48, color=style.NOVA_COLORS[3], edgecolor="white", lw=0.7, zorder=3,
                   label="Dominated")
        ax.scatter(pareto[col], pareto["macro_f1"], s=72, marker="D", color=style.ACCENT, edgecolor="white", lw=0.8,
                   zorder=4, label="Pareto-optimal")

        for _, row in df.iterrows():
            dx, dy = offsets[col].get(row["model"], (6, 3))
            weight = "bold" if row[pcol] else "normal"
            ax.annotate(
                SHORT_LABEL[row["model"]],
                (row[col], row["macro_f1"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.8,
                fontweight=weight,
                color=style.INK if row[pcol] else style.INK_2,
            )
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylim(0.976, 1.0005)

    axes[0].set_ylabel("Test macro-F1")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle(
        "Model efficiency frontier across training time, inference latency, and size (Majority 0.1956 omitted)",
        x=0.01,
        ha="left",
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(OUT / "pareto_frontier.png")
    plt.close(fig)
    print(df[out_cols].to_string(index=False))


if __name__ == "__main__":
    main()
