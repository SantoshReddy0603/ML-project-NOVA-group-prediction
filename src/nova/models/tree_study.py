"""Decision tree: depth and pruning chosen from cross-validation curves.

All curves use 3 of the 5 inner group folds on a 100k stratified subsample.

Stage 1  depth curve: CV macro-F1 (and train macro-F1, to show the overfitting gap)
         for max_depth on a grid, at min_samples_leaf in {1, 5, 20}.
Stage 2  cost-complexity pruning: starting from the best stage-1 tree grown with no
         depth cap, CV macro-F1 along a log grid of ccp_alpha.
Choice   the 1-SE rule on each curve: the simplest tree (shallowest depth, then the
         largest alpha) whose CV score is within one standard error of the best.

Writes results/tuning/decision_tree.json in the format train.py reads, the curve
tables, and the justification figure.
"""
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from nova.analysis import style
from nova.config import FIGURES, SEED
from nova.models.data import Dataset, fill_missing
from nova.models.evaluate import macro_f1
from nova.models.tune import TUNING

DEPTHS = [2, 4, 6, 8, 11, 15, 20, 27, 36, 50]
LEAVES = [1, 5, 20]
ALPHAS = np.r_[0, np.logspace(-6, -3, 11)]
FOLDS = [0, 1, 2]
ROWS = 100_000  # sklearn trees are slow on sparse input; the final refit uses all rows


def cv(X, y, fold, **p):
    tr_s, va_s, leaves, secs = [], [], [], []
    for k in FOLDS:
        tr, va = fold != k, fold == k
        t0 = time.time()
        m = DecisionTreeClassifier(random_state=SEED, **p).fit(X[tr], y[tr])
        secs.append(time.time() - t0)
        tr_s.append(macro_f1(y[tr], m.predict(X[tr])))
        va_s.append(macro_f1(y[va], m.predict(X[va])))
        leaves.append(m.get_n_leaves())
    return {"train_f1": np.mean(tr_s), "cv_f1": np.mean(va_s), "cv_se": np.std(va_s, ddof=1) / np.sqrt(len(va_s)),
            "leaves": np.mean(leaves), "fit_seconds": np.mean(secs)}


def one_se(df, simpler_first):
    best = df.loc[df["cv_f1"].idxmax()]
    ok = df[df["cv_f1"] >= best["cv_f1"] - best["cv_se"]]
    return ok.sort_values(simpler_first[0], ascending=simpler_first[1]).iloc[0], best


def plot(depth_df, alpha_df, pick_depth, pick_alpha, path):
    style.apply()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    shades = {1: style.NOVA_COLORS[4], 5: style.NOVA_COLORS[3], 20: style.NOVA_COLORS[1]}
    for leaf, g in depth_df.groupby("min_samples_leaf"):
        ax[0].errorbar(g["max_depth"], g["cv_f1"], yerr=g["cv_se"], marker="o", ms=3, lw=1.4,
                       color=shades[leaf], label=f"CV, min leaf {leaf}")
        ax[0].plot(g["max_depth"], g["train_f1"], ls="--", lw=1, color=shades[leaf], alpha=0.6)
    ax[0].axvline(pick_depth, color=style.ACCENT, lw=1)
    ax[0].set(xlabel="max_depth", ylabel="macro-F1", title="Depth: CV (solid) vs train (dashed)")
    ax[0].legend(loc="lower right", fontsize=8)
    a = alpha_df[alpha_df["ccp_alpha"] > 0]
    ax[1].errorbar(a["ccp_alpha"], a["cv_f1"], yerr=a["cv_se"], marker="o", ms=3, color=style.NOVA_COLORS[4])
    ax[1].set_xscale("log")
    ax[1].axvline(pick_alpha, color=style.ACCENT, lw=1)
    ax2 = ax[1].twinx()
    ax2.plot(a["ccp_alpha"], a["leaves"], color=style.INK_2, ls=":", lw=1)
    ax2.set_yscale("log")
    ax2.set_ylabel("leaves (dotted)")
    ax2.grid(False)
    ax[1].set(xlabel="ccp_alpha", ylabel="CV macro-F1", title="Cost-complexity pruning (1-SE pick in orange)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ds = Dataset()
    idx = ds.subsample(ROWS, seed=SEED)
    X, y, fold = fill_missing(ds.X_train[idx]), ds.y_train[idx], ds.fold[idx]
    rows = []
    for leaf in LEAVES:
        for d in DEPTHS:
            r = cv(X, y, fold, max_depth=d, min_samples_leaf=leaf)
            rows.append({"max_depth": d, "min_samples_leaf": leaf, **r})
            print(rows[-1], flush=True)
    depth_df = pd.DataFrame(rows)
    pick, best = one_se(depth_df, (["max_depth", "min_samples_leaf"], [True, False]))
    leaf = int(best["min_samples_leaf"])

    rows = []
    for a in ALPHAS:
        r = cv(X, y, fold, min_samples_leaf=leaf, ccp_alpha=float(a))
        rows.append({"ccp_alpha": float(a), **r})
        print(rows[-1], flush=True)
    alpha_df = pd.DataFrame(rows)
    alpha_pick, alpha_best = one_se(alpha_df, ("ccp_alpha", False))

    depth_df.to_csv(TUNING / "decision_tree_depth_curve.csv", index=False)
    alpha_df.to_csv(TUNING / "decision_tree_alpha_curve.csv", index=False)
    (FIGURES / "models").mkdir(exist_ok=True)
    plot(depth_df, alpha_df, pick["max_depth"], alpha_pick["ccp_alpha"], FIGURES / "models" / "decision_tree_tuning.png")

    # The depth cap and the alpha both regularise; keep whichever 1-SE tree is smaller.
    if alpha_pick["leaves"] <= pick["leaves"]:
        params = {"min_samples_leaf": leaf, "ccp_alpha": float(alpha_pick["ccp_alpha"])}
        chosen = alpha_pick
    else:
        params = {"max_depth": int(pick["max_depth"]), "min_samples_leaf": int(pick["min_samples_leaf"])}
        chosen = pick
    out = {"model": "decision_tree", "best_params": params, "cv_macro_f1": float(chosen["cv_f1"]),
           "cv_std": float(chosen["cv_se"] * np.sqrt(len(FOLDS))), "tune_rows": int(len(y)), "folds": len(FOLDS),
           "method": "grid + cost-complexity pruning, 1-SE rule",
           "best_depth_config": {"max_depth": int(best["max_depth"]), "min_samples_leaf": leaf,
                                 "cv_f1": float(best["cv_f1"]), "leaves": float(best["leaves"])},
           "one_se_depth_config": {"max_depth": int(pick["max_depth"]), "min_samples_leaf": int(pick["min_samples_leaf"]),
                                   "cv_f1": float(pick["cv_f1"]), "leaves": float(pick["leaves"])},
           "best_alpha": {"ccp_alpha": float(alpha_best["ccp_alpha"]), "cv_f1": float(alpha_best["cv_f1"]),
                          "leaves": float(alpha_best["leaves"])},
           "one_se_alpha": {"ccp_alpha": float(alpha_pick["ccp_alpha"]), "cv_f1": float(alpha_pick["cv_f1"]),
                            "leaves": float(alpha_pick["leaves"])}}
    (TUNING / "decision_tree.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
