"""PCA study on the dense block (continuous features + the 400 most frequent binary ones).

1. Explained variance of the standardised block: components needed for 90/95/99%.
2. Logistic regression: C picked by CV without PCA, then CV macro-F1 against the
   number of components. The chosen k is the smallest within one standard error
   of the best. PCA components are nested, so each fold fits PCA once at the
   largest k and the smaller models use its leading columns.
3. The same comparison with LightGBM, to show how PCA interacts with trees.
4. What the leading components mean: top loadings of PC1-PC3, and a PC1/PC2 map.

Writes tuning files for "logreg" and "pca_logreg" so train.py refits and scores both.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from nova.analysis import style
from nova.config import FIGURES, SEED, TABLES
from nova.models.data import Dataset
from nova.models.evaluate import macro_f1
from nova.models.tune import TUNING
from nova.models.zoo import THREADS, DenseBlock

KS = [2, 5, 10, 20, 40, 80, 120, 200, 300, 450]
CS = [0.01, 0.1, 1.0, 10.0]
LGB_KS = [10, 40, 120, 300]
FOLDS = [0, 1, 2]
OUT = FIGURES / "models"


def lgbm():
    return LGBMClassifier(n_estimators=300, learning_rate=0.1, num_leaves=63, colsample_bytree=0.5,
                          subsample=0.8, subsample_freq=1, n_jobs=THREADS, random_state=SEED, verbose=-1)


def logreg(C):
    return LogisticRegression(C=C, max_iter=500)


def main():
    ds = Dataset()
    block = DenseBlock().fit(ds.X_train)
    B = block.transform(ds.X_train)
    names = ds.names[block.columns_]
    y, fold = ds.y_train, ds.fold
    print("block", B.shape, flush=True)

    Z = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(B))
    full = PCA(random_state=SEED).fit(Z)
    cum = np.cumsum(full.explained_variance_ratio_)
    need = {f"{int(t * 100)}%": int(np.searchsorted(cum, t) + 1) for t in (0.5, 0.8, 0.9, 0.95, 0.99)}
    loadings = pd.DataFrame(full.components_[:3].T, index=names, columns=["PC1", "PC2", "PC3"])
    top = {pc: loadings[pc].abs().sort_values(ascending=False).head(10).index for pc in loadings}
    load_tab = pd.concat({pc: loadings.loc[idx, pc].rename("loading").reset_index().rename(columns={"index": "feature"})
                          for pc, idx in top.items()}, names=["pc", "rank"]).reset_index()
    load_tab.to_csv(TABLES / "pca_loadings_top.csv", index=False)
    rng = np.random.default_rng(SEED)
    sample = rng.choice(len(y), 20_000, replace=False)
    pcs = full.transform(Z[sample])[:, :2]
    del Z, full

    lr_rows, lgb_rows = [], []
    for k in FOLDS:
        tr, va = fold != k, fold == k
        imp = SimpleImputer(strategy="median").fit(B[tr])
        sc = StandardScaler().fit(imp.transform(B[tr]))
        Ztr, Zva = sc.transform(imp.transform(B[tr])), sc.transform(imp.transform(B[va]))
        for C in CS:
            m = logreg(C).fit(Ztr, y[tr])
            lr_rows.append({"fold": k, "C": C, "k": 0, "f1": macro_f1(y[va], m.predict(Zva))})
            print(lr_rows[-1], flush=True)
        best_C = pd.DataFrame(lr_rows).query("k == 0").groupby("C")["f1"].mean().idxmax()
        p = PCA(n_components=max(KS), random_state=SEED).fit(Ztr)
        Ptr, Pva = p.transform(Ztr), p.transform(Zva)
        for n in KS:
            m = logreg(best_C).fit(Ptr[:, :n], y[tr])
            lr_rows.append({"fold": k, "C": best_C, "k": n, "f1": macro_f1(y[va], m.predict(Pva[:, :n]))})
            print(lr_rows[-1], flush=True)
        m = lgbm().fit(B[tr], y[tr])
        lgb_rows.append({"fold": k, "k": 0, "f1": macro_f1(y[va], m.predict(B[va]))})
        for n in LGB_KS:
            m = lgbm().fit(Ptr[:, :n], y[tr])
            lgb_rows.append({"fold": k, "k": n, "f1": macro_f1(y[va], m.predict(Pva[:, :n]))})
            print(lgb_rows[-1], flush=True)
        del Ztr, Zva, Ptr, Pva

    lr = pd.DataFrame(lr_rows)
    C = float(lr.query("k == 0").groupby("C")["f1"].mean().idxmax())
    curve = (lr[(lr.C == C)].groupby("k")["f1"].agg(["mean", "std"]).reset_index())
    curve["se"] = curve["std"] / np.sqrt(len(FOLDS))
    pc_curve = curve[curve.k > 0]
    best = pc_curve.loc[pc_curve["mean"].idxmax()]
    k_pick = int(pc_curve[pc_curve["mean"] >= best["mean"] - best["se"]]["k"].min())
    lg = pd.DataFrame(lgb_rows).groupby("k")["f1"].agg(["mean", "std"]).reset_index()
    lr.to_csv(TUNING / "pca_logreg_cv.csv", index=False)
    lg.to_csv(TUNING / "pca_lightgbm_cv.csv", index=False)

    style.apply()
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].plot(np.arange(1, len(cum) + 1), cum, color=style.NOVA_COLORS[4])
    for t, c in (("90%", style.NOVA_COLORS[1]), ("95%", style.NOVA_COLORS[2]), ("99%", style.NOVA_COLORS[3])):
        ax[0].axvline(need[t], color=c, ls="--", lw=1, label=f"{t}: {need[t]} PCs")
    ax[0].set(xlabel="components", ylabel="cumulative explained variance",
              title=f"Explained variance ({B.shape[1]} standardised columns)")
    ax[0].legend(fontsize=8, loc="lower right")
    noPCA = curve.loc[curve.k == 0, "mean"].item()
    ax[1].errorbar(pc_curve["k"], pc_curve["mean"], yerr=pc_curve["se"], marker="o", ms=3,
                   color=style.NOVA_COLORS[4], label="PCA + LR")
    ax[1].axhline(noPCA, color=style.INK_2, ls="--", lw=1, label="LR, no PCA")
    ax[1].axvline(k_pick, color=style.ACCENT, lw=1, label=f"1-SE pick k={k_pick}")
    lgb_no = lg.loc[lg.k == 0, "mean"].item()
    lgk = lg[lg.k > 0]
    ax[1].plot(lgk["k"], lgk["mean"], marker="s", ms=3, color=style.NOVA_COLORS[2], label="PCA + LightGBM")
    ax[1].axhline(lgb_no, color=style.NOVA_COLORS[2], ls=":", lw=1, label="LightGBM, no PCA")
    ax[1].set_xscale("log")
    ax[1].set(xlabel="PCA components", ylabel="CV macro-F1", title="Macro-F1 vs components")
    ax[1].legend(fontsize=7, loc="lower right")
    for c in (1, 2, 3, 4):
        m = y[sample] == c - 1
        ax[2].scatter(pcs[m, 0], pcs[m, 1], s=2, alpha=0.35, color=style.NOVA_COLORS[c], label=f"NOVA {c}",
                      rasterized=True)
    ax[2].set(xlabel="PC1", ylabel="PC2", title="Products on PC1/PC2 (20k sample)")
    ax[2].legend(markerscale=5, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "pca_study.png")
    plt.close(fig)

    summary = {"block_columns": int(B.shape[1]), "components_needed": need, "logreg_C": C,
               "logreg_cv_f1_no_pca": noPCA, "pca_k_pick": k_pick,
               "pca_logreg_cv_f1_at_pick": float(curve.loc[curve.k == k_pick, "mean"].item()),
               "pca_logreg_cv_f1_best": float(best["mean"]), "pca_logreg_best_k": int(best["k"]),
               "lightgbm_cv_f1_no_pca": lgb_no, "lightgbm_cv_f1_by_k": dict(zip(lgk["k"].astype(int), lgk["mean"])),
               "variance_explained_at_pick": float(cum[k_pick - 1])}
    (TABLES / "pca_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    for name, params, f1 in (("logreg", {"C": C}, noPCA),
                             ("pca_logreg", {"C": C, "n_components": k_pick}, summary["pca_logreg_cv_f1_at_pick"])):
        (TUNING / f"{name}.json").write_text(json.dumps(
            {"model": name, "best_params": params, "cv_macro_f1": f1, "tune_rows": int(len(y)), "folds": len(FOLDS),
             "method": "grid search, see pca_study.py"}, indent=2))
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
