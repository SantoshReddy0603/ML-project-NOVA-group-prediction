"""How much of the NOVA label each kind of information recovers.

1. All 31 non-empty subsets of the five information groups {N, A, I, C, M},
   LightGBM with fixed parameters, three seeds (row subsample + model seed).
2. Exact Shapley value of each group for macro-F1 (and per-class F1). The empty
   set scores as the majority-class predictor, so the five values add up to the
   gap between the full model and the baseline.
3. The same question asked of every benchmark model on a shared ladder of
   configurations (single groups, cumulative N -> N+A -> ... -> all, leave-one-out).

Training rows come from inner folds 1-4 and scoring is on inner fold 0, so the
frozen test set plays no part in comparing configurations.

    python -m nova.analysis.ablation subsets|ladder
"""
import itertools
import json
import math
import sys
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score

from nova.config import SEED, TABLES
from nova.models.data import Dataset
from nova.models.evaluate import macro_f1
from nova.models.tune import best_params
from nova.models.zoo import SPECS, THREADS

GROUPS = "NAICM"
GROUP_NAMES = {"N": "nutrition", "A": "additives", "I": "ingredients", "C": "category", "M": "metadata"}
TRAIN_ROWS = 60_000
SEEDS = [0, 1, 2]


def split(ds, rows, seed):
    pool = np.where(ds.fold != 0)[0]
    rng = np.random.default_rng(seed)
    tr = np.sort(rng.choice(pool, rows, replace=False)) if rows else pool
    return tr, np.where(ds.fold == 0)[0]


def lgbm(seed):
    return LGBMClassifier(n_estimators=400, learning_rate=0.08, num_leaves=63, min_child_samples=10,
                          colsample_bytree=0.5, subsample=0.8, subsample_freq=1, n_jobs=THREADS,
                          random_state=SEED + seed, verbose=-1)


def shapley(values, players=GROUPS):
    n = len(players)
    phi = {}
    for p in players:
        others = [q for q in players if q != p]
        total = 0.0
        for r in range(n):
            w = math.factorial(r) * math.factorial(n - r - 1) / math.factorial(n)
            for S in itertools.combinations(others, r):
                key = "".join(sorted(S, key=players.index))
                with_p = "".join(sorted(S + (p,), key=players.index))
                total += w * (values[with_p] - values[key])
        phi[p] = total
    return phi


def subsets():
    ds = Dataset()
    rows = []
    for seed in SEEDS:
        tr, va = split(ds, TRAIN_ROWS, seed)
        y_va = ds.y_train[va]
        majority = np.full(len(va), np.bincount(ds.y_train[tr]).argmax())
        f1c = f1_score(y_va, majority, average=None, labels=[0, 1, 2, 3], zero_division=0)
        rows.append({"seed": seed, "subset": "", "macro_f1": macro_f1(y_va, majority),
                     **{f"f1_nova{c + 1}": f1c[c] for c in range(4)}, "seconds": 0.0})
        for r in range(1, 6):
            for S in itertools.combinations(GROUPS, r):
                cols = ds.columns("".join(S))
                t0 = time.time()
                m = lgbm(seed).fit(ds.X_train[tr][:, cols], ds.y_train[tr])
                pred = m.predict(ds.X_train[va][:, cols])
                f1c = f1_score(y_va, pred, average=None, labels=[0, 1, 2, 3], zero_division=0)
                rows.append({"seed": seed, "subset": "".join(S), "macro_f1": macro_f1(y_va, pred),
                             **{f"f1_nova{c + 1}": f1c[c] for c in range(4)}, "accuracy": float((pred == y_va).mean()),
                             "seconds": time.time() - t0, "n_features": len(cols)})
                print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "ablation_subsets.csv", index=False)

    out = {}
    for metric in ["macro_f1"] + [f"f1_nova{c}" for c in range(1, 5)]:
        per_seed = [shapley(dict(zip(g["subset"], g[metric]))) for _, g in df.groupby("seed")]
        out[metric] = {p: {"mean": float(np.mean([s[p] for s in per_seed])),
                           "std": float(np.std([s[p] for s in per_seed], ddof=1))} for p in GROUPS}
    (TABLES / "ablation_shapley.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["macro_f1"], indent=2))


# single groups, then cumulative, then leave-one-out (NAIC doubles as "all but M")
LADDER = ["N", "A", "I", "C", "M", "NA", "NAI", "NAIC", "NAICM", "AICM", "NICM", "NACM", "NAIM"]
ROWS_FOR = {"adaboost": 20_000, "sklearn_gb": 20_000}


def ladder(models=None):
    ds = Dataset()
    models = models or ["decision_tree", "random_forest", "logreg", "adaboost", "sklearn_gb",
                        "xgboost", "lightgbm", "catboost"]
    out = TABLES / "ablation_ladder.csv"
    done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["model", "subset"])
    rows = done.to_dict("records")
    for name in models:
        spec, params = SPECS[name], best_params(name)
        tr, va = split(ds, ROWS_FOR.get(name, TRAIN_ROWS), 0)
        for S in LADDER:
            if ((done["model"] == name) & (done["subset"] == S)).any():
                continue
            cols = ds.columns(S)
            t0 = time.time()
            m = spec.fit(params, ds.X_train[tr][:, cols], ds.y_train[tr])
            pred = spec.predict_proba(m, ds.X_train[va][:, cols]).argmax(1)
            rows.append({"model": name, "subset": S, "macro_f1": macro_f1(ds.y_train[va], pred),
                         "train_rows": len(tr), "seconds": time.time() - t0})
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    from nova.analysis.ablation_plots import main as plots
    {"subsets": subsets, "ladder": lambda: ladder(sys.argv[2:] or None), "plots": plots}[sys.argv[1]]()
