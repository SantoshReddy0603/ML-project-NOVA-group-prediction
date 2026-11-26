"""Refit each model with its tuned parameters on the full training split and score it.

For every model: training time, inference time per 1,000 products, serialized size,
every test metric, and the test probabilities (kept for the error analysis and
the app). With --oof the model is also refit on each inner fold to get
out-of-fold probabilities, which the decision rule and the stacker train on.

    python -m nova.models.train lightgbm xgboost --oof
"""
import argparse
import json
import time

import joblib
import numpy as np

from nova.config import MODELS
from nova.models import decision, evaluate
from nova.models.data import PREDS, Dataset
from nova.models.tune import best_params
from nova.models.zoo import SPECS


def oof_proba(spec, params, ds):
    out = np.zeros((len(ds.y_train), 4), dtype=np.float32)
    for k in np.unique(ds.fold):
        tr, va = ds.fold != k, ds.fold == k
        m = spec.fit(params, ds.X_train[tr], ds.y_train[tr])
        out[va] = spec.predict_proba(m, ds.X_train[va])
    return out


def run(name, ds, with_oof=False, params=None, tag=None):
    spec = SPECS[name]
    params = best_params(name) if params is None else params
    tag = tag or name

    t0 = time.perf_counter()
    model = spec.fit(params, ds.X_train, ds.y_train)
    train_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    proba = spec.predict_proba(model, ds.X_test).astype(np.float32)
    infer_s = time.perf_counter() - t0

    path = MODELS / f"{tag}.joblib"
    joblib.dump(model, path, compress=3)
    np.save(PREDS / f"{tag}_test.npy", proba)

    m = evaluate.score(ds.y_test, proba)
    m.update(label=spec.label, params=params, train_seconds=round(train_s, 2),
             infer_ms_per_1k=round(1000 * infer_s / len(ds.y_test) * 1000, 3),
             size_mb=round(path.stat().st_size / 2**20, 3), train_rows=int(len(ds.y_train)))

    oof_file = PREDS / f"{tag}_oof.npy"
    if with_oof:
        np.save(oof_file, oof_proba(spec, params, ds))
    if oof_file.exists():
        oof = np.load(oof_file)
        off, oof_f1 = decision.fit_offsets(ds.y_train, oof)
        m["oof_macro_f1"] = evaluate.macro_f1(ds.y_train, oof.argmax(1))
        tuned = evaluate.score(ds.y_test, proba, decision.apply(proba, off))
        m["tuned"] = {"offsets": off.tolist(), "oof_macro_f1": oof_f1,
                      **{k: tuned[k] for k in ("macro_f1", "macro_f1_ci", "accuracy", "weighted_f1",
                                               "per_class", "confusion")}}
    evaluate.save(tag, m)
    print(json.dumps({k: m[k] for k in ("label", "macro_f1", "accuracy", "roc_auc_ovr",
                                        "train_seconds", "infer_ms_per_1k", "size_mb")}),
          "tuned:", round(m["tuned"]["macro_f1"], 4) if "tuned" in m else "-")
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--oof", action="store_true")
    a = ap.parse_args()
    ds = Dataset()
    for n in a.models:
        run(n, ds, a.oof)
