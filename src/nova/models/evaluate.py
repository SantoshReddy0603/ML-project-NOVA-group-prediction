"""One scoring function for every model, plus the results table.

Besides the required metrics it reports measures that fit this problem:
  * ordinal error: NOVA is ordered, so mean |pred - true| and quadratic-weighted kappa;
  * UPF recall at 95% precision: the operating point of an "ultra-processed" warning;
  * expected calibration error of the top-class probability;
  * a bootstrap 95% interval for macro-F1, so close models are not over-read.
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_recall_fscore_support, roc_auc_score)

from nova.config import RESULTS, TABLES

METRICS_DIR = RESULTS / "metrics"
METRICS_DIR.mkdir(parents=True, exist_ok=True)
LABELS = [0, 1, 2, 3]


def macro_f1(y, pred):
    return f1_score(y, pred, average="macro", labels=LABELS, zero_division=0)


def bootstrap_ci(y, pred, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    cm_idx = y * 4 + pred
    scores = np.empty(n)
    for i in range(n):
        cm = np.bincount(cm_idx[rng.integers(0, len(y), len(y))], minlength=16).reshape(4, 4)
        tp = np.diag(cm)
        denom = cm.sum(0) + cm.sum(1)
        scores[i] = np.mean(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0))
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def ece(y, proba, bins=15):
    conf = proba.max(1)
    hit = proba.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(hit[m].mean() - conf[m].mean())
    return float(total)


def upf_recall_at_precision(y, proba, target=0.95):
    p, r, _ = precision_recall_curve(y == 3, proba[:, 3])
    ok = p >= target
    return float(r[ok].max()) if ok.any() else 0.0


def score(y, proba, pred=None):
    pred = proba.argmax(1) if pred is None else pred
    prec, rec, f1, sup = precision_recall_fscore_support(y, pred, labels=LABELS, zero_division=0)
    try:
        auc = roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=LABELS)
        auc_cls = [float(roc_auc_score(y == c, proba[:, c])) for c in LABELS]
    except ValueError:
        auc, auc_cls = float("nan"), [float("nan")] * 4
    lo, hi = bootstrap_ci(y, pred)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(macro_f1(y, pred)),
        "macro_f1_ci": [lo, hi],
        "weighted_f1": float(f1_score(y, pred, average="weighted", labels=LABELS, zero_division=0)),
        "roc_auc_ovr": float(auc),
        "per_class": {f"nova{c + 1}": {"precision": float(prec[c]), "recall": float(rec[c]),
                                       "f1": float(f1[c]), "roc_auc": auc_cls[c], "support": int(sup[c])}
                      for c in LABELS},
        "confusion": confusion_matrix(y, pred, labels=LABELS).tolist(),
        "ordinal_mae": float(np.abs(pred - y).mean()),
        "qwk": float(cohen_kappa_score(y, pred, weights="quadratic")),
        "ece": ece(y, proba),
        "upf_recall_at_p95": upf_recall_at_precision(y, proba),
    }


def save(name, metrics):
    (METRICS_DIR / f"{name}.json").write_text(json.dumps(metrics, indent=2))


def load_all():
    out = {}
    for f in sorted(METRICS_DIR.glob("*.json")):
        out[f.stem] = json.loads(f.read_text())
    return out


REQUIRED = ["accuracy", "macro_f1", "weighted_f1", "roc_auc_ovr", "train_seconds", "infer_ms_per_1k"]


def results_table(order=None):
    rows = []
    for name, m in load_all().items():
        r = {"model": name, "label": m.get("label", name)}
        for k in ("accuracy", "macro_f1", "weighted_f1", "roc_auc_ovr", "ordinal_mae", "qwk", "ece",
                  "upf_recall_at_p95", "train_seconds", "infer_ms_per_1k", "size_mb", "train_rows"):
            r[k] = m.get(k)
        r["macro_f1_ci"] = "{:.4f}-{:.4f}".format(*m["macro_f1_ci"])
        for c, pc in m["per_class"].items():
            for k in ("precision", "recall", "f1"):
                r[f"{c}_{k[0] if k != 'f1' else 'f1'}"] = pc[k]
        if "tuned" in m:
            r["macro_f1_tuned_rule"] = m["tuned"]["macro_f1"]
        rows.append(r)
    df = pd.DataFrame(rows)
    if order:
        df["_o"] = df["model"].map({n: i for i, n in enumerate(order)}).fillna(len(order))
        df = df.sort_values(["_o", "macro_f1"], ascending=[True, False]).drop(columns="_o")
    missing = df[REQUIRED].isna().any(axis=1)
    assert not missing.any(), f"missing metrics for {df.loc[missing, 'model'].tolist()}"
    df.to_csv(RESULTS / "results_table.csv", index=False)
    show = df.drop(columns=["model"]).rename(columns={"label": "model"})
    (RESULTS / "results_table.md").write_text(to_markdown(show))
    return df


def to_markdown(df, digits=4):
    def fmt(v):
        if isinstance(v, float):
            return "" if np.isnan(v) else f"{v:.{digits}f}"
        return "" if v is None else str(v)
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"
