"""Vocabulary-size study.

The error audit showed that most real LightGBM misses hang on rare marker tags
that fall outside the tag vocabularies (top 1,500 ingredients, top 300 additives,
min count 20). This study checks whether larger vocabularies fix that.

Protocol: the builder is fitted on inner folds 1-4 only, LightGBM is trained on
folds 1-4 and scored on inner fold 0. The test set is not touched here.
Writes results/tables/vocab_study.json.
"""
import functools
import json
import time

import numpy as np
from sklearn.metrics import f1_score

from nova.config import TABLES
from nova.features import cache
from nova.features.build import FeatureBuilder, Vocab
from nova.models.train import best_params
from nova.models.zoo import SPECS

LARGE = dict(n_additives=3000, n_ingredients=12000, n_categories=3000, n_countries=40,
             n_labels=60, n_packaging=60)


def make_builder(kind):
    if kind == "base":
        return FeatureBuilder()
    b = FeatureBuilder(**LARGE)
    for col in ("additives_tags", "ingredients_tags", "categories_tags"):
        v = b.vocabs[col]
        v.fit = functools.partial(Vocab.fit, v, min_count=5)
    return b


def main():
    df = cache.load("train")
    tr, va = df[df["fold"] != 0], df[df["fold"] == 0]
    y_tr = tr["nova_group"].to_numpy() - 1
    y_va = va["nova_group"].to_numpy() - 1
    spec = SPECS["lightgbm"]
    tuned = best_params("lightgbm")
    longer = {**tuned, "n_estimators": 1200, "learning_rate": 0.05, "num_leaves": 31}
    rows = []
    for kind in ("base", "large"):
        t0 = time.time()
        b = make_builder(kind).fit(tr)
        X_tr, names, _ = b.transform(tr)
        X_va, _, _ = b.transform(va)
        print(kind, X_tr.shape, f"{time.time() - t0:.0f}s", flush=True)
        for pname, p in (("tuned", tuned), ("longer", longer)):
            t0 = time.time()
            m = spec.fit(p, X_tr, y_tr)
            pred = spec.predict_proba(m, X_va).argmax(1)
            r = dict(features=kind, params=pname, n_features=X_tr.shape[1],
                     macro_f1=float(f1_score(y_va, pred, average="macro")),
                     errors=int((pred != y_va).sum()), val_rows=int(len(y_va)),
                     seconds=round(time.time() - t0, 1))
            print(r, flush=True)
            rows.append(r)
    out = {"protocol": "builder and model fitted on inner folds 1-4, scored on inner fold 0",
           "large_config": {**LARGE, "min_count": 5}, "longer_params": longer, "rows": rows}
    (TABLES / "vocab_study.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
