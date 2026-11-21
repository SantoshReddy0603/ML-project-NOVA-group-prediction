"""Fit the feature builder on the training split and cache both matrices.

Output in DATA/features/: X_train.npz, X_test.npz and meta.parquet-style arrays
(codes, labels, inner folds, feature names, group of each feature). The fitted
builder goes to models/feature_builder.joblib for the app and later analyses.
"""
import json
import time

import duckdb
import numpy as np
import pandas as pd
import scipy.sparse as sp

from nova.config import CLEAN, DATA, MODELS, SPLIT, TABLES
from nova.features.build import FeatureBuilder, is_leaky

OUT = DATA / "features"
OUT.mkdir(exist_ok=True)
BUILDER = MODELS / "feature_builder.joblib"


def load(split):
    con = duckdb.connect()
    con.execute(f"SET memory_limit = '2000MB'; SET threads TO 4; SET temp_directory = '{DATA / 'duckdb_tmp'}';")
    return con.execute(f"""
        SELECT c.* EXCLUDE (misc_tags, nova_groups_tags, data_quality_warnings_tags, data_quality_info_tags),
               s.fold
        FROM '{CLEAN}' c JOIN '{SPLIT}' s USING (code)
        WHERE s.split = ? ORDER BY c.code""", [split]).df()


def save_split(name, X, df):
    sp.save_npz(OUT / f"X_{name}.npz", X, compressed=False)
    np.savez(OUT / f"meta_{name}.npz", code=df["code"].to_numpy(str), y=df["nova_group"].to_numpy(np.int8),
             fold=df["fold"].to_numpy(np.int8), group_id=df["group_id"].to_numpy(str))


def load_split(name):
    X = sp.load_npz(OUT / f"X_{name}.npz").tocsr()
    m = np.load(OUT / f"meta_{name}.npz", allow_pickle=False)
    return X, {k: m[k] for k in m.files}


def feature_info():
    f = np.load(OUT / "features.npz", allow_pickle=False)
    return list(f["names"]), f["group_of"]


def main():
    t0 = time.time()
    train = load("train")
    builder = FeatureBuilder().fit(train)
    t_fit = time.time() - t0
    X_train, names, group_of = builder.transform(train)
    leaky = [n for n in names if is_leaky(n.split("=", 1)[-1])]
    assert not leaky, leaky
    save_split("train", X_train, train)
    np.savez(OUT / "features.npz", names=np.array(names), group_of=group_of)
    builder.save(BUILDER)
    del train, X_train

    test = load("test")
    t1 = time.time()
    X_test, names_test, _ = builder.transform(test)
    assert names_test == names
    save_split("test", X_test, test)

    info = {"n_features": len(names), "by_group": pd.Series(group_of).value_counts().reindex(list("NAICM")).to_dict(),
            "fit_seconds": round(t_fit, 1), "test_transform_seconds": round(time.time() - t1, 1),
            "rows": {"train": int(len(np.load(OUT / "meta_train.npz")["y"])), "test": int(len(test))},
            "nnz_per_row_test": round(X_test.nnz / X_test.shape[0], 1)}
    (TABLES / "features_summary.json").write_text(json.dumps(info, indent=2, default=int))
    print(json.dumps(info, indent=2, default=int))


if __name__ == "__main__":
    main()
