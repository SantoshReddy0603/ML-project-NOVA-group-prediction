import numpy as np
import scipy.sparse as sp

from nova.config import DATA
from nova.features.cache import feature_info, load_split

PREDS = DATA / "preds"
PREDS.mkdir(exist_ok=True)


class Dataset:
    def __init__(self):
        self.X_train, m = load_split("train")
        self.y_train = m["y"].astype(np.int64) - 1
        self.fold = m["fold"].astype(np.int64)
        self.groups_train = m["group_id"]
        self.code_train = m["code"]
        self.X_test, t = load_split("test")
        self.y_test = t["y"].astype(np.int64) - 1
        self.code_test = t["code"]
        names, group_of = feature_info()
        self.names = np.array(names)
        self.group_of = np.asarray(group_of)

    def columns(self, groups="NAICM"):
        return np.where(np.isin(self.group_of, list(groups)))[0]

    def subsample(self, n, seed=0):
        """Stratified row subsample of train that keeps whole fold structure."""
        if n is None or n >= len(self.y_train):
            return np.arange(len(self.y_train))
        rng = np.random.default_rng(seed)
        idx = []
        for c in np.unique(self.y_train):
            rows = np.where(self.y_train == c)[0]
            k = int(round(n * len(rows) / len(self.y_train)))
            idx.append(rng.choice(rows, k, replace=False))
        return np.sort(np.concatenate(idx))


def fill_missing(X, value=-1.0):
    """sklearn estimators get NaN replaced by a sentinel; nutrients are never negative."""
    X = X.copy()
    X.data[np.isnan(X.data)] = value
    return X


def dense(X):
    return X.toarray() if sp.issparse(X) else np.asarray(X)
