"""Every benchmark model: how it is built, what input it takes, and its search space.

Input conventions:
  * LightGBM, XGBoost and CatBoost take the sparse matrix with NaN as missing.
  * sklearn trees and ensembles take the sparse matrix with NaN replaced by -1
    (nutrients are never negative and every nutrient has a missingness flag).
  * The PCA study works on a dense block and lives in nova.models.pca_study.
"""
import numpy as np
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from nova.config import SEED
from nova.models.data import fill_missing

THREADS = 8


def balanced_weights(y, power):
    """power 0 = unweighted, 1 = fully balanced, in between = softened."""
    if power == 0:
        return None
    return compute_sample_weight("balanced", y) ** power


class Spec:
    sklearn_input = False
    tune_rows = 40_000
    trials = 25
    label = ""
    tune_overrides = {}

    def build(self, p):
        raise NotImplementedError

    def space(self, trial):
        return {}

    def prep(self, X):
        return fill_missing(X) if self.sklearn_input else X

    def fit(self, p, X, y):
        p = dict(p)
        w = balanced_weights(y, p.pop("weight_power", 0))
        m = self.build(p)
        m.fit(self.prep(X), y, sample_weight=w)
        return m

    def predict_proba(self, m, X):
        return m.predict_proba(self.prep(X))


class Majority(Spec):
    label = "Majority class"
    trials = 0

    def build(self, p):
        return DummyClassifier(strategy="most_frequent")


class Tree(Spec):
    label = "Decision Tree"
    sklearn_input = True
    tune_rows = None
    trials = 40

    def space(self, t):
        return {"max_depth": t.suggest_int("max_depth", 4, 40),
                "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 200, log=True),
                "criterion": t.suggest_categorical("criterion", ["gini", "entropy"]),
                "weight_power": t.suggest_float("weight_power", 0.0, 1.0)}

    def build(self, p):
        return DecisionTreeClassifier(random_state=SEED, **p)


class Forest(Spec):
    label = "Random Forest"
    sklearn_input = True
    trials = 20
    tune_overrides = {"n_estimators": 100}

    def space(self, t):
        return {"max_features": t.suggest_float("max_features", 0.01, 0.3, log=True),
                "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 20, log=True),
                "max_depth": t.suggest_categorical("max_depth", [None, 30, 60]),
                "class_weight": t.suggest_categorical("class_weight", [None, "balanced_subsample"])}

    def build(self, p):
        p = {"n_estimators": 300, **p}
        return RandomForestClassifier(n_jobs=THREADS, random_state=SEED, **p)


class Ada(Spec):
    label = "AdaBoost (SAMME)"
    sklearn_input = True
    tune_rows = 20_000
    trials = 12

    def space(self, t):
        return {"depth": t.suggest_int("depth", 1, 5),
                "n_estimators": t.suggest_int("n_estimators", 50, 250, step=50),
                "learning_rate": t.suggest_float("learning_rate", 0.05, 1.5, log=True),
                "weight_power": t.suggest_float("weight_power", 0.0, 1.0)}

    def build(self, p):
        p = dict(p)
        base = DecisionTreeClassifier(max_depth=p.pop("depth"), random_state=SEED)
        return AdaBoostClassifier(estimator=base, random_state=SEED, **p)


class SkGB(Spec):
    label = "Gradient Boosting (sklearn)"
    sklearn_input = True
    tune_rows = 20_000
    trials = 12

    def space(self, t):
        return {"n_estimators": t.suggest_int("n_estimators", 100, 400, step=50),
                "learning_rate": t.suggest_float("learning_rate", 0.03, 0.3, log=True),
                "max_depth": t.suggest_int("max_depth", 3, 7),
                "subsample": t.suggest_float("subsample", 0.5, 1.0),
                "max_features": t.suggest_float("max_features", 0.02, 0.2, log=True),
                "weight_power": t.suggest_float("weight_power", 0.0, 1.0)}

    def build(self, p):
        return GradientBoostingClassifier(random_state=SEED, **p)


class LGBM(Spec):
    label = "LightGBM"

    def space(self, t):
        return {"n_estimators": t.suggest_int("n_estimators", 100, 800, step=50),
                "learning_rate": t.suggest_float("learning_rate", 0.04, 0.3, log=True),
                "num_leaves": t.suggest_int("num_leaves", 15, 255, log=True),
                "min_child_samples": t.suggest_int("min_child_samples", 5, 100, log=True),
                "colsample_bytree": t.suggest_float("colsample_bytree", 0.1, 0.8),
                "subsample": t.suggest_float("subsample", 0.5, 1.0),
                "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10, log=True),
                "weight_power": t.suggest_float("weight_power", 0.0, 1.0)}

    def build(self, p):
        return LGBMClassifier(subsample_freq=1, n_jobs=THREADS, random_state=SEED, verbose=-1, **p)


class XGB(Spec):
    label = "XGBoost"

    def space(self, t):
        return {"n_estimators": t.suggest_int("n_estimators", 100, 800, step=50),
                "learning_rate": t.suggest_float("learning_rate", 0.04, 0.3, log=True),
                "max_depth": t.suggest_int("max_depth", 4, 12),
                "min_child_weight": t.suggest_float("min_child_weight", 0.5, 20, log=True),
                "colsample_bytree": t.suggest_float("colsample_bytree", 0.1, 0.8),
                "subsample": t.suggest_float("subsample", 0.5, 1.0),
                "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10, log=True),
                "weight_power": t.suggest_float("weight_power", 0.0, 1.0)}

    def build(self, p):
        return XGBClassifier(tree_method="hist", n_jobs=THREADS, random_state=SEED, **p)


class Cat(Spec):
    label = "CatBoost"

    def space(self, t):
        return {"iterations": t.suggest_int("iterations", 200, 1000, step=50),
                "learning_rate": t.suggest_float("learning_rate", 0.05, 0.4, log=True),
                "depth": t.suggest_int("depth", 4, 8),
                "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 0.5, 20, log=True),
                "rsm": t.suggest_float("rsm", 0.05, 0.5),
                "weight_power": t.suggest_float("weight_power", 0.0, 1.0)}

    def build(self, p):
        return CatBoostClassifier(loss_function="MultiClass", thread_count=THREADS, random_seed=SEED,
                                  verbose=False, allow_writing_files=False, **p)


class DenseBlock(BaseEstimator, TransformerMixin):
    """Every non-binary column plus the most frequent binary ones, as a dense array.

    PCA has to centre the data, which destroys sparsity, so it cannot run on all
    2,569 columns of 240k rows in 7.6 GB. Rare binary columns carry almost no
    variance anyway, so they are the ones left out.
    """

    def __init__(self, n_binary=400):
        self.n_binary = n_binary

    def fit(self, X, y=None):
        X = X.tocsc()
        nnz = np.diff(X.indptr)
        binary = np.array([np.all(np.isin(X.data[X.indptr[j]:X.indptr[j + 1]], (0.0, 1.0)))
                           for j in range(X.shape[1])])
        top = np.where(binary)[0][np.argsort(-nnz[binary])][: self.n_binary]
        self.columns_ = np.sort(np.r_[np.where(~binary)[0], top])
        return self

    def transform(self, X):
        return X[:, self.columns_].toarray().astype(np.float32)


class LinearBlock(Spec):
    label = "Logistic regression (dense block)"
    use_pca = False

    def build(self, p):
        p = dict(p)
        steps = [DenseBlock(p.pop("n_binary", 400)), SimpleImputer(strategy="median"), StandardScaler()]
        if self.use_pca:
            steps.append(PCA(n_components=p.pop("n_components"), random_state=SEED))
        steps.append(LogisticRegression(C=p.pop("C", 1.0), max_iter=500, **p))
        return make_pipeline(*steps)

    def fit(self, p, X, y):
        p = dict(p)
        w = balanced_weights(y, p.pop("weight_power", 0))
        m = self.build(p)
        m.fit(X, y, logisticregression__sample_weight=w)
        return m


class PCALinearBlock(LinearBlock):
    label = "PCA + logistic regression (dense block)"
    use_pca = True


SPECS = {
    "majority": Majority(),
    "decision_tree": Tree(),
    "random_forest": Forest(),
    "adaboost": Ada(),
    "sklearn_gb": SkGB(),
    "xgboost": XGB(),
    "lightgbm": LGBM(),
    "catboost": Cat(),
    "logreg": LinearBlock(),
    "pca_logreg": PCALinearBlock(),
}
