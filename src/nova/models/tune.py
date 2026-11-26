"""Optuna tuning with one protocol for every model.

Objective: mean macro-F1 over the inner group folds of a stratified training
subsample (the size is set per model in zoo.py, because sklearn's boosters do not
scale to the full set). A trial is pruned early when its first folds are already
below the running median. Studies live in an SQLite file so a run can resume.

    python -m nova.models.tune lightgbm [--trials 40] [--folds 3]
"""
import argparse
import json
import time

import numpy as np
import optuna

from nova.config import DATA, RESULTS, SEED
from nova.models.data import Dataset
from nova.models.evaluate import macro_f1
from nova.models.zoo import SPECS

TUNING = RESULTS / "tuning"
TUNING.mkdir(parents=True, exist_ok=True)
STORAGE = f"sqlite:///{DATA / 'optuna.db'}"


def cv_score(spec, params, X, y, fold, folds, trial=None):
    scores = []
    for k in folds:
        tr, va = fold != k, fold == k
        m = spec.fit(params, X[tr], y[tr])
        scores.append(macro_f1(y[va], spec.predict_proba(m, X[va]).argmax(1)))
        if trial is not None:
            trial.report(float(np.mean(scores)), len(scores) - 1)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return float(np.mean(scores)), float(np.std(scores))


def tune(name, trials=None, n_folds=3, rows=None, ds=None):
    spec = SPECS[name]
    ds = ds or Dataset()
    idx = ds.subsample(rows or spec.tune_rows, seed=SEED)
    X, y, fold = ds.X_train[idx], ds.y_train[idx], ds.fold[idx]
    folds = list(range(n_folds))
    trials = spec.trials if trials is None else trials

    def objective(trial):
        params = {**spec.space(trial), **spec.tune_overrides}
        t0 = time.time()
        mean, std = cv_score(spec, params, X, y, fold, folds, trial)
        trial.set_user_attr("std", std)
        trial.set_user_attr("seconds", round(time.time() - t0, 1))
        return mean

    study = optuna.create_study(study_name=name, storage=STORAGE, load_if_exists=True, direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=8),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=6, n_warmup_steps=0))
    done = len([t for t in study.trials if t.state.is_finished()])
    if trials > done:
        study.optimize(objective, n_trials=trials - done, gc_after_trial=True)

    best = study.best_trial
    # Trial times are wall-clock; a trial that spans a laptop suspend shows hours.
    # Such trials are counted at the median trial time and reported separately.
    secs = np.array([t.user_attrs["seconds"] for t in study.trials if "seconds" in t.user_attrs])
    med = float(np.median(secs)) if len(secs) else 0.0
    suspended = secs > 20 * med
    out = {"model": name, "best_params": best.params, "cv_macro_f1": best.value,
           "cv_std": best.user_attrs.get("std"), "tune_rows": int(len(idx)), "folds": n_folds,
           "trials_finished": len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]),
           "trials_pruned": len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]),
           "tuning_seconds": round(float(np.where(suspended, med, secs).sum()), 1),
           "trials_interrupted_by_suspend": int(suspended.sum())}
    (TUNING / f"{name}.json").write_text(json.dumps(out, indent=2))
    study.trials_dataframe().to_csv(TUNING / f"{name}_trials.csv", index=False)
    print(json.dumps(out, indent=2))
    return out


def best_params(name):
    f = TUNING / f"{name}.json"
    if not f.exists():
        return {}
    return json.loads(f.read_text())["best_params"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--trials", type=int)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--rows", type=int)
    a = ap.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    ds = Dataset()
    for n in a.models:
        tune(n, a.trials, a.folds, a.rows, ds)
