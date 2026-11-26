"""Macro-F1 decision rule.

argmax of calibrated probabilities maximises accuracy, not macro-F1. Adding a
per-class offset to the log-probabilities before the argmax shifts the boundaries
toward the rare classes (NOVA 2 especially). Offsets are learned on out-of-fold
predictions only, by coordinate ascent over a grid, then frozen for the test set.
"""
import numpy as np

from nova.models.evaluate import macro_f1

GRID = np.linspace(-3, 3, 61)


def apply(proba, offsets):
    return (np.log(np.clip(proba, 1e-9, 1)) + offsets).argmax(1)


def fit_offsets(y, proba, rounds=4):
    off = np.zeros(proba.shape[1])
    logp = np.log(np.clip(proba, 1e-9, 1))
    best = macro_f1(y, logp.argmax(1))
    for _ in range(rounds):
        improved = False
        for c in range(1, proba.shape[1]):  # class 0 stays the reference
            for v in GRID:
                trial = off.copy()
                trial[c] = v
                s = macro_f1(y, (logp + trial).argmax(1))
                if s > best + 1e-6:
                    best, off, improved = s, trial, True
        if not improved:
            break
    return off, best
