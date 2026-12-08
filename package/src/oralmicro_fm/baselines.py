"""Composition baselines on a dense runs x taxa count matrix (same rules as scripts/paper/bench/probe.py)."""
import numpy as np


def prevalence_mask(X, min_prev=0.001):
    """Columns present in >= min_prev of the rows (probe.py drops taxa seen in < 0.1 % of runs)."""
    return (np.asarray(X) > 0).mean(0) >= min_prev


def clr(X, min_prev=0.001, pseudo=0.5):
    """log(x + 0.5) minus the row mean over ALL columns, then rare columns dropped (probe.py `clr:` feature)."""
    X = np.asarray(X, np.float64)
    L = np.log(X + pseudo)
    return (L - L.mean(1, keepdims=True))[:, prevalence_mask(X, min_prev)]


def rel_abundance(X, min_prev=0.001):
    X = np.asarray(X, np.float64)
    return (X / X.sum(1, keepdims=True))[:, prevalence_mask(X, min_prev)]
