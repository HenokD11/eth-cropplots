"""Heads and training recipe (ported unchanged from the GeoAI crop-type track, croptype.common.track1 / heads).

One fit = (head, seed, training rows): a seeded random search of n_trials settings scored by macro-F1 in an inner
3-fold CV grouped by spatial block; the best setting is refit on the training rows minus a seeded 15 % of their
blocks, and a temperature is fitted on those held-out blocks. Everything fitted sees training rows only.
"""
import json
import time

import numpy as np

GRID = {
    "logreg": {"C": list(np.logspace(-3, 2, 11)), "class_weight": ["balanced", None]},
    "mlp": {"hidden": [64, 128, 256], "alpha": list(np.logspace(-5, -1, 5)), "lr": [1e-3, 3e-3],
            "class_weight": ["balanced", None]},
}


def make(head, hp, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if head == "logreg":
        m = LogisticRegression(C=hp["C"], class_weight=hp["class_weight"], max_iter=3000, random_state=seed)
    else:
        m = MLPClassifier(hidden_layer_sizes=(hp["hidden"],), alpha=hp["alpha"], learning_rate_init=hp["lr"],
                          early_stopping=True, validation_fraction=0.1, max_iter=300, random_state=seed)
    return make_pipeline(StandardScaler(), m)


def fit(head, hp, X, y, seed):
    m = make(head, hp, seed)
    if head == "mlp" and hp["class_weight"] == "balanced":
        # MLPClassifier has no class_weight: balance by resampling the training rows (seeded)
        rng = np.random.default_rng(seed)
        cls, cnt = np.unique(y, return_counts=True)
        idx = np.concatenate([rng.choice(np.flatnonzero(y == c), cnt.max(), replace=True) for c in cls])
        return m.fit(X[idx], y[idx])
    return m.fit(X, y)


def macro_f1(yi, pi, k):
    """Macro-F1 over the classes present in the truth or the predictions (integer class indices in [0, k))."""
    cm = np.bincount(yi * k + pi, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    t, p = cm.sum(1), cm.sum(0)
    present = (t + p) > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where(t + p > 0, 2 * tp / (t + p), 0.0)
    return float(f[present].mean()) if present.any() else 0.0


def search(head, X, y, blocks, n_trials, seed):
    from sklearn.metrics import f1_score
    from sklearn.model_selection import GroupKFold
    rng = np.random.default_rng(seed)
    trials = [{k: v[rng.integers(len(v))] for k, v in GRID[head].items()} for _ in range(n_trials)]
    inner = list(GroupKFold(3).split(X, y, blocks))
    best, best_s = None, -1
    for hp in trials:
        s = [f1_score(y[va], fit(head, hp, X[tr], y[tr], seed).predict(X[va]), average="macro")
             for tr, va in inner if len(np.unique(y[tr])) > 1]
        sc = float(np.mean(s)) if s else -1
        if sc > best_s:
            best, best_s = hp, sc
    return best, best_s


def temperature(logp, y_idx):
    from scipy.optimize import minimize_scalar

    def nll(t):
        z = logp / t
        z = z - z.max(1, keepdims=True)
        lz = z - np.log(np.exp(z).sum(1, keepdims=True))
        return -lz[np.arange(len(y_idx)), y_idx].mean()
    return float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)


def train(head, seed, X, y, blocks, classes, n_trials, calib_share=0.15):
    """Returns (predict_proba function over `classes`, info dict)."""
    t0 = time.time()
    rng = np.random.default_rng(1000 + seed)
    ub = np.unique(blocks)
    cal = np.isin(blocks, rng.choice(ub, max(1, int(round(calib_share * len(ub)))), replace=False))
    fi = np.flatnonzero(~cal)
    hp, inner = search(head, X[fi], y[fi], blocks[fi], n_trials, seed)
    m = fit(head, hp, X[fi], y[fi], seed)
    cols = [classes.index(c) for c in m.classes_]

    def logp(Z):
        p = np.full((len(Z), len(classes)), 1e-9)
        p[:, cols] = np.clip(m.predict_proba(Z), 1e-9, 1)
        return np.log(p / p.sum(1, keepdims=True))
    T = temperature(logp(X[cal]), np.array([classes.index(c) for c in y[cal]])) if cal.sum() >= 20 else 1.0

    def proba(Z):
        z = logp(Z) / T
        z = np.exp(z - z.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)
    proba.model, proba.T, proba.classes = m, T, classes
    return proba, {"hp": json.dumps(hp, default=float), "inner_f1": round(inner, 4), "T": round(T, 4),
                   "fit_s": round(time.time() - t0, 1)}
