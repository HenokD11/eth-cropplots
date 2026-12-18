"""Train and evaluate: spatial cross-validation and the AOI transfer test. Writes results/metrics.json.

    python -m ethcrop.evaluate [--jobs N]

Evaluation sets (benchmark rows with AlphaEarth features, crop classes only):
  spatial              5-fold CV over the whole benchmark; folds are 10 km blocks (benchmark column `fold`).
  spatial_<aoi>        the same out-of-fold predictions, limited to rows inside one AOI (West Gojam, West Arsi).
  spatial_workbench,   the same out-of-fold predictions, limited to workbench plots (polygon features) or to
  spatial_labels         harmonised labels (features at label points).
  transfer_<aoi>       train only on rows outside both AOIs, test on every row inside the AOI; blocks holding any
                       test row are removed from training.
Every arm (feature set: E-AE AlphaEarth, E-2b OlmoEarth, E-both both) x head x seed is trained once per training set;
all arms use the same rows (those with both embeddings). Metrics follow the GeoAI scorer: per seed, then mean over seeds;
95 % CI = cluster bootstrap over blocks (mean of per-seed bounds); per-class scores and confusion matrix from seed 0.
Predictions (plot ids + probabilities, no locations) go to <data>/predictions/.
"""
import argparse
import json
import os
import platform
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ethcrop import ROOT, data_dir, load_config, write_protected
from ethcrop import features as F
from ethcrop import olmoearth as OE
from ethcrop.model import macro_f1, train

RESULTS = ROOT / "results"
COLS = {"alphaearth": [f"a{i:02d}" for i in range(64)], "olmoearth": OE.COLS}


def arm_cols(cfg, arm):
    return [c for src in cfg["model"]["arms"][arm] for c in COLS[src]]


def benchmark(cfg):
    P = pd.read_parquet(data_dir(cfg, "plots.parquet"), columns=["plot_id", "class", "level0", "year", "aoi",
                                                                   "block_id", "fold", "label_source", "source"])
    P = P[P.level0 == "crop"].set_index("plot_id")
    X = F.load(cfg).drop(columns="year")
    E = OE.load(cfg)[OE.COLS]
    P = P.join(X, how="inner").join(E, how="inner")          # every arm scores the same rows
    P["kind"] = np.where(P.source == "workbench", "workbench", "labels")
    return P


def _task(args):
    head, seed, Xtr, ytr, btr, tests, classes, n_trials, calib = args
    proba, info = train(head, seed, Xtr, ytr, btr, classes, n_trials, calib)
    return {k: proba(Xte) for k, Xte in tests.items()}, info


def score(D, classes, n_boot, boot_seed):
    """D: rows of one evaluation set with y, block_id, fold, seed, p_<class>. Returns summary dict."""
    from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
                                 precision_recall_fscore_support)
    rng = np.random.default_rng(boot_seed)
    k = len(classes)
    per_seed, s0 = [], None
    for sd, s in D.groupby("seed"):
        P = s[[f"p_{c}" for c in classes]].to_numpy()
        yi = np.array([classes.index(c) for c in s.y])
        pi = P.argmax(1)
        ub, binv = np.unique(s.block_id.astype(str), return_inverse=True)
        order = np.argsort(binv, kind="stable")
        starts = np.r_[0, np.cumsum(np.bincount(binv, minlength=len(ub)))]
        bs = []
        for _ in range(n_boot):
            i = np.concatenate([order[starts[b]:starts[b + 1]] for b in rng.integers(len(ub), size=len(ub))])
            bs.append(macro_f1(yi[i], pi[i], k))
        folds = s.fold.to_numpy()
        conf = P.max(1)
        edges = np.linspace(0, 1, 16)
        ece = sum(((conf > a) & (conf <= b)).mean() * abs((pi[(conf > a) & (conf <= b)] == yi[(conf > a) & (conf <= b)]).mean()
                                                           - conf[(conf > a) & (conf <= b)].mean())
                  for a, b in zip(edges[:-1], edges[1:]) if ((conf > a) & (conf <= b)).any())
        per_seed.append({"seed": int(sd), "macro_f1": macro_f1(yi, pi, k), "ci_lo": float(np.percentile(bs, 2.5)),
                         "ci_hi": float(np.percentile(bs, 97.5)),
                         "fold_sd": float(pd.Series({f: macro_f1(yi[folds == f], pi[folds == f], k)
                                                     for f in np.unique(folds)}).std()) if len(np.unique(folds)) > 1 else None,
                         "accuracy": accuracy_score(yi, pi), "weighted_f1": f1_score(yi, pi, average="weighted"),
                         "kappa": cohen_kappa_score(yi, pi), "ece": float(ece)})
        if s0 is None:
            s0 = (yi, pi)
    R = pd.DataFrame(per_seed)
    yi, pi = s0
    present = sorted(set(yi) | set(pi))
    pr, rc, f1, n = precision_recall_fscore_support(yi, pi, labels=list(range(k)), zero_division=0)
    out = {"n": int(len(D) / D.seed.nunique()), "blocks": int(D.block_id.nunique()),
           "macro_f1": R.macro_f1.mean(), "macro_f1_seed_sd": R.macro_f1.std(), "ci95": [R.ci_lo.mean(), R.ci_hi.mean()],
           "accuracy": R.accuracy.mean(), "weighted_f1": R.weighted_f1.mean(), "kappa": R.kappa.mean(),
           "ece": R.ece.mean(), "fold_sd": R.fold_sd.mean() if R.fold_sd.notna().any() else None,
           "classes_scored": [classes[i] for i in present],
           "per_class": {c: {"precision": pr[i], "recall": rc[i], "f1": f1[i], "support": int(n[i])}
                         for i, c in enumerate(classes)},
           "confusion_matrix": {"labels": classes, "rows_true_cols_pred": confusion_matrix(yi, pi, labels=list(range(k))).tolist()},
           "per_seed": R.round(4).to_dict("records")}
    return out


def _round(o):
    if isinstance(o, dict):
        return {k: _round(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_round(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return round(float(o), 4)
    if isinstance(o, np.integer):
        return int(o)
    return o


def run(cfg, jobs):
    from joblib import Parallel, delayed
    m = cfg["model"]
    classes = list(cfg["benchmark"]["classes"])
    B = benchmark(cfg)
    print(f"benchmark rows with features: {len(B)}; by AOI {B.aoi.value_counts().to_dict()}", flush=True)

    sets = []   # (scheme, fold, train index, {test name: test frame})
    for f in sorted(B.fold.unique()):
        sets.append(("spatial", f"f{f}", B.index[B.fold != f], {"spatial": B[B.fold == f]}))
    tests = {f"transfer_{a}": B[B.aoi == a] for a in cfg["aois"]}
    held = set().union(*[set(t.block_id) for t in tests.values()])
    tr = B.index[(B.aoi == "outside") & ~B.block_id.isin(held)]
    sets.append(("transfer", "outside_to_inside", tr, tests))

    tasks, meta = [], []
    for arm in m["arms"]:
        cols = arm_cols(cfg, arm)
        for scheme, fold, tri, T in sets:
            Xtr = B.loc[tri, cols].to_numpy("float32")
            ytr, btr = B.loc[tri, "class"].to_numpy(), B.loc[tri, "block_id"].astype(str).to_numpy()
            Xte = {k: v[cols].to_numpy("float32") for k, v in T.items()}
            for head in m["heads"]:
                for seed in m["seeds"]:
                    tasks.append((head, seed, Xtr, ytr, btr, Xte, classes, m["n_trials"], m["calib_share"]))
                    meta.append((arm, scheme, fold, head, seed, T, len(tri)))
    print(f"{len(tasks)} fits", flush=True)
    res = Parallel(n_jobs=jobs, verbose=5, backend=os.environ.get("ETHCROP_JOBLIB_BACKEND", "loky"))(
        delayed(_task)(t) for t in tasks)

    rows, fits = [], []
    for (arm, scheme, fold, head, seed, T, ntr), (preds, info) in zip(meta, res):
        for name, Pm in preds.items():
            t = T[name]
            d = pd.DataFrame(Pm, columns=[f"p_{c}" for c in classes])
            d.insert(0, "id", t.index.to_numpy())
            d["y"], d["block_id"], d["fold"] = t["class"].to_numpy(), t.block_id.astype(str).to_numpy(), fold
            d["aoi"], d["kind"] = t.aoi.to_numpy(), t.kind.to_numpy()
            d["set"], d["arm"], d["head"], d["seed"] = name, arm, head, seed
            rows.append(d)
        fits.append({"arm": arm, "scheme": scheme, "fold": fold, "head": head, "seed": seed, "n_train": ntr, **info})
    D = pd.concat(rows, ignore_index=True)
    sp = D[D.set == "spatial"]
    D = pd.concat([D] + [sp[sp.aoi == a].assign(set=f"spatial_{a}") for a in cfg["aois"]]
                  + [sp[sp.kind == k].assign(set=f"spatial_{k}") for k in ("workbench", "labels")], ignore_index=True)
    write_protected(D, data_dir(cfg, "predictions", "oof.parquet"))

    ev = cfg["evaluation"]
    metrics = {}
    for (name, arm, head), z in D.groupby(["set", "arm", "head"]):
        metrics.setdefault(name, {}).setdefault(arm, {})[head] = score(z, classes, ev["n_boot"], ev["boot_seed"])
    # reference floors: majority class and class priors of the training data
    floors = {}
    for name, z in D[(D["arm"] == m["primary_arm"]) & (D["head"] == m["primary"])].groupby("set"):
        z0 = z[z.seed == m["seeds"][0]]
        trn = B.loc[tr] if name.startswith("transfer") else B
        maj = trn["class"].value_counts().idxmax()
        floors[name] = {"majority_class": maj, "majority_accuracy": float((z0.y == maj).mean()),
                        "majority_macro_f1": macro_f1(np.array([classes.index(c) for c in z0.y]),
                                                      np.full(len(z0), classes.index(maj)), len(classes))}
    S = json.loads(data_dir(cfg, "summary.json").read_text())
    out = {
        "benchmark": cfg["version"], "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "features": {"alphaearth": cfg["features"]["asset"], "olmoearth": cfg["features"]["olmoearth"]["store"]},
        "classes": classes, "arms": m["arms"], "primary_arm": m["primary_arm"], "primary_head": m["primary"],
        "data": {"plots_with_features": len(B), "blocks": int(B.block_id.nunique()),
                 "class_counts": B["class"].value_counts().to_dict(),
                 "by_aoi": B.aoi.value_counts().to_dict(),
                 "transfer_train_plots": int(len(tr)), "transfer_held_blocks": len(held),
                 "by_kind": B.kind.value_counts().to_dict(),
                 "class_counts_by_kind": {k: v["class"].value_counts().to_dict() for k, v in B.groupby("kind")},
                 "class_counts_by_aoi": {a: v["class"].value_counts().to_dict() for a, v in B.groupby("aoi")},
                 "label_source_by_aoi": {a: v.source.str.split("/").str[-1].value_counts().to_dict()
                                         for a, v in B[B.aoi != "outside"].groupby("aoi")},
                 "feature_mode": F.load(cfg).loc[B.index].feat_mode.value_counts().to_dict(),
                 "feature_mode_olmoearth": OE.load(cfg).loc[B.index].feat_mode.value_counts().to_dict(),
                 "build": {k: S[k] for k in ("source_rows", "unique_points", "points_conflicting_copies",
                                             "mixed_cover_dropped", "too_small_dropped", "crop_plots",
                                             "labels_candidate", "labels_not_duplicate", "labels_clean_crop",
                                             "labels_same_field_as_workbench", "labels_added",
                                             "benchmark_crop_rows", "crop_plots_with_embedding_year")}},
        "metrics": metrics, "floors": floors,
        "settings": {"heads": m["heads"], "seeds": m["seeds"], "n_trials": m["n_trials"],
                     "calib_share": m["calib_share"], "n_boot": ev["n_boot"], "block_km": cfg["benchmark"]["block_km"]},
        "environment": {"python": platform.python_version(), "machine": platform.machine(),
                        **{p: __import__(p).__version__ for p in ("numpy", "pandas", "sklearn", "scipy")}},
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "metrics.json").write_text(json.dumps(_round(out), indent=1, default=str))
    pd.DataFrame(fits).to_csv(RESULTS / "fits.csv", index=False)
    print(json.dumps(_round({k: {f"{a}/{h}": {"macro_f1": v["macro_f1"], "ci95": v["ci95"], "accuracy": v["accuracy"],
                                             "n": v["n"]} for a, hv in av.items() for h, v in hv.items()}
                             for k, av in metrics.items()}), indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=None)
    a = ap.parse_args()
    c = load_config()
    run(c, a.jobs or int(c["model"]["jobs"]))
