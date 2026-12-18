"""Fit the final model on every benchmark plot, or predict crop type for new plots.

    python -m ethcrop.predict fit                       # -> <data>/models/final_<head>.joblib
    python -m ethcrop.predict run --features F.parquet [--out P.parquet]

`fit` uses the primary arm and head and the same recipe as the evaluation (search, temperature), seed = first seed.
`run` reads a parquet with plot_id and the primary arm's feature columns (a00..a63 for E-AE) and writes plot_id, crop,
prob (calibrated top-class probability) and one p_<class> column per class.
"""
import argparse

import joblib
import numpy as np
import pandas as pd

from ethcrop import data_dir, load_config
from ethcrop.evaluate import arm_cols, benchmark
from ethcrop.model import train


def fit(cfg):
    m = cfg["model"]
    B = benchmark(cfg)
    classes = list(cfg["benchmark"]["classes"])
    cols = arm_cols(cfg, m["primary_arm"])
    proba, info = train(m["primary"], m["seeds"][0], B[cols].to_numpy("float32"), B["class"].to_numpy(),
                        B.block_id.astype(str).to_numpy(), classes, m["n_trials"], m["calib_share"])
    f = data_dir(cfg, "models", f"final_{m['primary']}.joblib")
    joblib.dump({"model": proba.model, "T": proba.T, "classes": classes, "cols": cols, "info": info, "n_train": len(B),
                 "version": cfg["version"]}, f)
    print(f"{f}: {info}")


def run(cfg, features, out):
    art = joblib.load(data_dir(cfg, "models", f"final_{cfg['model']['primary']}.joblib"))
    X = pd.read_parquet(features)
    m, classes = art["model"], art["classes"]
    p = np.full((len(X), len(classes)), 1e-9)
    p[:, [classes.index(c) for c in m.classes_]] = np.clip(m.predict_proba(X[art["cols"]].to_numpy("float32")), 1e-9, 1)
    z = np.log(p / p.sum(1, keepdims=True)) / art["T"]
    z = np.exp(z - z.max(1, keepdims=True))
    P = z / z.sum(1, keepdims=True)
    o = pd.DataFrame(P, columns=[f"p_{c}" for c in classes])
    o.insert(0, "plot_id", X.plot_id.to_numpy())
    o.insert(1, "crop", np.array(classes)[P.argmax(1)])
    o.insert(2, "prob", P.max(1).round(4))
    o.to_parquet(out, index=False)
    print(f"{out}: {len(o)} plots; {o.crop.value_counts().to_dict()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "run"])
    ap.add_argument("--features")
    ap.add_argument("--out", default="predictions.parquet")
    a = ap.parse_args()
    c = load_config()
    fit(c) if a.cmd == "fit" else run(c, a.features, a.out)
