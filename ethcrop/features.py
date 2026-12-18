"""Satellite-embedding features per plot: AlphaEarth (here) and OlmoEarth (ethcrop.olmoearth), for the plot's own year.

    python -m ethcrop.features [--workers 4]

Harmonised labels (source other than "workbench"): the AlphaEarth vectors the GeoAI crop-type track already sampled
at each label's points (one point, or points inside a label polygon), averaged per label, for the label's own year.
No Earth Engine request; written to <data>/features/alphaearth_labels.parquet with feat_mode "label_points".

Workbench plots:
Earth Engine (service account in config paths.ee_key): for each year, the annual mosaic of
GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL is reduced over the plot polygons with an area-weighted mean at 10 m. A polygon
with no valid pixel (very small or on a gap) is then sampled at its representative point; feat_mode records which.
Plot boundaries are sent to Google Earth Engine (same as the GeoAI crop-type track's label sampling).
Output (not redistributed): <data>/features/alphaearth_<year>_<chunk>.parquet with plot_id, year, feat_mode, a00..a63.
Finished chunks are skipped, so a stopped run resumes.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import shapely

from ethcrop import data_dir, load_config, write_protected

BANDS = [f"A{i:02d}" for i in range(64)]


def _ee(cfg):
    import ee
    import json
    key = cfg["paths"]["ee_key"]
    sa = json.load(open(key))["client_email"]
    ee.Initialize(ee.ServiceAccountCredentials(sa, key), project=json.load(open(key))["project_id"])
    return ee


def _chunk(ee, cfg, year, rows):
    img = (ee.ImageCollection(cfg["features"]["asset"]).filterDate(f"{year}-01-01", f"{year + 1}-01-01")
           .mosaic().select(BANDS))
    scale = cfg["features"]["scale_m"]

    def fc(geoms):
        return ee.FeatureCollection([ee.Feature(ee.Geometry(shapely.geometry.mapping(g)), {"plot_id": p})
                                     for p, g in geoms])
    polys = [(p, shapely.from_wkb(w)) for p, w in zip(rows.plot_id, rows.geometry)]
    got = img.reduceRegions(collection=fc(polys), reducer=ee.Reducer.mean(), scale=scale).getInfo()
    out = {f["properties"]["plot_id"]: ("polygon", f["properties"]) for f in got["features"]
           if f["properties"].get("A00") is not None}
    miss = [(p, g.representative_point()) for p, g in polys if p not in out]
    if miss:
        got = img.sampleRegions(collection=fc(miss), scale=scale, geometries=False).getInfo()
        out.update({f["properties"]["plot_id"]: ("point", f["properties"]) for f in got["features"]
                    if f["properties"].get("A00") is not None})
    recs = [{"plot_id": p, "year": year, "feat_mode": m, **{f"a{i:02d}": float(v[b]) for i, b in enumerate(BANDS)}}
            for p, (m, v) in out.items()]
    lost = [p for p, _ in polys if p not in out]
    recs += [{"plot_id": p, "year": year, "feat_mode": "nodata"} for p in lost]
    return pd.DataFrame(recs)


def labels(cfg):
    import glob
    P = pd.read_parquet(data_dir(cfg, "plots.parquet"), columns=["plot_id", "source", "label_id", "year", "level0",
                                                                   "embedding_year"])
    P = P[(P.source != "workbench") & (P.level0 == "crop") & P.embedding_year]
    parts = glob.glob(f"{cfg['paths']['labels_alphaearth']}/year=*/part-*.parquet")
    a = pd.concat([pd.read_parquet(f, columns=["point_id", "label_id", "year", "emb", "nodata"]) for f in parts])
    a = a[~a.nodata & a.label_id.isin(P.label_id)].drop_duplicates(["point_id", "year"])
    a = a.merge(P[["label_id", "year", "plot_id"]], on=["label_id", "year"])        # the label's own year
    V = pd.DataFrame(np.stack(a.emb.values).astype("float64"), columns=[f"a{i:02d}" for i in range(64)])
    V["plot_id"] = a.plot_id.values
    V = V.groupby("plot_id").mean().reset_index()
    V = P[["plot_id", "year"]].merge(V, on="plot_id")
    V.insert(2, "feat_mode", "label_points")
    write_protected(V, data_dir(cfg, "features", "alphaearth_labels.parquet"))
    print(f"harmonised labels: {len(P)}, with AlphaEarth vectors: {len(V)}", flush=True)


def run(cfg, workers=4):
    from ethcrop import olmoearth
    labels(cfg)
    olmoearth.labels(cfg)
    olmoearth.workbench(cfg, workers=16)
    P = pd.read_parquet(data_dir(cfg, "plots.parquet"))
    P = P[(P.source == "workbench") & (P.level0 == "crop") & P.embedding_year]
    n = cfg["features"]["chunk"]
    jobs = []
    for y, g in P.sort_values("plot_id").groupby("year"):
        for k in range(0, len(g), n):
            f = data_dir(cfg, "features", f"alphaearth_{y}_{k // n:03d}.parquet")
            if not f.exists():
                jobs.append((y, g.iloc[k:k + n], f))
    print(f"{len(P)} plots, {len(jobs)} chunks to fetch", flush=True)
    if not jobs:
        return
    ee = _ee(cfg)

    def one(j):
        y, rows, f = j
        for attempt in range(4):
            try:
                d = _chunk(ee, cfg, int(y), rows)
                write_protected(d, f)
                return f"{f.name}: {(d.feat_mode == 'polygon').sum()} polygon, {(d.feat_mode == 'point').sum()} point, " \
                       f"{(d.feat_mode == 'nodata').sum()} nodata"
            except Exception as e:     # transient EE errors (rate limits, timeouts): retry with backoff
                import time
                time.sleep(20 * (attempt + 1))
                err = e
        raise RuntimeError(f"{f.name}: {err}")
    with ThreadPoolExecutor(workers) as ex:
        for msg in ex.map(one, jobs):
            print(msg, flush=True)


def load(cfg):
    """All AlphaEarth feature files: DataFrame indexed by plot_id with a00..a63 (nodata rows dropped) and feat_mode."""
    fs = sorted(data_dir(cfg, "features", "x").parent.glob("alphaearth_*.parquet"))
    F = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    return F[F.feat_mode != "nodata"].set_index("plot_id")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    run(load_config(), ap.parse_args().workers)
