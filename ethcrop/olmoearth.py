"""OlmoEarth v1.3 annual embeddings (Ai2, precomputed; 128-d, 10 m, 2017-2025) per benchmark row.

Called by `python -m ethcrop.features`. Source: the public Zarr store s3://olmoearth/olmoearth-v1-3-embeddings/
embeddings.zarr on data.source.coop (anonymous reads; nothing is uploaded). int8 values are dequantised as
(|q| / 127.5) ** 2 * sign(q); -128 is nodata. Licence: OlmoEarth Artifact License (cite Ai2; its use restrictions
apply to derived outputs).

  workbench plots     mean over the 10 m pixels whose centres fall inside the polygon, for the plot's own year;
                      a polygon with no pixel centre inside uses the pixel under its representative point
                      (feat_mode "point"). One file per UTM zone and year; finished files are skipped.
  harmonised labels   mean of the vectors the GeoAI crop-type track already sampled at each label's points
                      (paths.labels_olmoearth), for the label's own year (feat_mode "label_points").
Output (not redistributed): <data>/features/olmoearth_*.parquet with plot_id, year, feat_mode, e000..e127.
"""
import glob
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from ethcrop import data_dir, write_protected

COLS = [f"e{i:03d}" for i in range(128)]
CHUNK = 256


def dequantize(q):
    v = np.where(q == -128, np.nan, q).astype("float32")
    return (np.abs(v) / 127.5) ** 2.0 * np.sign(v)


def _rows(cfg, kind):
    P = pd.read_parquet(data_dir(cfg, "plots.parquet"))
    P = P[(P.level0 == "crop") & P.embedding_year]
    return P[P.source == "workbench"] if kind == "workbench" else P[P.source != "workbench"]


def labels(cfg):
    P = _rows(cfg, "labels")[["plot_id", "label_id", "year"]]
    parts = glob.glob(f"{cfg['paths']['labels_olmoearth']}/zone=*/year=*/part-*.parquet")
    e = pd.concat([pd.read_parquet(f, columns=["point_id", "label_id", "year", "emb_q", "nodata"]) for f in parts])
    e = e[~e.nodata & e.label_id.isin(P.label_id)].drop_duplicates(["point_id", "year"])
    e = e.merge(P, on=["label_id", "year"])
    V = pd.DataFrame(dequantize(np.stack(e.emb_q.values)), columns=COLS)
    V["plot_id"] = e.plot_id.values
    V = P[["plot_id", "year"]].merge(V.groupby("plot_id").mean().reset_index(), on="plot_id")
    V.insert(2, "feat_mode", "label_points")
    write_protected(V, data_dir(cfg, "features", "olmoearth_labels.parquet"))
    print(f"OlmoEarth, harmonised labels: {len(P)}, with vectors: {len(V)}", flush=True)


def _open(cfg):
    import zarr
    from obstore.store import S3Store
    o = cfg["features"]["olmoearth"]
    zarr.config.set({"array.sharding_coalesce_max_gap_bytes": 0})
    s3 = S3Store.from_url(o["store"], endpoint=o["endpoint"], skip_signature=True)
    return zarr.open_group(zarr.storage.ObjectStore(s3, read_only=True), mode="r")


def _pixels(g, grp):
    """(plot_id, row, col, mode) of every pixel centre inside each polygon of `g` (EPSG:4326 GeoDataFrame)."""
    import shapely
    a, _, c, _, e, f = grp.attrs["spatial:transform"]
    u = g.to_crs(grp.attrs["proj:code"])
    out = []
    for pid, geom in zip(u.plot_id, u.geometry):
        x0, y0, x1, y1 = geom.bounds
        cols = np.arange(int((x0 - c) // a), int((x1 - c) // a) + 1)
        rows = np.arange(int((y1 - f) // e), int((y0 - f) // e) + 1)
        cc, rr = np.meshgrid(cols, rows)
        inside = shapely.contains_xy(geom, c + a * (cc + 0.5), f + e * (rr + 0.5))
        if inside.any():
            out.append(pd.DataFrame({"plot_id": pid, "row": rr[inside], "col": cc[inside], "mode": "polygon"}))
        else:
            p = geom.representative_point()
            out.append(pd.DataFrame({"plot_id": [pid], "row": [int((p.y - f) // e)], "col": [int((p.x - c) // a)],
                                     "mode": ["point"]}))
    return pd.concat(out, ignore_index=True)


def workbench(cfg, workers=16):
    import geopandas as gpd
    import shapely
    P = _rows(cfg, "workbench")
    g = gpd.GeoDataFrame(P[["plot_id", "year"]], geometry=shapely.from_wkb(P.geometry.values), crs=4326)
    g["zone"] = ((g.geometry.representative_point().x + 180) // 6 + 1).astype(int)
    root = None
    for (zn, yr), gz in g.groupby(["zone", "year"]):
        f = data_dir(cfg, "features", f"olmoearth_workbench_z{zn}_{yr}.parquet")
        if f.exists():
            continue
        root = root or _open(cfg)
        grp = root[f"utm{zn:02d}"]
        emb, t = grp["embeddings"], list(grp["time"][:]).index(int(yr))
        px = _pixels(gz, grp)
        px["chunk"] = list(zip(px.row // CHUNK, px.col // CHUNK))
        t0 = time.time()

        def read(item):
            (cr, cc), d = item
            r0, c0 = int(cr) * CHUNK, int(cc) * CHUNK
            for attempt in range(6):
                try:
                    blk = np.asarray(emb[t, :, r0:r0 + CHUNK, c0:c0 + CHUNK])            # 128 x 256 x 256
                    return d.index.to_numpy(), blk[:, d.row.values - r0, d.col.values - c0].T
                except Exception:                                                     # network: back off
                    if attempt == 5:
                        raise
                    time.sleep(min(60, 2 ** attempt))
        Q = np.full((len(px), 128), -128, dtype=np.int8)
        with ThreadPoolExecutor(workers) as ex:
            for idx, vals in ex.map(read, list(px.groupby("chunk"))):
                Q[idx] = vals
        px = px[(Q != -128).any(axis=1)]
        V = pd.DataFrame(dequantize(Q[px.index.to_numpy()]), columns=COLS)
        V["plot_id"] = px.plot_id.values
        V = V.groupby("plot_id").mean()
        mode = px.groupby("plot_id")["mode"].first()
        out = gz[["plot_id", "year"]].set_index("plot_id").join(mode.rename("feat_mode")).join(V)
        out["feat_mode"] = out.feat_mode.fillna("nodata")
        write_protected(out.reset_index(), f)
        print(f"{f.name}: {len(gz)} plots, {int(out.feat_mode.eq('polygon').sum())} polygon, "
              f"{int(out.feat_mode.eq('point').sum())} point, {int(out.feat_mode.eq('nodata').sum())} nodata, "
              f"{px.chunk.nunique()} chunks, {time.time() - t0:.0f} s", flush=True)


def load(cfg):
    """All OlmoEarth feature files: DataFrame indexed by plot_id with e000..e127 (nodata rows dropped)."""
    fs = sorted(data_dir(cfg, "features", "x").parent.glob("olmoearth_*.parquet"))
    F = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    return F[F.feat_mode != "nodata"].set_index("plot_id")
