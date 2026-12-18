"""Build the ETH-CropPlots benchmark: workbench plots plus the harmonised Ethiopian labels.

    python -m ethcrop.benchmark

Reads (1) the workbench GeoJSON (one reviewed SAM2 field boundary per surveyed GPS point, with the crop from the
survey or from an expert) and (2) the harmonised Ethiopian labels of the GeoAI crop-type track (EiA, CropCut, DST and
other survey points and plots, EthCT2020, WorldCereal). Writes to <data>/:
  plots.parquet        every usable plot or label: plot_id, source, crop, class, year, aoi, block_id, fold, geometry
  summary.json         counts per step, class x year, class x AOI, class x source (no locations)
Rules for the workbench plots:
  * Personal and administrative survey fields (names, phone numbers, age, sex, village, enumerator, expert) are never
    read: only the columns in KEEP are loaded.
  * A point re-assigned to several reviewers appears more than once: copies that agree on the crop collapse to the
    best-status, latest copy; points whose copies disagree are dropped.
  * Plots with no boundary, an unconfirmed boundary, mixed cover, or under min_area_ha are dropped (counted).
  * plot_id = first 12 hex of sha1(id_salt + ":" + point_id): stable, not reversible to the survey id.
Rules for the harmonised labels:
  * Ethiopian labels of `label_sources` with no QA flag, a crop label and no mixed cover. The earlier workbench export
    (`superseded_source`) is left out: the workbench export above replaces it. A label the track marked as a
    duplicate of a row of that export takes its place (one per duplicate group).
  * A label within dedup_m of a workbench plot of the same year is the same field and is dropped.
  * plot_id = first 12 hex of sha1(id_salt + ":label:" + label_id).
For both: block_id = 10 km cell of the centroid in EPSG:6933; fold = GroupKFold(5) over blocks of all rows
(deterministic order); aoi = GeoAI AOI polygon that contains the centroid (west_gojam, west_arsi) or "outside".
"""
import hashlib
import json

import geopandas as gpd
import numpy as np
import pandas as pd

from ethcrop import data_dir, load_config, write_protected

KEEP = ["point_id", "assignment_status", "crop", "crop_source", "year", "area_ha", "boundary_confirmed",
        "mixed_cover", "qa_flags", "submitted_at", "approved_at", "delineator", "prompt_mode", "edited"]


def _truthy(v):
    """True for True, 1, 1.0, "true" (GeoJSON booleans arrive as bool, float or str)."""
    return str(v).strip().lower() in ("true", "1", "1.0")


def _class(crop, b):
    if crop in b["classes"]:
        return crop, "crop"
    if crop in b["other_crop"]:
        return "other_crop", "crop"
    if crop in b["not_crop"]:
        return None, "not_crop"
    return None, "unknown"


def _blocks_aoi(cfg, g):
    """block_id (10 km cell, EPSG:6933), lon/lat and aoi from each row's representative point."""
    cen = g.geometry.representative_point()
    eq = cen.to_crs(6933)
    km = cfg["benchmark"]["block_km"] * 1000
    g["block_id"] = np.floor(eq.x / km).astype(int).astype(str) + "_" + np.floor(eq.y / km).astype(int).astype(str)
    g["lon"], g["lat"] = cen.x.round(6), cen.y.round(6)
    g["aoi"] = "outside"
    for a in cfg["aois"]:
        poly = gpd.read_file(f"{cfg['paths']['aois']}/{a}.geojson").to_crs(4326).union_all()
        g.loc[cen.within(poly), "aoi"] = a
    return g


def labels(cfg, wb):
    """Harmonised labels not already in the workbench plots `wb` (GeoDataFrame, EPSG:4326)."""
    import shapely
    b = cfg["benchmark"]
    n = {}
    L = pd.read_parquet(cfg["paths"]["labels"])
    L = L[L.country == "ETH"]
    src = L.set_index("label_id").source
    L = L[L.source.isin(b["label_sources"])]
    n["labels_candidate"] = len(L)
    # keep group representatives; a duplicate of a superseded-export row stands in for it (one per group)
    sup = L.dup_of.map(src).eq(b["superseded_source"])
    L = pd.concat([L[L.dup_of.isna()], L[sup].sort_values("label_id").drop_duplicates("dup_of")])
    n["labels_not_duplicate"] = len(L)
    L = L[(L.qa_flags.fillna("") == "") & (L.level0 == "crop") & L.crop.notna() & ~L.mixed.fillna(False).astype(bool)
          & L.year.notna()]
    n["labels_clean_crop"] = len(L)
    g = gpd.GeoDataFrame(L, geometry=shapely.from_wkb(L.geometry.values), crs=4326)
    g["year"] = g.year.astype(int)
    # same field as a workbench plot of the same year -> keep the workbench plot
    pt = gpd.GeoDataFrame(g[["year"]], geometry=g.geometry.representative_point().to_crs(6933))
    w = gpd.GeoDataFrame(wb[["year"]], geometry=wb.geometry.to_crs(6933).buffer(b["dedup_m"]))
    hit = gpd.sjoin(pt, w, predicate="within")
    same = hit.index[hit.year_left == hit.year_right].unique()
    n["labels_same_field_as_workbench"] = len(same)
    g = g.drop(same)
    g["area_ha"] = (g.to_crs(6933).area / 1e4).round(4).where(g.geom_type.isin(["Polygon", "MultiPolygon"]))
    g["plot_id"] = [hashlib.sha1(f"{cfg['id_salt']}:label:{i}".encode()).hexdigest()[:12] for i in g.label_id]
    g["source"] = g.source + "/" + g.sub_source.fillna("")
    g["label_source"] = g.label_source.fillna("survey")
    return g, n


def build(cfg):
    b = cfg["benchmark"]
    n = {}
    g = gpd.read_file(cfg["paths"]["source"], columns=KEEP)
    n["source_rows"] = len(g)
    g = g[g.geometry.notna() & ~g.geometry.is_empty]
    n["with_geometry"] = len(g)

    # one row per point: drop points whose copies disagree on the crop, keep the best copy of the rest
    k = g.groupby("point_id").crop.nunique()
    conflict = set(k[k > 1].index)
    n["points_conflicting_copies"] = len(conflict)
    g = g[~g.point_id.isin(conflict)].copy()
    g["_rank"] = g.assignment_status.map({s: i for i, s in enumerate(b["status_rank"])}).fillna(9)
    g = g.sort_values(["point_id", "_rank", "approved_at", "submitted_at"], ascending=[True, True, False, False])
    g = g.drop_duplicates("point_id").drop(columns="_rank")
    n["unique_points"] = len(g)

    g = g[g.boundary_confirmed.map(_truthy)]
    n["boundary_confirmed"] = len(g)
    mixed = g.mixed_cover.map(_truthy)
    n["mixed_cover_dropped"] = int(mixed.sum())
    g = g[~mixed]
    g["geometry"] = g.geometry.make_valid()
    g = g[g.geom_type.isin(["Polygon", "MultiPolygon"])]
    eq = g.to_crs(6933)
    g["area_ha"] = (eq.area / 1e4).round(4)
    small = g.area_ha < b["min_area_ha"]
    n["too_small_dropped"] = int(small.sum())
    g, eq = g[~small].copy(), eq[~small]
    g = g[g.year.notna()]
    g["year"] = g.year.astype(int)
    n["with_year"] = len(g)

    cl = g.crop.map(lambda c: _class(c, b))
    g["class"] = [c for c, _ in cl]
    g["level0"] = [l for _, l in cl]
    n["level0"] = g.level0.value_counts().to_dict()

    g["plot_id"] = [hashlib.sha1(f"{cfg['id_salt']}:{p}".encode()).hexdigest()[:12] for p in g.point_id]
    g["source"], g["label_source"] = "workbench", g.crop_source
    wb_crop = g[g.level0 == "crop"]
    n["crop_plots"] = len(wb_crop)
    n["workbench_crop_plots_by_year"] = wb_crop.year.value_counts().sort_index().to_dict()

    h, nl = labels(cfg, wb_crop)
    n.update(nl)
    cl = h.crop.map(lambda c: _class(c, b))
    h["class"], h["level0"] = [c for c, _ in cl], [l for _, l in cl]
    n["labels_not_crop_or_unknown"] = int((h.level0 != "crop").sum())
    h = h[h.level0 == "crop"]
    n["labels_added"] = len(h)

    cols = ["plot_id", "source", "crop", "class", "level0", "year", "area_ha", "label_source", "geometry"]
    g = gpd.GeoDataFrame(pd.concat([g[cols + ["assignment_status", "qa_flags", "prompt_mode", "edited"]],
                                    h[cols + ["label_id"]]], ignore_index=True), crs=4326)
    g = _blocks_aoi(cfg, g)
    yr = cfg["features"]["years"]
    g["embedding_year"] = g.year.between(yr[0], yr[1])

    # folds over blocks of all rows: every block (and every plot in it) is tested exactly once
    from sklearn.model_selection import GroupKFold
    g = g.sort_values("plot_id").reset_index(drop=True)
    g["fold"] = -1
    for f, (_, te) in enumerate(GroupKFold(b["n_folds"]).split(g, groups=g.block_id)):
        g.loc[te, "fold"] = f

    out = g[["plot_id", "source", "label_id", "crop", "class", "level0", "year", "embedding_year", "aoi", "block_id",
             "fold", "area_ha", "lon", "lat", "label_source", "assignment_status", "qa_flags", "prompt_mode", "edited",
             "geometry"]]
    out = out.assign(geometry=out.geometry.to_wkb())
    write_protected(pd.DataFrame(out), data_dir(cfg, "plots.parquet"))

    t = out[(out.level0 == "crop")]
    n["benchmark_crop_rows"] = len(t)
    n["crop_plots_with_embedding_year"] = int(t.embedding_year.sum())
    n["class_by_source"] = pd.crosstab(t["class"], t.source.str.split("/").str[0]).to_dict()
    n["class_by_year"] = pd.crosstab(t["class"], t.year).to_dict()
    n["class_by_aoi"] = pd.crosstab(t["class"], t.aoi).to_dict()
    n["blocks"] = int(t.block_id.nunique())
    n["fold_sizes"] = t.fold.value_counts().sort_index().to_dict()
    n["label_source"] = t.label_source.value_counts().to_dict()
    n["area_ha_quantiles"] = t[t.source == "workbench"].area_ha.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(4).to_dict()
    f = data_dir(cfg, "summary.json")
    f.write_text(json.dumps(n, indent=1, default=str))
    f.chmod(0o640)
    print(json.dumps({k: v for k, v in n.items() if not isinstance(v, dict)}, indent=1))
    return out


if __name__ == "__main__":
    build(load_config())
