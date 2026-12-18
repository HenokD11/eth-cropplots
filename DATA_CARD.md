# Data card: ETH-CropPlots v2

Crop-type labels for smallholder fields in the Ethiopian highlands, with AlphaEarth and OlmoEarth satellite embeddings
and fixed spatial folds. The benchmark joins two sources:

- surveyed field boundaries from ICRISAT's plot extraction workbench;
- the harmonised Ethiopian labels of the GeoAI crop-type track.

It is built by `python -m ethcrop.benchmark` and `python -m ethcrop.features`. All counts below come from
`<data>/summary.json` and `results/metrics.json`.

## Summary

| | |
|---|---|
| Version | `eth_cropplots_v2`, built 2026-12-18 (v1 held the workbench plots only) |
| Unit | one field: a reviewed plot polygon (workbench), or a survey point or plot (harmonised labels) |
| Geography | Ethiopia, mainly the highlands of Amhara, Oromia, Central Ethiopia and South Ethiopia. 847 rows with features lie inside the GeoAI West Gojam area and 1,187 inside West Arsi. |
| Years | Survey years 1986–2026. Features exist for 2017–2025. |
| Classes | wheat, teff, sorghum, maize, other_crop (barley, faba bean, chickpea, finger millet, potato and other annual crops) |
| Rows | 55,217 crop rows (26,341 workbench plots + 28,876 harmonised labels); 45,964 with features (2017–2025) |
| Features | Two annual embeddings for the row's own year, 10 m: AlphaEarth Foundations (`GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`, 64 bands) and OlmoEarth v1.3 (Ai2's published embeddings, 128 bands). Workbench plots: mean over the polygon (AlphaEarth area-weighted; OlmoEarth over the pixel centres inside it, or the pixel at an interior point for 26 plots smaller than a pixel). Harmonised labels: mean of the vectors at the label's sample points. |
| Folds | 5 folds over 10 km blocks (EPSG:6933), assigned over all rows. 1,232 blocks hold crop rows; 1,100 of them hold rows with features. |
| Licence | **Not yet released.** Most labels are partner survey data. See "Access" below. |

## Source 1: plot extraction workbench

1. **Field survey.** Enumerators recorded a GPS point and the crop for each plot, in several Ethiopian survey
   campaigns.
2. **Plot extraction workbench** (ICRISAT).
   - For each point, SAM2 proposes a field boundary on sub-metre basemap imagery.
   - Reviewers accept, edit or redraw the boundary, confirm it, and label or check the crop.
3. **Export.** `approved_in_progress_submitted_plots_20261208_1308` (8 December 2026) has 32,316 rows: 31,928
   submitted, 302 approved and 86 in progress.
4. **Build steps**, with the number of rows or points left:

   | Step | Rows or points |
   |---|---|
   | Source rows | 32,316 |
   | With a geometry | 32,291 |
   | Unique points after collapsing re-assigned copies (812 points dropped because their copies disagree on the crop) | 27,456 |
   | Boundary confirmed by a reviewer | 27,278 |
   | Mixed cover removed | −219 |
   | Polygons under 0.01 ha removed | −537 |
   | With a survey year | 26,397 |
   | Crop plots (54 non-crop and 2 unknown labels set aside) | 26,341 |

5. **Labels.** The crop is the farmer's survey answer for 15,999 plots and an expert label for 10,342.
6. **Plot size.** Median 0.0734 ha; deciles 0.0238 ha (10 %) and 0.2089 ha (90 %).

## Source 2: harmonised Ethiopian labels (GeoAI crop-type track, `labels_v4`)

`labels_v4` harmonises crop names, years, seasons and positions across sources and flags duplicates and suspect
labels. The Ethiopian sources used here are:

- **Partner survey points and plots:** EiA 2021–2025, CropCut (wheat, teff, sorghum), DST trial records, AcidSoil and
  a 2022 survey.
- **Open datasets:** EthCT2020 (CC BY 4.0) and WorldCereal reference-data collections.

| Step | Labels |
|---|---|
| Ethiopian labels from these sources | 48,865 |
| One per duplicate group | 44,904 |
| No QA flag of the track; crop label; not mixed cover; year known | 36,966 |
| Same field as a workbench plot of the same year (within 20 m) — dropped, the workbench plot is kept | −8,066 |
| Not a crop-type label (24) removed | 28,876 |

**Superseded export.** The track also holds an earlier workbench export (`eth_fields_2026`, 19,565 polygons). It is
left out, because the 8 December export replaces it. Where the track had marked a survey label as a duplicate of a
row in that earlier export, the survey label stands in for it, one per duplicate group.

**Features.** All 28,267 harmonised labels from 2017–2025 have AlphaEarth and OlmoEarth vectors. The GeoAI track had
already sampled both at the label points, so no new request was made for them. Every row with AlphaEarth features
also has OlmoEarth features, so all models use the same 45,964 rows.

## Composition (rows with features)

| Class | Workbench plots | Harmonised labels | Total |
|---|---|---|---|
| wheat | 8,716 | 17,468 | 26,184 |
| teff | 6,064 | 8,599 | 14,663 |
| sorghum | 1,970 | 956 | 2,926 |
| maize | 880 | 874 | 1,754 |
| other_crop | 67 | 370 | 437 |
| **Total** | **17,697** | **28,267** | **45,964** |

**By year:** 2017 961, 2018 238, 2019 239, 2020 2,840, 2021 735, 2022 10,421, 2023 163, 2024 10,227, 2025 20,140.
Another 8,400 workbench plots from 2026 have no features until the 2026 embedding layers are published.

**Inside the target areas:**

| Area | Rows | Blocks | Classes | Sources |
|---|---|---|---|---|
| West Gojam | 847 | 18 | wheat 707, maize 110, teff 16, other crop 14 | 522 workbench plots; CropCut wheat, EthCT2020, DST and a 2022 survey |
| West Arsi | 1,187 | 41 | wheat 1,107, other crop 59, teff 12, maize 9 | CropCut wheat, EthCT2020, EiA, DST and a 2022 survey |

## Files (not included in this repository; stored with owner-only permissions)

| File | Content |
|---|---|
| `plots.parquet` | `plot_id`, `source`, `label_id`, `crop`, `class`, `level0`, `year`, `embedding_year`, `aoi`, `block_id`, `fold`, `area_ha`, `lon`, `lat`, `label_source`, `assignment_status`, `qa_flags`, `prompt_mode`, `edited`, `geometry` (WKB, EPSG:4326) |
| `features/alphaearth_<year>_<k>.parquet` | workbench plots: `plot_id`, `year`, `feat_mode`, `a00`…`a63` |
| `features/alphaearth_labels.parquet` | harmonised labels, same columns |
| `features/olmoearth_workbench_z<utm zone>_<year>.parquet` | workbench plots: `plot_id`, `year`, `feat_mode`, `e000`…`e127` |
| `features/olmoearth_labels.parquet` | harmonised labels, same columns |
| `predictions/oof.parquet` | out-of-fold and transfer-test probabilities per row (no coordinates) |
| `summary.json` | counts for every build step (no coordinates) |

**Identifiers.**

- `plot_id` is the first 12 hex characters of `sha1("eth_cropplots_v1:" + survey point id)` for workbench plots, and
  `sha1("eth_cropplots_v1:label:" + label id)` for harmonised labels.
- The v1 salt is kept, so workbench plot ids, and the features fetched for them, are the same as in v1.

## Personal data

- **Never read.** The workbench export holds personal and enumerator fields: phone numbers, sex, age, village names,
  enumerator and reviewer names. The builder never reads those columns.
- **Not stored.** The harmonised label table holds no personal fields.
- **Locations.** Plot polygons and survey points still locate individual farms. They are therefore personal data in
  context, and are not released without the data owners' agreement.

## Access

- **Data owners.** The workbench survey labels and the EiA, CropCut, DST, AcidSoil and survey labels belong to
  ICRISAT's Ethiopian partners and field campaigns. They are for training and validation only and are not
  published.
- **Open labels.** EthCT2020 is CC BY 4.0. The WorldCereal collections carry their own licences.
- **Features.** AlphaEarth embeddings are CC BY 4.0 (Google DeepMind). OlmoEarth v1.3 embeddings are under the
  OlmoEarth Artifact License (Ai2): cite Ai2 (Team OlmoEarth et al. 2026, "OlmoEarth v1.3 Embeddings", Allen
  Institute for AI), pass the licence on, and keep its restrictions on anything derived (no military, surveillance,
  policing or extractive uses).
- **What can be released now:**
  - the code;
  - the counts above;
  - the fold assignment keyed by `plot_id`;
  - the out-of-fold predictions without coordinates.
- **What needs the data owners' agreement:** releasing polygons, points and labels as an open dataset. That agreement
  is an open item.

## Known limitations

- **Two feature types.** Workbench plots use a polygon mean; harmonised labels use the vectors at their sample
  points. The model card reports scores for each group separately.
- **Target areas.** They hold few rows other than wheat: 847 rows in West Gojam and 1,187 in West Arsi, mostly wheat
  from a crop-cut campaign.
- **Years.** 2022, 2024 and 2025 hold 89 % of the rows with features.
- **Imbalance.** `other_crop` has 437 rows, and mixes many crops.
- **Label quality.**
  - Survey crops were not all re-checked by an expert.
  - Workbench points with conflicting labels were removed, not resolved.
  - Harmonised labels with any QA flag were removed: suspect position, year or label conflict.
- **Boundaries.** SAM2 boundaries are estimates. The median workbench plot is about seven 10 m pixels.
- **Season.** Labels are main-season (Meher) crops in almost every case. Annual embeddings summarise the whole year.
