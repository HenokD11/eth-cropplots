# ETH-CropPlots: reproducible crop-type classification for the Ethiopian highlands

Machine-learning models, reproducible training and evaluation scripts, and a benchmark dataset that classify the
main-season crop of smallholder field plots in the Ethiopian highlands (wheat, teff, sorghum, maize, other crops) from
annual satellite embeddings.

Developed at the **International Crops Research Institute for the Semi-Arid Tropics (ICRISAT)** for the **CGIAR
Sustainable Farming Science Program (SP02)**, Area of Work 01 *"Accelerating AI-Enabled Farm Advisory at Scale"*.

- Benchmark details and data access: [`DATA_CARD.md`](DATA_CARD.md)
- Model details, evaluation sets and limitations: [`MODEL_CARD.md`](MODEL_CARD.md)
- Verification of the reported results: [`results/REPRODUCIBILITY.md`](results/REPRODUCIBILITY.md)

## Overview

- **Benchmark (ETH-CropPlots v2):** 55,217 labelled fields, of which 45,964 from 2017–2025 have satellite features.
  - 26,341 surveyed, reviewer-confirmed plot polygons from ICRISAT's plot extraction workbench;
  - 28,876 harmonised Ethiopian survey and open labels.
- **Features:** three feature sets of annual satellite embeddings at 10 m, taken for each field's own year:
  - AlphaEarth Foundations (`E-AE`, 64 values; the pre-registered primary feature set);
  - OlmoEarth v1.3 (`E-2b`, 128 values);
  - both combined (`E-both`, 192 values).
- **Classifiers:** multinomial logistic regression and a one-hidden-layer MLP on each feature set, trained with
  spatial-block cross-validation, a seeded hyperparameter search and temperature calibration.
- **Scope:** crop-type classification only. Yield monitoring is not part of this repository.

## Benchmark results

Spatial 5-fold cross-validation over 1,100 blocks of 10 km (n = 45,964 fields). Mean of three seeds; 95 % block
bootstrap confidence interval in brackets. All numbers come from [`results/metrics.json`](results/metrics.json).

| Features | Model | Macro F1 [95 % CI] | Accuracy | Weighted F1 | Kappa |
|---|---|---|---:|---:|---:|
| AlphaEarth | Logistic regression (primary) | 0.567 [0.528, 0.604] | 0.764 | 0.758 | 0.573 |
| AlphaEarth | MLP | 0.634 [0.587, 0.679] | 0.793 | 0.791 | 0.633 |
| OlmoEarth | Logistic regression | 0.616 [0.578, 0.652] | 0.796 | 0.794 | 0.635 |
| OlmoEarth | MLP | 0.654 [0.611, 0.695] | 0.811 | 0.809 | 0.663 |
| Both | Logistic regression | 0.634 [0.594, 0.674] | 0.804 | 0.802 | 0.650 |
| Both | MLP | 0.666 [0.621, 0.710] | 0.814 | 0.811 | 0.668 |
| Majority class (wheat) | — | 0.145 | 0.570 | | |

Per-class F1 of the primary model: wheat 0.856, teff 0.649, sorghum 0.632, maize 0.543, other crop 0.157.

**Target zones.** In West Gojam and West Arsi, where most labels are wheat, the models do not yet reliably beat always
predicting wheat. Local labels help most: see `MODEL_CARD.md` for the per-zone and transfer results. The models are
hindcast (end-of-season) tools and are not yet suitable for operational crop maps or advisories in these zones.

Figures: [`results/figures/`](results/figures/).

## Repository layout

```
.
├── README.md              this file
├── DATA_CARD.md           benchmark sources, build steps, composition, personal data, access
├── MODEL_CARD.md          models, training recipe, all evaluation sets, intended use, limitations
├── LICENSE                MIT License
├── config.yaml            every setting; paths come from environment variables with relative defaults
├── reproduce.sh           one command: benchmark -> features -> evaluate -> figures -> final model
├── requirements.txt       pinned Python packages (Python 3.11)
├── .gitignore
├── ethcrop/
│   ├── __init__.py        config loading (environment-variable expansion) and output helpers
│   ├── benchmark.py       workbench export + harmonised labels -> plots.parquet (folds, zones, blocks)
│   ├── features.py        AlphaEarth embedding per polygon (Google Earth Engine, resumable)
│   ├── olmoearth.py       OlmoEarth v1.3 embedding per polygon (public Zarr store, resumable)
│   ├── model.py           classifiers, seeded search, temperature scaling
│   ├── evaluate.py        spatial CV (+ per-zone and per-source subsets) and zone transfer test -> results/metrics.json
│   ├── figures.py         results/figures/*.png|pdf
│   ├── predict.py         fit the final model / predict new plots
│   └── verify.py          compare two metrics.json files number by number
├── jobs/
│   └── evaluate.sbatch    the same steps as a Slurm job (optional)
└── results/
    ├── metrics.json               all reported metrics
    ├── check/metrics_reproduced.json   independent re-run (3,522 numbers, 0 differ)
    ├── fits.csv                   per-fold hyperparameters, temperatures and fit times
    ├── figures/                   benchmark composition, confusion matrix, per-class F1, macro F1 by set
    ├── REPRODUCIBILITY.md
    ├── v1/metrics.json            earlier workbench-only run (superseded)
    └── v2_alphaearth_only/metrics.json   earlier AlphaEarth-only run
```

## Setup

```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

CPU only. The evaluation fits 108 models (3 feature sets × 2 heads × 3 seeds × 6 training sets) and takes about
10–20 minutes on a many-core machine.

## Data

The benchmark labels and plot boundaries are partner survey data and are **not included** in this repository (see
[`DATA_CARD.md`](DATA_CARD.md)). To rebuild the benchmark, place the inputs under `data/` or point the environment
variables below at them:

| Variable | Default | What |
|---|---|---|
| `ETHCROP_SOURCE` | `data/workbench_plots.geojson` | workbench export GeoJSON (partner data) |
| `ETHCROP_DATA` | `outputs/eth_cropplots_v2` | output folder for plots, features, predictions and models |
| `ETHCROP_AOIS` | `data/aoi` | folder with `west_gojam.geojson` and `west_arsi.geojson` |
| `ETHCROP_LABELS` | `data/labels/labels_v4.parquet` | harmonised label table (partner data) |
| `ETHCROP_LABELS_AE` | `data/labels/alphaearth` | AlphaEarth vectors at the harmonised labels' points |
| `ETHCROP_LABELS_OE` | `data/labels/olmoearth` | OlmoEarth vectors at the harmonised labels' points |
| `ETHCROP_EE_KEY` | `keys/gee-service-account.json` | Google Earth Engine service-account key (features step only; never commit it) |
| `ETHCROP_JOBS` | `32` | parallel workers |

`data/`, `outputs/` and `keys/` are ignored by git.

## Reproduce

```bash
bash reproduce.sh            # all steps
bash reproduce.sh evaluate   # from the evaluation on (benchmark and features already built)
bash reproduce.sh check      # re-run the evaluation and compare with results/metrics.json
# optional, on a Slurm cluster:
mkdir -p logs && sbatch jobs/evaluate.sbatch evaluate
```

`reproduce.sh` fixes `PYTHONHASHSEED` and single-threaded BLAS. Every random step has a fixed seed: model seeds 0–2,
search seeds, the calibration-block draw (1000 + seed) and the bootstrap seed 0. A re-run on the same inputs and in
the same environment therefore gives the same numbers (`results/REPRODUCIBILITY.md`).

The reported metrics can be inspected directly in `results/metrics.json` without any data.

## Predict new plots

```bash
python -m ethcrop.predict fit                                   # final model on all benchmark rows
python -m ethcrop.predict run --features my_plots_features.parquet --out my_plots_crop.parquet
```

The input needs `plot_id` and `a00`…`a63`. Use `ethcrop.features` on your own polygons to get them.

## Licence and citation

- **Code:** MIT (`LICENSE`).
- **Data:** partner survey data, not redistributed (see `DATA_CARD.md`).
- **AlphaEarth Foundations embeddings:** Google DeepMind, CC BY 4.0.
- **OlmoEarth v1.3 embeddings:** Ai2, OlmoEarth Artifact License. Cite Ai2. Its use restrictions (no military,
  surveillance, policing or extractive uses) apply to anything derived from these features.

Please cite:

> Desalegn, H. et al. 2026. *Machine Learning Models for Crop-Type Classification and Yield Monitoring: Reproducible
> Training Scripts and Benchmark Datasets. Part 1: Crop-type classification of smallholder plots in the Ethiopian
> highlands.* Hyderabad, India: ICRISAT.
