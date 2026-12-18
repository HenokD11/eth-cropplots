# Model card: ETH-CropPlots crop-type classifier v2

Every number below is copied from `results/metrics.json` (run of 2026-12-18). The
independent re-run is recorded in `results/REPRODUCIBILITY.md`.

## What it does

Given a field in the Ethiopian highlands and its year (2017–2025), the model predicts the main-season crop as one of
**wheat, teff, sorghum, maize, other_crop**. It also returns a calibrated probability for each class.

## How it works

**Inputs: three feature sets**, the arms of the GeoAI crop-type track. Each is an annual embedding of the field's own
year, condensing a year of optical, radar and other observations into one vector per 10 m pixel.

| Arm | Features | Source |
|---|---|---|
| `E-AE` | AlphaEarth Foundations, 64 values | Google DeepMind, `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL` |
| `E-2b` | OlmoEarth v1.3, 128 values | Ai2, public Zarr store of precomputed embeddings |
| `E-both` | both, 192 values | |

- For workbench plots, the input is averaged over the polygon.
- For harmonised labels, it is averaged over the label's sample points.

**Training data.** ETH-CropPlots v2 (`DATA_CARD.md`): 45,964 labelled fields, each with both embeddings.

- 17,697 reviewed workbench plots;
- 28,267 harmonised survey and open labels.

**Classifiers ("heads"), on every arm:**

- (a) standardised multinomial logistic regression;
- (b) a one-hidden-layer MLP.

**Primary model.** Logistic regression on AlphaEarth (`E-AE`), fixed in advance: it was the GeoAI track's best model
in a zone without local labels, and it drives the platform's current crop maps. The majority-class floors, the final
model and the confusion-matrix figure use it.

**Training recipe** (ported unchanged from the GeoAI track, `ethcrop/model.py`):

- a seeded random search of 20 settings, each scored by macro F1 in an inner 3-fold CV grouped by 10 km block;
- the best setting is refit without a seeded 15 % of the training blocks, and a temperature is fitted on those blocks
  for calibration;
- seeds 0, 1 and 2.

**Final model.** `final_logreg.joblib` is the primary model trained on all 45,964 rows. Chosen setting: C = 100, no
class weights; temperature 1.091.

## Evaluation

**Macro F1 by evaluation set**, mean of three seeds. LR = logistic regression.

| Evaluation set | n | AlphaEarth LR (primary) | AlphaEarth MLP | OlmoEarth LR | OlmoEarth MLP | Both LR | Both MLP |
|---|---|---|---|---|---|---|---|
| Spatial CV, all rows | 45,964 | 0.567 | 0.634 | 0.616 | 0.654 | 0.634 | 0.666 |
| Spatial CV, workbench plots | 17,697 | 0.548 | 0.596 | 0.583 | 0.620 | 0.606 | 0.622 |
| Spatial CV, harmonised labels | 28,267 | 0.559 | 0.638 | 0.617 | 0.661 | 0.632 | 0.672 |
| Spatial CV, West Gojam rows | 847 | 0.449 | 0.482 | 0.508 | 0.522 | 0.529 | 0.554 |
| Spatial CV, West Arsi rows | 1,187 | 0.322 | 0.341 | 0.280 | 0.264 | 0.306 | 0.283 |
| Transfer, West Gojam | 847 | 0.326 | 0.201 | 0.343 | 0.318 | 0.358 | 0.286 |
| Transfer, West Arsi | 1,187 | 0.309 | 0.327 | 0.274 | 0.285 | 0.285 | 0.308 |

**Primary model in detail**, with the majority-class (always wheat) floor:

| Evaluation set | Macro F1 [95 % CI] | Accuracy | Kappa | Majority-class accuracy |
|---|---|---|---|---|
| Spatial CV, all rows | 0.567 [0.528, 0.604] | 0.764 | 0.573 | 0.570 |
| Spatial CV, workbench plots | 0.548 [0.512, 0.582] | 0.744 | 0.582 | 0.493 |
| Spatial CV, harmonised labels | 0.559 [0.508, 0.606] | 0.777 | 0.559 | 0.618 |
| Spatial CV, West Gojam rows | 0.449 [0.337, 0.551] | 0.800 | 0.466 | 0.835 |
| Spatial CV, West Arsi rows | 0.322 [0.241, 0.341] | 0.883 | 0.184 | 0.933 |
| Transfer, West Gojam | 0.326 [0.214, 0.426] | 0.453 | 0.192 | 0.835 |
| Transfer, West Arsi | 0.309 [0.239, 0.338] | 0.867 | 0.137 | 0.933 |

**Best model in spatial CV** (MLP on both embeddings): macro F1 0.666 [0.621, 0.710], accuracy 0.814, kappa 0.668.

**Accuracy and kappa in the target zones**, every model (logistic regression / MLP):

| Evaluation set | AlphaEarth | OlmoEarth | Both |
|---|---|---|---|
| Spatial CV, West Gojam: accuracy | 0.800 / 0.844 | 0.852 / 0.896 | 0.885 / 0.891 |
| Spatial CV, West Gojam: kappa | 0.466 / 0.522 | 0.548 / 0.651 | 0.619 / 0.655 |
| Spatial CV, West Arsi: accuracy | 0.883 / 0.859 | 0.862 / 0.889 | 0.897 / 0.900 |
| Spatial CV, West Arsi: kappa | 0.184 / 0.165 | 0.085 / 0.040 | 0.123 / 0.076 |
| Transfer, West Gojam: accuracy | 0.453 / 0.305 | 0.528 / 0.522 | 0.516 / 0.390 |
| Transfer, West Arsi: accuracy | 0.867 / 0.814 | 0.863 / 0.822 | 0.898 / 0.852 |

**How to read the tables**

- **Macro F1** is the mean over the classes present in the truth or the predictions. The CI is a 95 % cluster
  bootstrap over 10 km blocks (1,000 draws); every model's CI is in `results/metrics.json` and Figure 4.
- **Spatial CV:** every row is predicted by a model that never saw its 10 km block. The model was trained on the
  other four folds, which include the other blocks of the same area.
  - The rows "workbench plots", "harmonised labels", "West Gojam" and "West Arsi" are subsets of the same
    out-of-fold predictions.
  - The all-rows majority-class floor is macro F1 0.145.
- **Transfer:** the model is trained only on rows outside both areas (43,823 rows). The 59 blocks holding any test row
  are removed from training. This shows how the model does in an area with no labels at all.

**Per-class F1, spatial CV (seed 0):**

| Class | n | AlphaEarth LR | AlphaEarth MLP | OlmoEarth LR | OlmoEarth MLP | Both LR | Both MLP |
|---|---|---|---|---|---|---|---|
| wheat | 26,184 | 0.856 | 0.861 | 0.865 | 0.882 | 0.873 | 0.881 |
| teff | 14,663 | 0.649 | 0.695 | 0.710 | 0.729 | 0.723 | 0.731 |
| sorghum | 2,926 | 0.632 | 0.679 | 0.645 | 0.653 | 0.645 | 0.680 |
| maize | 1,754 | 0.543 | 0.621 | 0.592 | 0.656 | 0.631 | 0.683 |
| other_crop | 437 | 0.157 | 0.323 | 0.201 | 0.343 | 0.229 | 0.346 |

**Variation and calibration (spatial CV, all rows):**

- Fold-to-fold SD of macro F1: 0.036 for the primary model, 0.036–0.072 across the six.
- Seed SD: 0.005 for the primary model, 0.005–0.014 across the six.
- Expected calibration error: 0.009 for the primary model, 0.008–0.021 across the six.

## What the results show

**The models have real skill where they have labels.** On held-out 10 km blocks:

- The primary model reaches macro F1 0.567 and accuracy 0.764, against a majority-class accuracy of 0.570.
- The MLP on both embeddings reaches 0.666 and 0.814.
- **Both label sources score alike**, and both gain from OlmoEarth.
- **Workbench plots score a little lower than in v1.** In v1 an AlphaEarth model was trained on workbench plots alone
  and scored 0.569–0.612 on them (`results/v1/metrics.json`). The folds differ between versions, so the comparison
  is indicative only.

**OlmoEarth features help, except in West Arsi.**

- With either classifier, macro F1 rises from AlphaEarth to OlmoEarth to both combined, in the benchmark as a whole
  and in West Gojam. The gains are largest for teff, maize and other crops.
- Neighbouring intervals overlap and no paired test was run, so the gains are consistent, not proven.
- The GeoAI track found the same order in its spatial CV on its own 37,597 labels: 0.559 [0.527, 0.591] for the
  primary model, 0.630 for the OlmoEarth MLP and 0.639 for the MLP on both
  (`crop_fm_clay_olmo/reports/croptype/compare_eth_highlands.md`).
- In West Arsi the OlmoEarth models score lower than AlphaEarth alone (kappa 0.040–0.123 against 0.165–0.184).

**Local labels change the picture in West Gojam.**

- **Without West Gojam labels (transfer):** the primary model predicts 391 of 707 wheat fields as teff, and accuracy
  is 0.453. No model exceeds accuracy 0.528.
- **With labels from other West Gojam blocks in training (spatial CV):**
  - the primary model predicts only 97 of 707 wheat fields as teff; wheat F1 is 0.885 and maize F1 0.724;
  - the four OlmoEarth models reach accuracy 0.852–0.896, a little above always predicting wheat (0.835). No
    interval was computed for accuracy and the zone holds 18 blocks, so this margin is not established.
  - the primary model (0.800) and the AlphaEarth MLP (0.844) are at or below that baseline.
- **What this means:** the earlier wheat/teff confusion looks mainly like a domain shift, not label error.

**West Arsi is still wheat-dominated.**

- The labels are 93 % wheat. Even with local labels in training, no model beats always predicting wheat (accuracy
  0.859–0.900 against 0.933).
- The primary model finds some of the other crops (other_crop F1 0.317), but no model finds any of the 12 teff labels.

**Minority classes cannot be judged inside the areas.** The two areas hold 16 and 12 teff labels and no sorghum.

## Intended use

- A research benchmark and baseline for crop-type mapping from satellite embeddings in the Ethiopian highlands.
- Screening crop type, with probabilities, in zones covered by the training labels.

**Not for operational crop maps or advisories in West Gojam or West Arsi yet.** In West Arsi no model beats always
predicting wheat; in West Gojam only the OlmoEarth models do, narrowly, and only with local labels.

**OlmoEarth licence.** The OlmoEarth and combined models are derived from OlmoEarth embeddings, so the OlmoEarth
Artifact License applies to them: cite Ai2, and no military, surveillance, policing or extractive uses. The primary
model uses AlphaEarth only (CC BY 4.0).

## Limitations and risks

- **Coverage.** Training rows are concentrated in surveyed zones and in 2022, 2024 and 2025. Both target areas hold
  few labels other than wheat.
- **Rare classes.** `other_crop` (437 rows, many crops) is weakly learned (F1 0.157–0.346).
- **Annual embeddings.** They summarise the whole year, so the models are hindcast (end-of-season) tools. They cannot
  be used in season.
- **Label noise.** Labels come from surveys. Conflicting and QA-flagged labels were removed, not resolved.
- **Locations.** Plot polygons and points locate farms. Predictions must not be published at field level without the
  data owners' agreement.

## Reproduce

Run `bash reproduce.sh evaluate`, or `sbatch jobs/evaluate.sbatch evaluate` on a Slurm cluster. It takes about 11 minutes on
96 cores. See `README.md`.
