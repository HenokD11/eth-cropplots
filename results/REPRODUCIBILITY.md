# Reproducibility record (ETH-CropPlots v2)

| | Reported run | Independent re-run |
|---|---|---|
| Command | `sbatch jobs/evaluate.sbatch evaluate` | `sbatch jobs/evaluate.sbatch check` |
| Date and runtime | 2026-12-18, 10 min 34 s | 2026-12-18, 9 min 59 s |
| Code | package copy staged to a scratch folder | fresh package copy staged to a scratch folder |
| Environment | virtual environment built from `requirements.txt` (Python 3.11.15) | same |
| Output | `results/metrics.json` | `results/check/metrics_reproduced.json` |

How the re-run worked:

- The re-run rebuilt the same 45,964-row training table: 17,697 workbench plots and 28,267 harmonised labels, each
  with both AlphaEarth and OlmoEarth features.
- It refitted all 108 models (3 feature sets × 2 heads × 3 seeds × 6 training sets) and rescored every evaluation set.
- It then ran `python -m ethcrop.verify` on the two files.

Result of the comparison:

```
3522 numbers compared, 0 differ by more than 1e-06
```

What the 3,522 numbers cover:

- every metric, CI, per-seed value, per-class score and confusion-matrix cell under `metrics`, for every feature set
  and head;
- the majority-class floors;
- the data counts.

Only the `created` timestamp differs between the files.

**Change from the earlier AlphaEarth-only run.** Two earlier runs (AlphaEarth only, 1,227 numbers, 0 differ) ran in a
shared environment. The runs above use a fresh environment built from `requirements.txt`, whose NumPy wheel ships a
different OpenBLAS build. With the same data, code and seeds:

- the MLP results are identical;
- logistic-regression results moved slightly. The largest change in a reported mean is West Arsi transfer kappa,
  0.130 → 0.137; macro F1 changed by at most 0.003.
- the final model's search picked C = 100 instead of C = 10.

Within one environment every number reproduces exactly. The numbers in the documents are from the reported run above
(`results/metrics.json`).

**Earlier version.** v1 (workbench plots only; two runs, 677 numbers, 0 differ) is superseded. Its metrics are kept in
`results/v1/metrics.json` for the comparison in the model card.
