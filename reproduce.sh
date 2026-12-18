#!/usr/bin/env bash
# Reproduce ETH-CropPlots v2 end to end: benchmark -> features -> train + evaluate -> figures -> final model.
#
#   bash reproduce.sh            # every step (features need Earth Engine; finished chunks are skipped)
#   bash reproduce.sh evaluate   # from "evaluate" on (benchmark + features already on disk)
#   bash reproduce.sh check      # re-run evaluate into a scratch copy and compare with results/metrics.json
#
# Paths: config.yaml (override with ETHCROP_SOURCE, ETHCROP_DATA, ETHCROP_AOIS, ETHCROP_LABELS, ETHCROP_LABELS_AE,
# ETHCROP_LABELS_OE, ETHCROP_EE_KEY). Python: $PY or the python on PATH. CPU only; evaluate takes ~10-20 min on 48 cores.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PY=${PY:-python}
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
FROM=${1:-all}

if [ "$FROM" = check ]; then
  cp results/metrics.json /tmp/ethcrop_metrics_reported.json
  "$PY" -m ethcrop.evaluate
  "$PY" -m ethcrop.verify /tmp/ethcrop_metrics_reported.json results/metrics.json
  exit
fi
[ "$FROM" = all ] && "$PY" -m ethcrop.benchmark
[ "$FROM" = all ] && "$PY" -m ethcrop.features
"$PY" -m ethcrop.evaluate
"$PY" -m ethcrop.figures
"$PY" -m ethcrop.predict fit
