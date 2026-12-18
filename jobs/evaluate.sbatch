#!/bin/bash
#SBATCH --job-name=ethcrop_eval
#SBATCH --cpus-per-task=96
#SBATCH --mem=192G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
# Slurm wrapper for `reproduce.sh <step>` on a CPU node. Inputs are staged to a scratch folder under
# $SLURM_TMPDIR (or $TMPDIR, or /tmp) and removed on exit.
#   mkdir -p logs && sbatch jobs/evaluate.sbatch [evaluate|check]
set -euo pipefail
STEP=${1:-evaluate}
PKG=${SLURM_SUBMIT_DIR}
D=${ETHCROP_DATA:-outputs/eth_cropplots_v2}
ST=${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/$USER/ethcrop_stage/$SLURM_JOB_ID
trap 'rm -rf "$ST"' EXIT
mkdir -p "$ST/data" && chmod 700 "$ST"
cp -r "$D/plots.parquet" "$D/summary.json" "$D/features" "$ST/data/"
cp -r "$PKG" "$ST/pkg"
export ETHCROP_DATA="$ST/data"
export ETHCROP_JOBS=$SLURM_CPUS_PER_TASK ETHCROP_JOBLIB_BACKEND=multiprocessing JOBLIB_TEMP_FOLDER="$ST/joblib"
mkdir -p "$JOBLIB_TEMP_FOLDER"
export PY=${PY:-python}   # a Python 3.11 environment built from requirements.txt
echo "$(date -Is) start $STEP on $(hostname), package copy $ST/pkg"
bash "$ST/pkg/reproduce.sh" "$STEP"
# results back: metrics/figures to the package (for `check`, under results/check/), predictions + model to the data root
if [ "$STEP" = check ]; then
  mkdir -p "$PKG/results/check" && cp "$ST/pkg/results/metrics.json" "$PKG/results/check/metrics_reproduced.json"
else
  cp -r "$ST/pkg/results/." "$PKG/results/"
  mkdir -p "$D/predictions" "$D/models" && cp "$ST/data/predictions/"* "$D/predictions/" && cp "$ST/data/models/"* "$D/models/"
  chmod 750 "$D/predictions" "$D/models" && chmod 640 "$D/predictions/"* "$D/models/"*
fi
echo "$(date -Is) done $STEP"
