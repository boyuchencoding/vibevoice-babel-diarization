#!/bin/bash
# Training data of all 25 languages, one array task per language (CPU only). Run from the repository root:
#   mkdir -p logs && sbatch slurm/prepare_data.sbatch
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --job-name=vv_prep
#SBATCH --array=0-24
#SBATCH --cpus-per-task=8
#SBATCH --mem=32GB
#SBATCH --time=6:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -eo pipefail
source slurm/common.sh
C=${CORPORA[$SLURM_ARRAY_TASK_ID]}
python scripts/prepare_babel_training.py \
  --babel-root "$DATA_ROOT/babel" --corpus "$C" --split training --out-dir "$OUT_ROOT/data/full/$C"
