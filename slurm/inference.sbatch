#!/bin/bash
# Decode the dev split of all 25 languages, each split over 2 one-GPU tasks.
#   sbatch --export=ALL,FOLD=1 slurm/inference.sbatch      (fold 1, text target; add TARGET=speech for [Speech])
#   sbatch slurm/inference.sbatch                          (pretrained model)
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --job-name=vv_decode
#SBATCH --array=0-49
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -eo pipefail
source slurm/common.sh
export HF_HUB_OFFLINE=1
C=${CORPORA[$((SLURM_ARRAY_TASK_ID / 2))]}
S=$((SLURM_ARRAY_TASK_ID % 2))
RUN=pretrained; LORA=()
if [ -n "${FOLD:-}" ]; then RUN=${TARGET:-text}_fold$FOLD; LORA=(--lora-path "$OUT_ROOT/ckpt/$RUN"); fi
python scripts/run_vibevoice_babel.py --babel-root "$DATA_ROOT/babel" --rttm-root "$DATA_ROOT/babel_rttm" \
  --corpora "$C" --split dev --max-attempts 8 --resume --shard "$S" --nshards 2 "${LORA[@]}" \
  --out-dir "$OUT_ROOT/raw/$RUN/${C}_s$S"
