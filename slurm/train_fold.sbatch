#!/bin/bash
# LoRA fine-tuning of one fold on 2 GPUs (L40S in the reported runs); 2 GPUs x 8 accumulation = 16 calls per update.
#   sbatch --export=ALL,FOLD=1 slurm/train_fold.sbatch                 (text target)
#   sbatch --export=ALL,FOLD=1,TARGET=speech slurm/train_fold.sbatch   ([Speech] target)
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --job-name=vv_train
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200GB
#SBATCH --gres=gpu:2
#SBATCH --time=47:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
: "${FOLD:?set FOLD=1..5}"
source slurm/common.sh
TARGET=${TARGET:-text}
RUN=${TARGET}_fold$FOLD
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python scripts/link_fold_training.py --manifest "$CAPSTONE_ROOT/protocol/folds/fold${FOLD}_train.tsv" \
  --data-dir "$OUT_ROOT/data/full" --out-dir "$OUT_ROOT/data/$RUN" --target "$TARGET"
torchrun --nproc_per_node=2 scripts/train_lora.py --config configs/lora.json \
  --data_dir "$OUT_ROOT/data/$RUN" --output_dir "$OUT_ROOT/ckpt/$RUN"
