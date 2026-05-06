#!/usr/bin/env bash
set -euo pipefail

ENV_NAME=${ENV_NAME:-orchmoa}
GPUS=${GPUS:-8}
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen2.5-VL-7B-Instruct}
WANDB_PROJECT=${WANDB_PROJECT:-OrchMoA}
WANDB_EXP=${WANDB_EXP:-train_Qwen2.5-VL-7B-Instruct}
TRAIN_DATA=${TRAIN_DATA:-datasets/training.parquet}
VAL_DATA=${VAL_DATA:-datasets/validation.parquet}

if ! command -v conda >/dev/null 2>&1; then
  echo "[ERROR] conda not found"
  exit 1
fi

eval "$(conda shell.bash hook)"
conda activate "$ENV_NAME"

bash orchmoa/scripts/run_orchmoa_grpo.sh \
  --train_data "$TRAIN_DATA" \
  --val_data "$VAL_DATA" \
  --wandb_project "$WANDB_PROJECT" \
  --wandb_exp "$WANDB_EXP" \
  --model_path "$MODEL_PATH" \
  --gpus "$GPUS"
