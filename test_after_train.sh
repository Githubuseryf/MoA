#!/usr/bin/env bash
set -euo pipefail

ENV_NAME=${ENV_NAME:-orchmoa}
GPUS=${GPUS:-8}
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen2.5-VL-7B-Instruct}
CHECKPOINT_PATH=${CHECKPOINT_PATH:-checkpoints/OrchMoA/train_Qwen2.5-VL-7B-Instruct/best_checkpoint}
WANDB_PROJECT=${WANDB_PROJECT:-OrchMoA-Eval}

if ! command -v conda >/dev/null 2>&1; then
  echo "[ERROR] conda not found"
  exit 1
fi

eval "$(conda shell.bash hook)"
conda activate "$ENV_NAME"

mkdir -p testing_results/in_dist testing_results/ood

IN_DATASETS=(ChartQA DocVQA NQ HotpotQA FinMME InfographicVQA)
OOD_DATASETS=(TextVQA A-OKVQA ScienceQA VizWiz TriviaQA WebQuestions)

for ds in "${IN_DATASETS[@]}"; do
  bash orchmoa/scripts/run_orchmoa_test.sh \
    --val_data "datasets/testing_in/test_${ds}.parquet" \
    --wandb_project "$WANDB_PROJECT" \
    --wandb_exp "testing_${ds}_in" \
    --model_path "$MODEL_PATH" \
    --gpus "$GPUS" \
    --checkpoint_path "$CHECKPOINT_PATH" \
    --results_save_dir "testing_results/in_dist/${ds}.jsonl"
done

for ds in "${OOD_DATASETS[@]}"; do
  bash orchmoa/scripts/run_orchmoa_test.sh \
    --val_data "datasets/testing_out/test_${ds}.parquet" \
    --wandb_project "$WANDB_PROJECT" \
    --wandb_exp "testing_${ds}_ood" \
    --model_path "$MODEL_PATH" \
    --gpus "$GPUS" \
    --checkpoint_path "$CHECKPOINT_PATH" \
    --results_save_dir "testing_results/ood/${ds}.jsonl"
done

echo "[OK] testing finished: testing_results"
