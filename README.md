# OrchMoA: Orchestrated Heterogeneous Multi-Agent Reasoning

This repository is the submission-ready code package for the OrchMoA paper.

## Overview

OrchMoA is a multi-agent reasoning framework for multimodal graph question answering.  
The system uses a coordinator policy to dispatch role-specific subtasks to worker models, gathers intermediate evidence, and then decides whether to continue interaction or output the final answer.

## Method at a Glance

### Architecture Diagram

```mermaid
flowchart LR
    Q[Input Question + Image Context] --> C[Coordinator Policy]
    C --> R1[Worker Call 1<br/>Role + Prompt]
    R1 --> O1[Observation 1]
    O1 --> C
    C --> R2[Worker Call 2<br/>Role + Prompt]
    R2 --> O2[Observation 2]
    O2 --> C
    C --> V[Verification / Consistency Check]
    V --> A[Final Answer]
```

### Core Design

- **Role-aware routing**: the coordinator selects role-conditioned worker requests instead of using a fixed single-pass prompt.
- **Iterative evidence aggregation**: the model refines reasoning through multiple interaction rounds.
- **Controlled synthesis**: final output is generated only after evidence is sufficiently consistent.
- **RL-based optimization**: training uses policy optimization in the `orchmoa/` pipeline.

## Repository Contents

- `orchmoa/`  
  Core training and evaluation implementation.
- `verl/`  
  Training dependency used by the RL pipeline.
- `requirements.txt`  
  Python package dependencies.
- `datasets/training.parquet`  
  Main training dataset.
- `datasets/validation.parquet`  
  Validation dataset.
- `datasets/testing_in/test_*.parquet`  
  In-distribution testing splits.
- `datasets/testing_out/test_*.parquet`  
  Out-of-distribution testing splits.
- `install_conda.sh`  
  One-click environment installation.
- `start_train.sh`  
  One-click training launcher.
- `test_after_train.sh`  
  One-click post-training testing launcher.

## Quick Start

Run the following three commands in order:

```bash
bash install_conda.sh
bash start_train.sh
bash test_after_train.sh
```

## Installation

The environment installer creates/activates the conda env and installs required dependencies:

```bash
bash install_conda.sh
```

Optional environment variables:

- `ENV_NAME` (default: `orchmoa`)
- `PY_VER` (default: `3.10`)

## Training

### One-click training

```bash
bash start_train.sh
```

### Configurable training launch

```bash
ENV_NAME=orchmoa \
GPUS=8 \
MODEL_PATH=Qwen/Qwen2.5-VL-7B-Instruct \
WANDB_PROJECT=OrchMoA \
WANDB_EXP=train_Qwen2.5-VL-7B-Instruct \
TRAIN_DATA=datasets/training.parquet \
VAL_DATA=datasets/validation.parquet \
bash start_train.sh
```

### Underlying training entrypoint

`start_train.sh` calls:

```bash
bash orchmoa/scripts/run_orchmoa_grpo.sh
```

## Testing

### One-click testing with a trained checkpoint

```bash
bash test_after_train.sh
```

### Configurable testing launch

```bash
ENV_NAME=orchmoa \
GPUS=8 \
MODEL_PATH=Qwen/Qwen2.5-VL-7B-Instruct \
CHECKPOINT_PATH=checkpoints/OrchMoA/train_Qwen2.5-VL-7B-Instruct/best_checkpoint \
WANDB_PROJECT=OrchMoA-Eval \
bash test_after_train.sh
```

### Underlying testing entrypoint

`test_after_train.sh` calls:

```bash
bash orchmoa/scripts/run_orchmoa_test.sh
```

Outputs are saved to:

- `testing_results/in_dist/*.jsonl`
- `testing_results/ood/*.jsonl`

## Notes

- All launch scripts are non-interactive and designed for reproducible execution.
- You can adapt model path, checkpoint path, and GPU count through environment variables without editing code.
