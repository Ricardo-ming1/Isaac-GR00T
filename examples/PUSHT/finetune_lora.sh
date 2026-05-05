#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

DATASET_PATH="${DATASET_PATH:-/data/pusht_lerobot}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-nvidia/GR00T-N1.7-3B}"
OUTPUT_DIR="${OUTPUT_DIR:-/tmp/pusht_gr00t_lora}"

NUM_GPUS="${NUM_GPUS:-1}"
MAX_STEPS="${MAX_STEPS:-10000}"
SAVE_STEPS="${SAVE_STEPS:-1000}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-32}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-4}"
SHARD_SIZE="${SHARD_SIZE:-1024}"
NUM_SHARDS_PER_EPOCH="${NUM_SHARDS_PER_EPOCH:-4096}"
EPISODE_SAMPLING_RATE="${EPISODE_SAMPLING_RATE:-1.0}"

LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
LORA_TARGET_MODULES="${LORA_TARGET_MODULES:-q_proj,k_proj,v_proj,o_proj}"

cd "$REPO_ROOT"

python scripts/check_lerobot_dataset.py --dataset-path "$DATASET_PATH"

USE_WANDB="${USE_WANDB:-0}" \
NUM_GPUS="$NUM_GPUS" \
MAX_STEPS="$MAX_STEPS" \
SAVE_STEPS="$SAVE_STEPS" \
GLOBAL_BATCH_SIZE="$GLOBAL_BATCH_SIZE" \
DATALOADER_NUM_WORKERS="$DATALOADER_NUM_WORKERS" \
SHARD_SIZE="$SHARD_SIZE" \
NUM_SHARDS_PER_EPOCH="$NUM_SHARDS_PER_EPOCH" \
EPISODE_SAMPLING_RATE="$EPISODE_SAMPLING_RATE" \
bash examples/finetune.sh \
    --base-model-path "$BASE_MODEL_PATH" \
    --dataset-path "$DATASET_PATH" \
    --embodiment-tag NEW_EMBODIMENT \
    --modality-config-path "$REPO_ROOT/configs/modality/pusht_config.py" \
    --output-dir "$OUTPUT_DIR" \
    --state-dropout-prob 0.0 \
    -- --use_lora \
       --lora_r "$LORA_R" \
       --lora_alpha "$LORA_ALPHA" \
       --lora_dropout "$LORA_DROPOUT" \
       --lora_target_modules "$LORA_TARGET_MODULES" \
       "$@"
