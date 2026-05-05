#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

DATASET_PATH="${DATASET_PATH:-/data/pusht_lerobot}"
MODEL_PATH="${MODEL_PATH:-/tmp/pusht_gr00t_lora/checkpoint-10000}"
TRAJ_IDS="${TRAJ_IDS:-0 1 2}"
STEPS="${STEPS:-200}"
ACTION_HORIZON="${ACTION_HORIZON:-8}"
SAVE_PLOT_PATH="${SAVE_PLOT_PATH:-/tmp/pusht_open_loop_plots}"

cd "$REPO_ROOT"

python gr00t/eval/open_loop_eval.py \
    --dataset-path "$DATASET_PATH" \
    --embodiment-tag NEW_EMBODIMENT \
    --model-path "$MODEL_PATH" \
    --traj-ids ${TRAJ_IDS} \
    --action-horizon "$ACTION_HORIZON" \
    --steps "$STEPS" \
    --save-plot-path "$SAVE_PLOT_PATH"
