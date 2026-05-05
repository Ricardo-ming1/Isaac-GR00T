# PushT LoRA Finetuning

This example wires the public GR00T N1.7 training pipeline to a LeRobot-style PushT dataset.

## Files

- `configs/modality/pusht_config.py`: PushT modality config registered under `NEW_EMBODIMENT`
- `scripts/check_lerobot_dataset.py`: dataset inspector for LeRobot metadata, parquet columns, and key names
- `examples/PUSHT/finetune_lora.sh`: one-command LoRA finetuning entrypoint
- `examples/PUSHT/open_loop_eval.sh`: open-loop evaluation helper

## 1. Prepare Environment

From the repo root:

```bash
uv sync --all-extras
```

If you already use the provided conda environment, make sure the environment contains the packages from `pyproject.toml`, especially `transformers`, `peft`, `torchcodec`, and `flash-attn`.

## 2. Inspect The Dataset

Before training, inspect the dataset structure:

```bash
python scripts/check_lerobot_dataset.py --dataset-path /data/pusht_lerobot
```

The PushT config reads `GR00T_DATASET_PATH` during import and tries to resolve the video/state/action keys from `meta/modality.json`. If that metadata is missing, it falls back to common PushT names.

## 3. Launch LoRA Finetuning

Run the helper script:

```bash
DATASET_PATH=/data/pusht_lerobot \
BASE_MODEL_PATH=nvidia/GR00T-N1.7-3B \
OUTPUT_DIR=/tmp/pusht_gr00t_lora \
NUM_GPUS=1 \
MAX_STEPS=10000 \
GLOBAL_BATCH_SIZE=32 \
USE_WANDB=0 \
bash examples/PUSHT/finetune_lora.sh
```

Useful overrides:

```bash
LORA_R=16
LORA_ALPHA=32
LORA_DROPOUT=0.05
LORA_TARGET_MODULES=q_proj,k_proj,v_proj,o_proj
```

Notes:

- The helper script runs `scripts/check_lerobot_dataset.py` first.
- PushT uses `NEW_EMBODIMENT`, not a custom enum value.
- Language is configured as `task`, which lets the GR00T loader synthesize instruction text from `meta/tasks.jsonl`.
- `state_dropout_prob` is forced to `0.0` because the 2D PushT state is small and important.

## 4. Evaluate The Checkpoint

After training:

```bash
DATASET_PATH=/data/pusht_lerobot \
MODEL_PATH=/tmp/pusht_gr00t_lora/checkpoint-10000 \
bash examples/PUSHT/open_loop_eval.sh
```

You can override `TRAJ_IDS`, `STEPS`, `ACTION_HORIZON`, and `SAVE_PLOT_PATH`.

## 5. Direct Python Entrypoint

If you prefer not to use the shell wrapper:

```bash
python gr00t/experiment/launch_finetune.py \
  --base_model_path nvidia/GR00T-N1.7-3B \
  --dataset_path /data/pusht_lerobot \
  --embodiment_tag NEW_EMBODIMENT \
  --modality_config_path configs/modality/pusht_config.py \
  --output_dir /tmp/pusht_gr00t_lora \
  --num_gpus 1 \
  --max_steps 10000 \
  --save_steps 1000 \
  --global_batch_size 32 \
  --state_dropout_prob 0.0 \
  --use_lora \
  --lora_r 16 \
  --lora_alpha 32 \
  --lora_dropout 0.05 \
  --lora_target_modules q_proj,k_proj,v_proj,o_proj
```

## 6. Troubleshooting

- `Dataset path does not exist`: confirm the dataset is actually mounted at `/data/pusht_lerobot`.
- `Language modality must have at least one key`: keep the language key as `task`; do not leave it empty.
- `Checkpoint weight mismatch` when enabling LoRA from the base GR00T model: this repo now allows missing LoRA adapter weights when initializing from the base checkpoint, so re-pull the latest local code if you still see this.
- `Qwen3VLForConditionalGeneration is not available`: verify `transformers==4.57.3` and that you are running the repo environment.
