# Isaac-GR00T PushT LoRA Finetune

这个仓库基于 NVIDIA Isaac-GR00T，补齐了 PushT 数据集上的 LoRA 微调流程，并适配了本地单卡训练。

## 主要改动
- 支持 GR00T 的 LoRA 微调参数透传
- 支持 LeRobot v3 数据转换到 GR00T 可训练格式
- 新增 PushT 的 modality 配置
- 新增 PushT 训练脚本与评估脚本
- 修复本地基础模型加载与 LoRA 初始化顺序
- 修复单卡训练下的参数透传与 CLI 配置问题

## 数据准备
PushT 数据集目录：
`data/pusht_lerobot`

如需先检查数据：
```bash
python scripts/check_lerobot_dataset.py --dataset-path /root/autodl-tmp/Isaac-GR00T/data/pusht_lerobot
```

## 训练命令
推荐单卡训练命令：
```bash
cd /root/autodl-tmp/Isaac-GR00T

export HF_HUB_DISABLE_XET=1
export GROOT_HF_LOCAL_FIRST=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NO_ALBUMENTATIONS_UPDATE=1

PATH=/root/autodl-tmp/conda/envs/gr00t/bin:$PATH \
DATASET_PATH=/root/autodl-tmp/Isaac-GR00T/data/pusht_lerobot \
BASE_MODEL_PATH=/root/autodl-tmp/Isaac-GR00T/models/GR00T-N1.7-3B \
OUTPUT_DIR=/tmp/pusht_gr00t_lora \
NUM_GPUS=1 \
GLOBAL_BATCH_SIZE=4 \
DATALOADER_NUM_WORKERS=8 \
MAX_STEPS=10000 \
SAVE_STEPS=1000 \
USE_WANDB=0 \
bash examples/PUSHT/finetune_lora.sh \
  --gradient_accumulation_steps 8 \
  --no-tune-diffusion-model \
  --no-tune-vlln
```

## 评估命令
```bash
cd /root/autodl-tmp/Isaac-GR00T

PATH=/root/autodl-tmp/conda/envs/gr00t/bin:$PATH \
DATASET_PATH=/root/autodl-tmp/Isaac-GR00T/data/pusht_lerobot \
MODEL_PATH=/tmp/pusht_gr00t_lora/checkpoint-1000 \
bash examples/PUSHT/open_loop_eval.sh
```

## 说明
- 基础模型使用本地目录：`models/GR00T-N1.7-3B`
- PushT 数据使用本地转换后的 LeRobot 格式
- 当前流程适配单卡 24GB 显存环境
