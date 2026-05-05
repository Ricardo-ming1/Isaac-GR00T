# Isaac-GR00T PushT LoRA Finetuning

基于 [NVIDIA Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) 的 PushT 数据集 LoRA 微调工程。

本仓库在原始 `Isaac-GR00T` 基础上，补齐了面向 `LeRobot PushT` 数据的完整单卡训练流程，包括数据转换、数据检查、PushT 模态配置、LoRA 微调入口修复，以及适配 `24GB` 单卡显存的训练命令。

## 项目目标

本项目主要用于以下任务：

- 将 `LeRobot v3` 格式的 `PushT` 数据转换为 `GR00T` 可训练格式
- 为 `PushT` 构建可直接使用的 modality 配置
- 支持 `GR00T-N1.7-3B` 的 LoRA 微调
- 适配本地基础模型加载，避免在线依赖导致的 gated repo / token 问题
- 提供单卡 `24GB` 显存环境下可运行的训练与评估方案

## 主要改动

相较于原始仓库，本项目包含以下增强：

- 新增 `PushT` 专用训练脚本
- 新增 `PushT` open-loop 评估脚本
- 新增 `LeRobot` 数据集检查脚本
- 新增 `LeRobot v3 -> v2` 转换兼容修复
- 新增 `PushT` modality 配置
- 修复 `LoRA` 参数透传逻辑
- 修复本地基础模型加载时的 `LoRA` 初始化顺序问题
- 修复微调 CLI 中 action head 相关训练开关的参数暴露问题
- 优化单卡 `24GB` 显存场景下的 LoRA 微调流程

## 目录说明

```text
configs/modality/pusht_config.py
examples/PUSHT/finetune_lora.sh
examples/PUSHT/open_loop_eval.sh
scripts/check_lerobot_dataset.py
scripts/lerobot_conversion/convert_v3_to_v2.py
```

## 环境说明

推荐使用以下环境：

- Linux
- Python 3.10
- Conda 环境：`gr00t`
- 单张 `24GB` GPU
- 本地基础模型目录：
  `models/GR00T-N1.7-3B`

## 数据准备

### 1. PushT 数据目录

本项目默认使用如下数据目录：

```bash
/root/autodl-tmp/Isaac-GR00T/data/pusht_lerobot
```

### 2. 数据检查

训练前建议先检查数据格式：

```bash
cd /root/autodl-tmp/Isaac-GR00T
/root/autodl-tmp/conda/envs/gr00t/bin/python scripts/check_lerobot_dataset.py \
  --dataset-path /root/autodl-tmp/Isaac-GR00T/data/pusht_lerobot
```

### 3. 如果你的数据是 LeRobot v3 格式

可先进行转换：

```bash
cd /root/autodl-tmp/Isaac-GR00T
/root/autodl-tmp/conda/envs/gr00t/bin/python scripts/lerobot_conversion/convert_v3_to_v2.py \
  --repo-id pusht_lerobot \
  --root /root/autodl-tmp/Isaac-GR00T/data
```

## 模型准备

推荐直接使用本地基础模型，而不是在线 Hugging Face repo ID：

```bash
/root/autodl-tmp/Isaac-GR00T/models/GR00T-N1.7-3B
```

这样可以避免以下问题：

- Hugging Face gated repo 权限问题
- `401 Unauthorized`
- `Xet / CAS` 下载失败
- 在线下载超时

## 训练命令

### 单卡 24GB 推荐配置

下面这套命令适合当前仓库的 `PushT + LoRA` 微调，兼顾稳定性与 GPU 利用率：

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

### 更保守的低显存版本

如果仍然遇到显存压力，可以使用：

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
GLOBAL_BATCH_SIZE=1 \
DATALOADER_NUM_WORKERS=4 \
MAX_STEPS=10000 \
SAVE_STEPS=1000 \
USE_WANDB=0 \
bash examples/PUSHT/finetune_lora.sh \
  --gradient_accumulation_steps 32 \
  --no-tune-projector \
  --no-tune-diffusion-model \
  --no-tune-vlln
```

## 评估命令

训练完成后，可进行 open-loop 评估：

```bash
cd /root/autodl-tmp/Isaac-GR00T

PATH=/root/autodl-tmp/conda/envs/gr00t/bin:$PATH \
DATASET_PATH=/root/autodl-tmp/Isaac-GR00T/data/pusht_lerobot \
MODEL_PATH=/tmp/pusht_gr00t_lora/checkpoint-1000 \
bash examples/PUSHT/open_loop_eval.sh
```

请根据你实际生成的 checkpoint 路径替换 `MODEL_PATH`。

## 关键实现说明

### 1. LoRA 微调支持

当前仓库已经支持以下能力：

- `LoRA` 参数从 shell 脚本透传到训练入口
- 本地基础模型目录的安全加载
- 基础权重先加载，再应用 `LoRA`
- 避免把基础模型误当成已带 adapter 的 checkpoint

### 2. PushT 数据兼容

当前 `PushT` 配置支持：

- `video`: `observation.image`
- `state`: `observation.state`
- `action`: `action`
- `language`: `task`

### 3. 单卡显存优化

为适配 `24GB` GPU，当前流程重点做了：

- 本地模型优先加载
- `LoRA-only` 或近似 `LoRA + projector` 微调
- 关闭高显存模块以避免 OOM
- 支持通过 `gradient_accumulation_steps` 维持有效 batch

## 常见问题

### 1. Hugging Face 401 / gated repo 报错

请优先使用本地模型目录，而不是：

```bash
nvidia/GR00T-N1.7-3B
```

### 2. LeRobot 数据缺少 `modality.json`

可使用仓库内转换与检查脚本补齐兼容结构。

### 3. CUDA OOM

建议按以下顺序调整：

- 降低 `GLOBAL_BATCH_SIZE`
- 提高 `gradient_accumulation_steps`
- 关闭 `tune_diffusion_model`
- 关闭 `tune_vlln`
- 必要时关闭 `tune_projector`

## GitHub 提交建议

建议配合 `.gitignore`，避免提交以下内容：

- `data/`
- `models/`
- `outputs/`
- `wandb/`
- `*.safetensors`
- `*.pt`
- `*.bin`

## 致谢

- [NVIDIA Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T)
- [LeRobot](https://github.com/huggingface/lerobot)
- Hugging Face Transformers / PEFT / Diffusers

## 许可证说明

本仓库基于原始 `Isaac-GR00T` 工程进行修改。请在使用和分发前同时遵守原始仓库及其依赖项目的许可证要求。