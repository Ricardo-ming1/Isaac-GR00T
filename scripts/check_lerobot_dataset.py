#!/usr/bin/env python

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
from pathlib import Path

try:
    import pandas as pd
except ImportError:
    pd = None


REQUIRED_META_FILES = [
    "info.json",
    "episodes.jsonl",
    "tasks.jsonl",
    "modality.json",
    "stats.json",
]


def _read_json(path: Path) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, "r") as f:
        return [json.loads(line) for line in f]


def _summarize_ranges(section: dict) -> dict[str, int | str]:
    summary = {}
    for key, value in section.items():
        if isinstance(value, dict) and "start" in value and "end" in value:
            summary[key] = int(value["end"]) - int(value["start"])
        else:
            summary[key] = "n/a"
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect a LeRobot v2 dataset for GR00T finetuning.")
    parser.add_argument("--dataset-path", required=True, help="Path to the dataset root.")
    args = parser.parse_args()

    dataset_path = Path(args.dataset_path).expanduser().resolve()
    meta_dir = dataset_path / "meta"

    if not dataset_path.is_dir():
        raise FileNotFoundError(f"Dataset path does not exist: {dataset_path}")
    if not meta_dir.is_dir():
        raise FileNotFoundError(f"Missing meta directory: {meta_dir}")

    missing = [name for name in REQUIRED_META_FILES if not (meta_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing required meta files: {missing}")

    info = _read_json(meta_dir / "info.json")
    modality = _read_json(meta_dir / "modality.json")
    episodes = _read_jsonl(meta_dir / "episodes.jsonl")
    tasks = _read_jsonl(meta_dir / "tasks.jsonl")

    print(f"Dataset: {dataset_path}")
    print(f"Episodes: {len(episodes)}")
    print(f"Chunk size: {info.get('chunks_size')}")
    print(f"Data path pattern: {info.get('data_path')}")
    print(f"Video path pattern: {info.get('video_path')}")
    print(f"Mask path pattern: {info.get('mask_path')}")
    print()

    video_keys = list(modality.get("video", {}).keys())
    state_keys = list(modality.get("state", {}).keys())
    action_keys = list(modality.get("action", {}).keys())
    annotation_keys = list(modality.get("annotation", {}).keys())

    print(f"Video keys: {video_keys}")
    print(f"State keys: {state_keys}")
    print(f"Action keys: {action_keys}")
    print(f"Annotation keys: {annotation_keys}")
    print()

    print(f"State dims: {_summarize_ranges(modality.get('state', {}))}")
    print(f"Action dims: {_summarize_ranges(modality.get('action', {}))}")
    print(f"Tasks available: {len(tasks)}")
    if tasks:
        print(f"First task entry: {tasks[0]}")
    if episodes:
        print(f"First episode entry: {episodes[0]}")
    print()

    first_episode_index = int(episodes[0]["episode_index"]) if episodes else 0
    data_path_pattern = info["data_path"]
    first_parquet = dataset_path / data_path_pattern.format(
        episode_chunk=first_episode_index // int(info["chunks_size"]),
        episode_index=first_episode_index,
    )
    if first_parquet.exists() and pd is not None:
        df = pd.read_parquet(first_parquet)
        print(f"First parquet: {first_parquet}")
        print(f"Columns: {list(df.columns)}")
        if not df.empty:
            sample_row = df.iloc[0].to_dict()
            preview = {}
            for key, value in sample_row.items():
                if hasattr(value, "__len__") and not isinstance(value, (str, bytes)):
                    preview[key] = f"type={type(value).__name__}, len={len(value)}"
                else:
                    preview[key] = value
            print(f"First row summary: {preview}")
    elif first_parquet.exists():
        print(f"First parquet: {first_parquet}")
        print("Skipping parquet preview because pandas is not installed in the current Python.")
        print(
            "Use the project environment for full inspection, for example: "
            "/root/autodl-tmp/conda/envs/gr00t/bin/python scripts/check_lerobot_dataset.py "
            f"--dataset-path {dataset_path}"
        )
    else:
        print(f"First parquet file not found at expected path: {first_parquet}")

    print()
    print("Suggested language key for PushT-style datasets: task")
    print("Use configs/modality/pusht_config.py to let GR00T resolve modality keys automatically.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
