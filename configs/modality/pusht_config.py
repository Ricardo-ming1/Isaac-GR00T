import json
import os
from pathlib import Path

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)


def _load_modality_meta() -> dict:
    dataset_path = os.environ.get("GR00T_DATASET_PATH")
    if not dataset_path:
        return {}
    modality_path = Path(dataset_path) / "meta" / "modality.json"
    if not modality_path.exists():
        return {}
    with open(modality_path, "r") as f:
        return json.load(f)


def _pick_key(section: dict, preferred: list[str], fallback: str) -> str:
    for key in preferred:
        if key in section:
            return key
    if len(section) == 1:
        return next(iter(section))
    return fallback


modality_meta = _load_modality_meta()
video_meta = modality_meta.get("video", {})
state_meta = modality_meta.get("state", {})
action_meta = modality_meta.get("action", {})

video_key = _pick_key(video_meta, ["image", "observation.image"], "image")
state_key = _pick_key(
    state_meta,
    ["observation.state", "state", "agent_pos", "single_arm"],
    "observation.state",
)
action_key = _pick_key(action_meta, ["action", "agent_pos"], "action")

pusht_config = {
    "video": ModalityConfig(
        delta_indices=[0],
        modality_keys=[video_key],
    ),
    "state": ModalityConfig(
        delta_indices=[0],
        modality_keys=[state_key],
    ),
    "action": ModalityConfig(
        delta_indices=list(range(8)),
        modality_keys=[action_key],
        action_configs=[
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
                state_key=state_key,
            ),
        ],
    ),
    # PushT typically only stores task indices. The GR00T loader can synthesize
    # the actual instruction string from meta/tasks.jsonl when the key is "task".
    "language": ModalityConfig(
        delta_indices=[0],
        modality_keys=["task"],
    ),
}

register_modality_config(pusht_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
