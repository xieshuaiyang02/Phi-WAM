#!/usr/bin/env python3
"""Convert native RoboTwin/XPolicyLab HDF5 episodes for Phi-WAM training."""

import argparse
import json
import re
from pathlib import Path

import cv2
import h5py
import numpy as np


XPOLICY_CAMERA_MAP = {
    "cam_head": "cam_high",
    "cam_left_wrist": "cam_left_wrist",
    "cam_right_wrist": "cam_right_wrist",
}
LEGACY_CAMERA_MAP = {
    "head_camera": "cam_high",
    "left_camera": "cam_left_wrist",
    "right_camera": "cam_right_wrist",
}
_RGB_MARKER = b"XPL-RGB1"


def natural_episode_id(path: Path) -> int:
    match = re.search(r"episode_?(\d+)$", path.stem)
    return int(match.group(1)) if match else -1


def _has_xpolicylab_rgb_marker(encoded: bytes) -> bool:
    """Detect XPolicyLab's COM marker for standards-compliant RGB JPEGs."""
    view = memoryview(encoded)
    if len(view) < 4 or view[0] != 0xFF or view[1] != 0xD8:
        return False
    offset = 2
    while offset + 4 <= len(view):
        if view[offset] != 0xFF:
            return False
        marker = view[offset + 1]
        if marker == 0xFF:
            offset += 1
            continue
        if marker == 0x00 or marker == 0xDA:
            return False
        if marker in (0x01, 0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
            offset += 2
            continue
        length = (view[offset + 2] << 8) | view[offset + 3]
        if length < 2 or offset + 2 + length > len(view):
            return False
        if marker == 0xFE and bytes(view[offset + 4 : offset + 2 + length]) == _RGB_MARKER:
            return True
        offset += 2 + length
    return False


def decode_robotwin_image(value) -> np.ndarray:
    """Decode both legacy and marker-stamped XPolicyLab image bit streams to RGB."""
    if isinstance(value, np.ndarray) and value.ndim >= 3:
        return np.asarray(value, dtype=np.uint8)
    if isinstance(value, np.ndarray):
        encoded = np.ascontiguousarray(value).tobytes()
    elif isinstance(value, (bytes, bytearray, memoryview, np.bytes_)):
        encoded = bytes(value)
    else:
        raise TypeError(f"Unsupported RoboTwin image value: {type(value).__name__}")
    encoded = encoded.rstrip(b"\0")
    image = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Failed to decode RoboTwin/XPolicyLab JPEG image.")
    # Legacy files were encoded by passing RGB directly to OpenCV, so imdecode's
    # BGR result is already the original RGB. New files carry XPL-RGB1 and need
    # exactly one BGR-to-RGB conversion. This matches decode_image_bit upstream.
    if _has_xpolicylab_rgb_marker(encoded):
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def _instruction_candidates(source_dir: Path, episode_id: int) -> list[Path]:
    names = (
        f"episode_{episode_id:07d}.json",
        f"episode_{episode_id}.json",
        f"episode{episode_id}.json",
    )
    return [source_dir / directory / name for directory in ("instruction", "instructions") for name in names]


def load_instruction(
    source_dir: Path,
    episode_id: int,
    instruction_type: str,
    instruction_index: int,
    fallback_task_name: str,
) -> str:
    instruction_path = next((path for path in _instruction_candidates(source_dir, episode_id) if path.exists()), None)
    if instruction_path is None:
        return fallback_task_name.replace("_", " ")

    with instruction_path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    if isinstance(payload, dict):
        instructions = payload.get(instruction_type)
        if not instructions:
            instructions = next((value for value in payload.values() if isinstance(value, list) and value), [])
    elif isinstance(payload, list):
        instructions = payload
    else:
        instructions = []
    if not instructions:
        return fallback_task_name.replace("_", " ")
    return str(instructions[min(instruction_index, len(instructions) - 1)])


def _read_xpolicylab_episode(src: h5py.File) -> tuple[np.ndarray, np.ndarray, dict[str, h5py.Dataset], int, int]:
    left_state = np.asarray(src["state/left_arm_joint_states"], dtype=np.float32)
    right_state = np.asarray(src["state/right_arm_joint_states"], dtype=np.float32)
    left_action = np.asarray(src["action/left_arm_joint_states"], dtype=np.float32)
    right_action = np.asarray(src["action/right_arm_joint_states"], dtype=np.float32)
    qpos = np.concatenate(
        [
            left_state,
            np.asarray(src["state/left_ee_joint_states"], dtype=np.float32).reshape(-1, 1),
            right_state,
            np.asarray(src["state/right_ee_joint_states"], dtype=np.float32).reshape(-1, 1),
        ],
        axis=1,
    )
    actions = np.concatenate(
        [
            left_action,
            np.asarray(src["action/left_ee_joint_states"], dtype=np.float32).reshape(-1, 1),
            right_action,
            np.asarray(src["action/right_ee_joint_states"], dtype=np.float32).reshape(-1, 1),
        ],
        axis=1,
    )
    cameras = {dst: src[f"vision/{source}/colors"] for source, dst in XPOLICY_CAMERA_MAP.items()}
    return qpos, actions, cameras, left_state.shape[1], right_state.shape[1]


def _read_legacy_episode(src: h5py.File) -> tuple[np.ndarray, np.ndarray, dict[str, h5py.Dataset], int, int]:
    left_arm = np.asarray(src["joint_action/left_arm"], dtype=np.float32)
    right_arm = np.asarray(src["joint_action/right_arm"], dtype=np.float32)
    states = np.concatenate(
        [
            left_arm,
            np.asarray(src["joint_action/left_gripper"], dtype=np.float32).reshape(-1, 1),
            right_arm,
            np.asarray(src["joint_action/right_gripper"], dtype=np.float32).reshape(-1, 1),
        ],
        axis=1,
    )
    if states.shape[0] < 2:
        raise ValueError("Legacy episode has fewer than two states.")
    cameras = {dst: src[f"observation/{source}/rgb"] for source, dst in LEGACY_CAMERA_MAP.items()}
    return states[:-1], states[1:], cameras, left_arm.shape[1], right_arm.shape[1]


def convert_episode(raw_hdf5_path: Path, output_hdf5_path: Path, instruction: str) -> None:
    with h5py.File(raw_hdf5_path, "r") as src:
        if "action" in src and "state" in src and "vision" in src:
            qpos, actions, camera_datasets, left_arm_dim, right_arm_dim = _read_xpolicylab_episode(src)
        elif "joint_action" in src and "observation" in src:
            qpos, actions, camera_datasets, left_arm_dim, right_arm_dim = _read_legacy_episode(src)
        else:
            raise ValueError(f"Unsupported RoboTwin HDF5 schema: {raw_hdf5_path}")

        length = min(len(qpos), len(actions), *(len(dataset) for dataset in camera_datasets.values()))
        if length < 2:
            raise ValueError(f"Episode {raw_hdf5_path} has fewer than two aligned steps.")
        qpos, actions = qpos[:length], actions[:length]
        images = {
            camera_name: np.stack([decode_robotwin_image(dataset[index]) for index in range(length)])
            for camera_name, dataset in camera_datasets.items()
        }

    output_hdf5_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output_hdf5_path, "w") as dst:
        dst.attrs["source_format"] = "robotwin_xpolicylab"
        dst.create_dataset("action", data=actions, dtype=np.float32)
        dst.create_dataset("language_raw", data=np.bytes_(instruction))
        obs = dst.create_group("observations")
        obs.create_dataset("qpos", data=qpos, dtype=np.float32)
        obs.create_dataset("left_arm_dim", data=np.full((length,), left_arm_dim, dtype=np.int32))
        obs.create_dataset("right_arm_dim", data=np.full((length,), right_arm_dim, dtype=np.int32))
        image_group = obs.create_group("images")
        for camera_name, frames in images.items():
            image_group.create_dataset(
                camera_name,
                data=frames,
                dtype=np.uint8,
                chunks=(1, *frames.shape[1:]),
                compression="lzf",
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert RoboTwin/XPolicyLab episodes to Phi-WAM HDF5 format.")
    parser.add_argument("--robotwin-root", default="RoboTwin")
    parser.add_argument("--task-name", required=True)
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument(
        "--source-dir",
        default=None,
        help="Embodiment directory containing data/ and instruction/. Defaults to the official RoboTwin layout.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Defaults to resources/robotwin_converted/<task>-<config> under the current project.",
    )
    parser.add_argument("--num-episodes", type=int, default=None)
    parser.add_argument("--instruction-type", default="seen")
    parser.add_argument("--instruction-index", type=int, default=0)
    args = parser.parse_args()

    robotwin_root = Path(args.robotwin_root).expanduser().resolve()
    source_dir = Path(args.source_dir).expanduser().resolve() if args.source_dir else (
        robotwin_root / "data" / args.task_config / args.task_name / "aloha_agilex"
    )
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else (
        Path.cwd() / "resources" / "robotwin_converted" / f"{args.task_name}-{args.task_config}"
    )

    raw_data_dir = source_dir / "data" if (source_dir / "data").is_dir() else source_dir
    raw_hdf5_paths = sorted(raw_data_dir.glob("episode*.hdf5"), key=natural_episode_id)
    if args.num_episodes is not None:
        raw_hdf5_paths = raw_hdf5_paths[: args.num_episodes]
    if not raw_hdf5_paths:
        raise FileNotFoundError(f"No episode*.hdf5 files found in {raw_data_dir}")

    print(f"Converting {len(raw_hdf5_paths)} episodes from {source_dir} to {output_dir}")
    for raw_hdf5_path in raw_hdf5_paths:
        episode_id = natural_episode_id(raw_hdf5_path)
        instruction = load_instruction(
            source_dir,
            episode_id,
            args.instruction_type,
            args.instruction_index,
            args.task_name,
        )
        output_hdf5_path = output_dir / f"{args.task_name}+episode_{episode_id:07d}.hdf5"
        convert_episode(raw_hdf5_path, output_hdf5_path, instruction)
        print(f"  episode {episode_id}: {output_hdf5_path}")

    print("Done.")


if __name__ == "__main__":
    main()
