#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path

import cv2
import h5py
import numpy as np


CAMERA_MAP = {
    "head_camera": "cam_high",
    "right_camera": "cam_right_wrist",
    "left_camera": "cam_left_wrist",
}


def natural_episode_id(path: Path) -> int:
    stem = path.stem
    if stem.startswith("episode"):
        return int(stem.replace("episode_", "").replace("episode", ""))
    return -1


def decode_robotwin_image(value):
    if isinstance(value, (bytes, np.bytes_)):
        image = cv2.imdecode(np.frombuffer(bytes(value).rstrip(b"\0"), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Failed to decode RoboTwin JPEG image.")
        return image
    return np.asarray(value)


def load_instruction(source_dir: Path, episode_id: int, instruction_type: str, instruction_index: int) -> str:
    instruction_path = source_dir / "instructions" / f"episode{episode_id}.json"
    if not instruction_path.exists():
        return source_dir.parent.name.replace("_", " ")

    with open(instruction_path, "r", encoding="utf-8") as f:
        instructions_by_type = json.load(f)
    instructions = instructions_by_type.get(instruction_type) or next(iter(instructions_by_type.values()))
    if not instructions:
        return source_dir.parent.name.replace("_", " ")
    return str(instructions[min(instruction_index, len(instructions) - 1)])


def convert_episode(raw_hdf5_path: Path, output_hdf5_path: Path, instruction: str) -> None:
    with h5py.File(raw_hdf5_path, "r") as src:
        left_arm = np.asarray(src["/joint_action/left_arm"], dtype=np.float32)
        left_gripper = np.asarray(src["/joint_action/left_gripper"], dtype=np.float32)[:, None]
        right_arm = np.asarray(src["/joint_action/right_arm"], dtype=np.float32)
        right_gripper = np.asarray(src["/joint_action/right_gripper"], dtype=np.float32)[:, None]
        states = np.concatenate([left_arm, left_gripper, right_arm, right_gripper], axis=1).astype(np.float32)

        if states.shape[0] < 2:
            raise ValueError(f"Episode {raw_hdf5_path} has fewer than 2 states.")

        images = {}
        for src_camera, dst_camera in CAMERA_MAP.items():
            camera_dataset = src[f"/observation/{src_camera}/rgb"]
            frames = [decode_robotwin_image(camera_dataset[idx]) for idx in range(states.shape[0] - 1)]
            images[dst_camera] = np.stack(frames).astype(np.uint8)

    output_hdf5_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output_hdf5_path, "w") as dst:
        dst.create_dataset("action", data=states[1:])
        dst.create_dataset("language_raw", data=np.bytes_(instruction))
        obs = dst.create_group("observations")
        obs.create_dataset("qpos", data=states[:-1])
        obs.create_dataset("left_arm_dim", data=np.full((states.shape[0] - 1,), left_arm.shape[1], dtype=np.int32))
        obs.create_dataset("right_arm_dim", data=np.full((states.shape[0] - 1,), right_arm.shape[1], dtype=np.int32))
        image_group = obs.create_group("images")
        for camera_name, frames in images.items():
            image_group.create_dataset(camera_name, data=frames, dtype=np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert RoboTwin collected data to UniVLA real-world HDF5 format.")
    parser.add_argument("--robotwin-root", required=True)
    parser.add_argument("--task-name", required=True)
    parser.add_argument("--task-config", default="demo_randomized")
    parser.add_argument("--source-dir", default=None, help="Defaults to RoboTwin/data/<task>/<config>.")
    parser.add_argument("--output-dir", default=None, help="Defaults to data/robotwin/<task>-<config> under UniVLA.")
    parser.add_argument("--num-episodes", type=int, default=None)
    parser.add_argument("--instruction-type", default="seen")
    parser.add_argument("--instruction-index", type=int, default=0)
    args = parser.parse_args()

    robotwin_root = Path(args.robotwin_root).expanduser().resolve()
    source_dir = Path(args.source_dir).expanduser().resolve() if args.source_dir else (
        robotwin_root / "data" / args.task_name / args.task_config
    )
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else (
        Path.cwd() / "data" / "robotwin" / f"{args.task_name}-{args.task_config}"
    )

    raw_data_dir = source_dir / "data"
    raw_hdf5_paths = sorted(raw_data_dir.glob("episode*.hdf5"), key=natural_episode_id)
    if args.num_episodes is not None:
        raw_hdf5_paths = raw_hdf5_paths[: args.num_episodes]
    if not raw_hdf5_paths:
        raise FileNotFoundError(f"No episode*.hdf5 files found in {raw_data_dir}")

    print(f"Converting {len(raw_hdf5_paths)} episodes from {source_dir} to {output_dir}")
    for raw_hdf5_path in raw_hdf5_paths:
        episode_id = natural_episode_id(raw_hdf5_path)
        instruction = load_instruction(source_dir, episode_id, args.instruction_type, args.instruction_index)
        output_hdf5_path = output_dir / f"{args.task_name}+episode_{episode_id}.hdf5"
        convert_episode(raw_hdf5_path, output_hdf5_path, instruction)
        print(f"  episode {episode_id}: {output_hdf5_path}")

    print("Done.")


if __name__ == "__main__":
    main()
