#!/usr/bin/env python3
import argparse
import importlib
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml


def load_yaml(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.load(f.read(), Loader=yaml.FullLoader)


def get_task_env(robotwin_root: Path, task_name: str):
    sys.path.insert(0, str(robotwin_root))
    sys.path.insert(0, str(robotwin_root / "policy"))
    sys.path.insert(0, str(robotwin_root / "description" / "utils"))
    envs_module = importlib.import_module(f"envs.{task_name}")
    return getattr(envs_module, task_name)()


def build_args(robotwin_root: Path, task_name: str, task_config: str):
    config_dir = robotwin_root / "task_config"
    args = load_yaml(config_dir / f"{task_config}.yml")
    args["task_name"] = task_name
    args["task_config"] = task_config
    args["ckpt_setting"] = "smoke_qpos_hold"
    args["policy_name"] = "smoke_qpos_hold"
    args["eval_mode"] = True

    embodiment_types = load_yaml(config_dir / "_embodiment_config.yml")
    camera_config = load_yaml(config_dir / "_camera_config.yml")

    head_camera_type = args["camera"]["head_camera_type"]
    args["head_camera_h"] = camera_config[head_camera_type]["h"]
    args["head_camera_w"] = camera_config[head_camera_type]["w"]

    embodiment_type = args.get("embodiment")

    def get_embodiment_file(name: str):
        robot_file = embodiment_types[name]["file_path"]
        if robot_file is None:
            raise ValueError(f"No embodiment file for {name}")
        return robot_file

    if len(embodiment_type) == 1:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["dual_arm_embodied"] = True
    elif len(embodiment_type) == 3:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[1])
        args["embodiment_dis"] = embodiment_type[2]
        args["dual_arm_embodied"] = False
    else:
        raise ValueError("embodiment items should be 1 or 3")

    args["left_embodiment_config"] = load_yaml(robotwin_root / args["left_robot_file"] / "config.yml")
    args["right_embodiment_config"] = load_yaml(robotwin_root / args["right_robot_file"] / "config.yml")
    return args


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test RoboTwin rendering and video logging without a policy ckpt.")
    parser.add_argument("--robotwin-root", required=True)
    parser.add_argument("--task-name", default="beat_block_hammer")
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument("--seed", type=int, default=100000)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--gpu-id", default="0")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    robotwin_root = Path(args.robotwin_root).expanduser().resolve()
    os.chdir(robotwin_root)

    task_args = build_args(robotwin_root, args.task_name, args.task_config)
    save_dir = (
        robotwin_root
        / "eval_result"
        / args.task_name
        / "smoke_qpos_hold"
        / args.task_config
        / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    )
    save_dir.mkdir(parents=True, exist_ok=True)
    task_args["eval_video_save_dir"] = save_dir
    task_args["eval_video_log"] = True

    video_size = f"{task_args['head_camera_w']}x{task_args['head_camera_h']}"
    task_env = get_task_env(robotwin_root, args.task_name)
    task_env.setup_demo(now_ep_num=0, seed=args.seed, is_test=True, **task_args)
    task_env.set_instruction(instruction=f"smoke test {args.task_name}")

    ffmpeg = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            video_size,
            "-framerate",
            "10",
            "-i",
            "-",
            "-pix_fmt",
            "yuv420p",
            "-vcodec",
            "libx264",
            "-crf",
            "23",
            str(save_dir / "smoke_episode0.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    task_env._set_eval_video_ffmpeg(ffmpeg)

    try:
        for _ in range(args.steps):
            observation = task_env.get_obs()
            action = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
            task_env.take_action(action, action_type="qpos")
    finally:
        task_env._del_eval_video_ffmpeg()
        task_env.close_env()

    print(f"Smoke video saved to: {save_dir / 'smoke_episode0.mp4'}")


if __name__ == "__main__":
    main()
