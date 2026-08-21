#!/usr/bin/env python3
import argparse
import csv
import os
import shutil
from pathlib import Path

import h5py
import numpy as np


ARM_SLICES = {
    "left": slice(0, 6),
    "right": slice(7, 13),
}
GRIPPER_INDICES = {
    "left": 6,
    "right": 13,
}


def find_hdf5_files(input_dir: Path) -> list[Path]:
    paths = [
        path
        for path in input_dir.rglob("*.hdf5")
        if "features" not in path.name and "mirror" not in path.name
    ]
    return sorted(paths)


def l2_mean(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return float(np.linalg.norm(values, axis=1).mean())


def episode_motion_stats(path: Path, include_gripper: bool) -> dict[str, float]:
    with h5py.File(path, "r") as root:
        qpos = np.asarray(root["/observations/qpos"], dtype=np.float32)
        action = np.asarray(root["/action"], dtype=np.float32)

    if qpos.shape != action.shape:
        raise ValueError(f"{path} has mismatched qpos/action shapes: {qpos.shape} vs {action.shape}")
    if action.shape[1] < 14:
        raise ValueError(f"{path} action dim is {action.shape[1]}, expected at least 14 for dual-arm qpos.")

    delta = action - qpos
    left_delta = delta[:, ARM_SLICES["left"]]
    right_delta = delta[:, ARM_SLICES["right"]]

    if include_gripper:
        left_delta = np.concatenate([left_delta, delta[:, GRIPPER_INDICES["left"] : GRIPPER_INDICES["left"] + 1]], axis=1)
        right_delta = np.concatenate(
            [right_delta, delta[:, GRIPPER_INDICES["right"] : GRIPPER_INDICES["right"] + 1]],
            axis=1,
        )

    left_motion = l2_mean(left_delta)
    right_motion = l2_mean(right_delta)
    eps = 1e-12
    return {
        "left_motion": left_motion,
        "right_motion": right_motion,
        "left_right_ratio": left_motion / max(right_motion, eps),
        "right_left_ratio": right_motion / max(left_motion, eps),
        "left_range": l2_mean(np.ptp(action[:, ARM_SLICES["left"]], axis=0, keepdims=True)),
        "right_range": l2_mean(np.ptp(action[:, ARM_SLICES["right"]], axis=0, keepdims=True)),
        "num_steps": float(action.shape[0]),
    }


def is_selected(stats: dict[str, float], arm: str, dominance_ratio: float, inactive_max_motion: float | None) -> bool:
    other = "right" if arm == "left" else "left"
    arm_motion = stats[f"{arm}_motion"]
    other_motion = stats[f"{other}_motion"]
    if arm_motion < dominance_ratio * max(other_motion, 1e-12):
        return False
    if inactive_max_motion is not None and other_motion > inactive_max_motion:
        return False
    return True


def link_or_copy(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "copy":
        shutil.copy2(src, dst)
    elif mode == "hardlink":
        os.link(src, dst)
    elif mode == "symlink":
        dst.symlink_to(src.resolve())
    else:
        raise ValueError(f"Unknown mode: {mode}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Filter converted RoboTwin HDF5 episodes by left/right arm motion dominance."
    )
    parser.add_argument("--input-dir", required=True, help="Converted RoboTwin HDF5 directory, e.g. stack_bowls_two-demo_clean.")
    parser.add_argument("--output-dir", required=True, help="Directory to write selected episodes.")
    parser.add_argument("--arm", choices=["left", "right"], default="left", help="Dominant arm to select.")
    parser.add_argument(
        "--dominance-ratio",
        type=float,
        default=2.0,
        help="Select if dominant arm mean delta >= ratio * other arm mean delta.",
    )
    parser.add_argument(
        "--inactive-max-motion",
        type=float,
        default=None,
        help="Optional strict cap for the non-dominant arm mean delta. Omit for ratio-only filtering.",
    )
    parser.add_argument(
        "--include-gripper",
        action="store_true",
        help="Include gripper deltas in the left/right motion score. Default only uses 6 arm joints.",
    )
    parser.add_argument("--mode", choices=["symlink", "copy", "hardlink"], default="symlink")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    report_path = output_dir / "arm_filter_report.csv"
    selected_path = output_dir / "selected_episodes.txt"

    paths = find_hdf5_files(input_dir)
    if not paths:
        raise FileNotFoundError(f"No HDF5 files found in {input_dir}")

    rows = []
    selected = []
    for path in paths:
        stats = episode_motion_stats(path, include_gripper=args.include_gripper)
        keep = is_selected(stats, args.arm, args.dominance_ratio, args.inactive_max_motion)
        rows.append({"file": str(path), "selected": int(keep), **stats})
        if keep:
            selected.append(path)

    print(
        f"Selected {len(selected)}/{len(paths)} episodes where {args.arm} arm dominates "
        f"by ratio >= {args.dominance_ratio}."
    )
    if args.inactive_max_motion is not None:
        print(f"Also enforced non-dominant arm mean delta <= {args.inactive_max_motion}.")

    if args.dry_run:
        for path in selected:
            print(path)
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    for path in selected:
        link_or_copy(path, output_dir / path.name, args.mode)

    with open(report_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "file",
                "selected",
                "left_motion",
                "right_motion",
                "left_right_ratio",
                "right_left_ratio",
                "left_range",
                "right_range",
                "num_steps",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    with open(selected_path, "w", encoding="utf-8") as f:
        for path in selected:
            f.write(f"{path}\n")

    print(f"Filtered dataset: {output_dir}")
    print(f"Report: {report_path}")
    print(f"Selected list: {selected_path}")


if __name__ == "__main__":
    main()
