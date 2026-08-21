"""Fast RobotWin norm stats from raw HDF5 episodes.

This computes the same state/actions statistics needed by the pi0.5 ALOHA
RobotWin config, but avoids the generic LeRobot dataloader path that reads image
columns and places batches on JAX devices.
"""

from __future__ import annotations

import pathlib

import h5py
import numpy as np
import tqdm
import tyro

import openpi.shared.normalize as normalize
import openpi.training.config as _config
import openpi.transforms as _transforms


def _find_hdf5_files(raw_dir: pathlib.Path) -> list[pathlib.Path]:
    files = sorted(raw_dir.rglob("*.hdf5"))
    if not files:
        raise FileNotFoundError(f"No .hdf5 files found under {raw_dir}")
    return files


def _default_raw_dir(repo_id: str) -> pathlib.Path:
    return pathlib.Path("training_data") / repo_id


def _load_episode(path: pathlib.Path) -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as f:
        state = np.asarray(f["/observations/qpos"][:], dtype=np.float32)
        action = np.asarray(f["/action"][:], dtype=np.float32)

    if state.ndim != 2 or action.ndim != 2:
        raise ValueError(f"Expected 2D qpos/action arrays in {path}, got {state.shape=} {action.shape=}")
    if state.shape[0] != action.shape[0]:
        raise ValueError(f"qpos/action length mismatch in {path}: {state.shape[0]} vs {action.shape[0]}")
    if state.shape[-1] < 14 or action.shape[-1] < 14:
        raise ValueError(f"Expected at least 14 dims in {path}, got {state.shape[-1]} and {action.shape[-1]}")

    return state[:, :14], action[:, :14]


def _action_chunks(action: np.ndarray, horizon: int) -> np.ndarray:
    episode_len = action.shape[0]
    indices = np.arange(episode_len)[:, None] + np.arange(horizon)[None, :]
    indices = np.minimum(indices, episode_len - 1)
    return action[indices]


def main(config_name: str, raw_dir: pathlib.Path | None = None) -> None:
    config = _config.get_config(config_name)
    data_config = config.data.create(config.assets_dirs, config.model)
    if data_config.repo_id is None:
        raise ValueError("Data config must have a repo_id")

    raw_dir = raw_dir or _default_raw_dir(data_config.repo_id)
    raw_dir = raw_dir.expanduser().resolve()
    hdf5_files = _find_hdf5_files(raw_dir)

    horizon = config.model.action_horizon
    delta_mask = np.asarray(_transforms.make_bool_mask(6, -1, 6, -1), dtype=bool)

    state_stats = normalize.RunningStats()
    action_stats = normalize.RunningStats()
    num_frames = 0

    for ep_path in tqdm.tqdm(hdf5_files, desc="Computing RobotWin stats"):
        state, action = _load_episode(ep_path)
        chunks = _action_chunks(action, horizon)

        # Match LeRobot + AlohaInputs(adapt_to_pi=False) + DeltaActions:
        # arm joints are deltas from the current state, grippers stay absolute.
        chunks[..., delta_mask] -= state[:, None, delta_mask]

        state_stats.update(state)
        action_stats.update(chunks)
        num_frames += state.shape[0]

    norm_stats = {
        "state": state_stats.get_statistics(),
        "actions": action_stats.get_statistics(),
    }

    output_path = config.assets_dirs / data_config.repo_id
    print(f"Processed episodes: {len(hdf5_files)}")
    print(f"Processed frame samples: {num_frames}")
    print(f"Action horizon: {horizon}")
    print(f"Writing stats to: {output_path}")
    normalize.save(output_path, norm_stats)


if __name__ == "__main__":
    tyro.cli(main)
