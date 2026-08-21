#!/usr/bin/env python3
"""
Convert local LeRobot v2.1 Franka episodes directly to a single TFDS/RLDS dataset.

The converter is tailored to datasets with the following fields:

* observation.images.cam_top: RGB video
* observation.eef_pose: [x, y, z, qw, qx, qy, qz]
* observation.state: [..., gripper]
* action: [target_x, target_y, target_z, target_qw, target_qx, target_qy,
  target_qz, gripper]

The generated action is compatible with UniVLA's 7-D EEF decoder:

    [delta_x, delta_y, delta_z, rotvec_x, rotvec_y, rotvec_z, gripper]

where q_target = axis_angle_to_quaternion(rotvec) * q_current.

Example:

    python vla-scripts/convert_lerobot_v21_top_to_rlds.py \
        --input-root <LEROBOT_ROOT> \
        --output-dir <RLDS_OUTPUT_ROOT> \
        --tasks task_14 task_15 task_16 \
        --dataset-name franka_top_rlds
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Sequence, Tuple

import numpy as np


os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("NO_GCE_CHECK", "true")

LOGGER = logging.getLogger("lerobot_v21_top_to_rlds")
DEFAULT_CAMERA_KEY = "observation.images.cam_top"


@dataclass(frozen=True)
class EpisodeSource:
    task_name: str
    episode_index: int
    expected_length: int
    instruction: str
    parquet_path: Path
    video_path: Path

    @property
    def key(self) -> str:
        return f"{self.task_name}_episode_{self.episode_index:06d}"


def _import_pyarrow_parquet():
    try:
        import pyarrow.parquet as pq
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Missing dependency `pyarrow`. Install conversion dependencies with "
            "`pip install pyarrow av tensorflow==2.15.0 tensorflow-datasets==4.9.3 "
            "tensorflow-metadata==1.14.0`."
        ) from exc
    return pq


def _import_av():
    try:
        import av
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Missing dependency `av`. Install conversion dependencies with "
            "`pip install pyarrow av tensorflow==2.15.0 tensorflow-datasets==4.9.3 "
            "tensorflow-metadata==1.14.0`."
        ) from exc
    return av


def _import_tfds():
    try:
        import tensorflow_datasets as tfds
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Missing dependency `tensorflow-datasets`. Install conversion dependencies with "
            "`pip install pyarrow av tensorflow==2.15.0 tensorflow-datasets==4.9.3 "
            "tensorflow-metadata==1.14.0`."
        ) from exc
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow/TFDS is installed but its dependency versions are incompatible. "
            "For TensorFlow 2.15, install `tensorflow-datasets==4.9.3 tensorflow-metadata==1.14.0`."
        ) from exc
    # Disable TFDS' best-effort lookup of public dataset metadata on GCS. This
    # assignment must happen before constructing the dynamic DatasetBuilder;
    # otherwise an offline cluster can spend minutes retrying the metadata URL.
    tfds.core.utils.gcs_utils._is_gcs_disabled = True
    return tfds


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def quaternion_multiply_wxyz(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Multiply batches of wxyz quaternions."""
    lw, lx, ly, lz = np.moveaxis(np.asarray(left), -1, 0)
    rw, rx, ry, rz = np.moveaxis(np.asarray(right), -1, 0)
    return np.stack(
        [
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ],
        axis=-1,
    )


def quaternion_to_rotvec_wxyz(quaternion: np.ndarray, epsilon: float = 1e-8) -> np.ndarray:
    """Convert wxyz quaternions to shortest-path axis-angle rotation vectors."""
    quaternion = np.asarray(quaternion, dtype=np.float64)
    norm = np.linalg.norm(quaternion, axis=-1, keepdims=True)
    if np.any(norm < epsilon):
        raise ValueError("Encountered a zero-norm quaternion.")
    quaternion = quaternion / norm

    # q and -q encode the same rotation. Keeping w >= 0 selects angles in [0, pi].
    quaternion = np.where(quaternion[..., :1] < 0.0, -quaternion, quaternion)
    scalar = np.clip(quaternion[..., :1], -1.0, 1.0)
    vector = quaternion[..., 1:]
    vector_norm = np.linalg.norm(vector, axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(vector_norm, scalar)
    scale = np.divide(angle, vector_norm, out=np.full_like(angle, 2.0), where=vector_norm > epsilon)
    return vector * scale


def absolute_target_to_delta_action(eef_pose: np.ndarray, absolute_action: np.ndarray) -> np.ndarray:
    """
    Convert absolute target poses to world-frame delta EEF actions.

    Both pose quaternions use wxyz ordering. The relative quaternion is
    q_target * inverse(q_current), matching deployment's left-multiplication:
    q_target = q_delta * q_current.
    """
    eef_pose = np.asarray(eef_pose, dtype=np.float64)
    absolute_action = np.asarray(absolute_action, dtype=np.float64)
    if eef_pose.ndim != 2 or eef_pose.shape[1] != 7:
        raise ValueError(f"Expected `observation.eef_pose` shape [T, 7], got {eef_pose.shape}.")
    if absolute_action.ndim != 2 or absolute_action.shape[1] != 8:
        raise ValueError(f"Expected `action` shape [T, 8], got {absolute_action.shape}.")
    if eef_pose.shape[0] != absolute_action.shape[0]:
        raise ValueError(
            f"Pose/action length mismatch: {eef_pose.shape[0]} poses versus {absolute_action.shape[0]} actions."
        )

    current_quaternion = eef_pose[:, 3:7]
    target_quaternion = absolute_action[:, 3:7]
    current_inverse = current_quaternion.copy()
    current_inverse[:, 1:] *= -1.0
    relative_quaternion = quaternion_multiply_wxyz(target_quaternion, current_inverse)

    delta_position = absolute_action[:, :3] - eef_pose[:, :3]
    delta_rotation = quaternion_to_rotvec_wxyz(relative_quaternion)
    gripper = absolute_action[:, 7:8]
    return np.concatenate([delta_position, delta_rotation, gripper], axis=-1).astype(np.float32)


def discover_episodes(input_root: Path, task_names: Sequence[str], camera_key: str) -> List[EpisodeSource]:
    sources: List[EpisodeSource] = []
    for task_name in task_names:
        task_dir = input_root / task_name
        info_path = task_dir / "meta" / "info.json"
        episodes_path = task_dir / "meta" / "episodes.jsonl"
        tasks_path = task_dir / "meta" / "tasks.jsonl"
        for required_path in (info_path, episodes_path, tasks_path):
            if not required_path.is_file():
                raise FileNotFoundError(f"Missing required LeRobot metadata file: {required_path}")

        info = read_json(info_path)
        if info.get("codebase_version") != "v2.1":
            raise ValueError(
                f"{task_dir} has codebase_version={info.get('codebase_version')!r}; this converter requires v2.1."
            )
        camera_feature = info.get("features", {}).get(camera_key)
        if not camera_feature or camera_feature.get("dtype") != "video":
            raise KeyError(f"{task_dir} does not define video feature `{camera_key}`.")

        task_by_index = {int(item["task_index"]): str(item["task"]) for item in read_jsonl(tasks_path)}
        episode_records = read_jsonl(episodes_path)
        chunks_size = int(info.get("chunks_size", 1000))
        data_template = str(info["data_path"])
        video_template = str(info["video_path"])

        for episode in episode_records:
            episode_index = int(episode["episode_index"])
            episode_chunk = episode_index // chunks_size
            task_strings = episode.get("tasks") or []
            if task_strings:
                instruction = str(task_strings[0])
            elif len(task_by_index) == 1:
                instruction = next(iter(task_by_index.values()))
            else:
                raise ValueError(f"Cannot resolve language instruction for {task_name} episode {episode_index}.")

            format_values = {
                "episode_chunk": episode_chunk,
                "episode_index": episode_index,
                "video_key": camera_key,
            }
            parquet_path = task_dir / data_template.format(**format_values)
            video_path = task_dir / video_template.format(**format_values)
            if not parquet_path.is_file():
                raise FileNotFoundError(f"Missing episode parquet: {parquet_path}")
            if not video_path.is_file():
                raise FileNotFoundError(f"Missing top-camera video: {video_path}")

            sources.append(
                EpisodeSource(
                    task_name=task_name,
                    episode_index=episode_index,
                    expected_length=int(episode["length"]),
                    instruction=instruction,
                    parquet_path=parquet_path,
                    video_path=video_path,
                )
            )

        if len(episode_records) != int(info["total_episodes"]):
            raise ValueError(
                f"{task_dir}: metadata lists {len(episode_records)} episodes, "
                f"but info.json says {info['total_episodes']}."
            )

    if not sources:
        raise ValueError("No episodes were discovered.")
    return sources


def load_episode_arrays(source: EpisodeSource) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pq = _import_pyarrow_parquet()
    table = pq.read_table(
        source.parquet_path,
        columns=["observation.eef_pose", "observation.state", "action"],
    )
    eef_pose = np.asarray(table["observation.eef_pose"].to_pylist(), dtype=np.float32)
    observation_state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    absolute_action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    if table.num_rows != source.expected_length:
        raise ValueError(
            f"{source.key}: parquet has {table.num_rows} rows, metadata expects {source.expected_length}."
        )
    if observation_state.ndim != 2 or observation_state.shape[1] < 1:
        raise ValueError(f"{source.key}: invalid observation.state shape {observation_state.shape}.")
    delta_action = absolute_target_to_delta_action(eef_pose, absolute_action)
    gripper_state = observation_state[:, -1:].astype(np.float32)
    return eef_pose, gripper_state, delta_action


def video_frame_count(video_path: Path) -> int:
    av = _import_av()
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        if stream.frames:
            return int(stream.frames)
        return sum(1 for _ in container.decode(video=0))


def decode_resized_video(video_path: Path, image_height: int, image_width: int) -> Iterator[np.ndarray]:
    av = _import_av()
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in container.decode(video=0):
            resized = frame.reformat(width=image_width, height=image_height, format="rgb24")
            yield np.asarray(resized.to_ndarray(), dtype=np.uint8)


def validate_sources(sources: Sequence[EpisodeSource], decode_videos: bool = False) -> Dict[str, Any]:
    actions = []
    task_counts: Dict[str, Dict[str, int]] = {}
    for number, source in enumerate(sources, start=1):
        _, _, delta_action = load_episode_arrays(source)
        frame_count = video_frame_count(source.video_path)
        if frame_count != source.expected_length:
            raise ValueError(
                f"{source.key}: top video has {frame_count} frames, metadata expects {source.expected_length}."
            )
        if decode_videos:
            decoded_count = sum(1 for _ in decode_resized_video(source.video_path, 32, 32))
            if decoded_count != source.expected_length:
                raise ValueError(
                    f"{source.key}: decoded {decoded_count} frames, metadata expects {source.expected_length}."
                )

        actions.append(delta_action)
        counts = task_counts.setdefault(source.task_name, {"episodes": 0, "frames": 0})
        counts["episodes"] += 1
        counts["frames"] += source.expected_length
        if number == 1 or number % 10 == 0 or number == len(sources):
            LOGGER.info("Validated %d/%d episodes", number, len(sources))

    all_actions = np.concatenate(actions, axis=0)
    return {
        "total_episodes": len(sources),
        "total_frames": int(all_actions.shape[0]),
        "tasks": task_counts,
        "action": {
            "min": all_actions.min(axis=0).tolist(),
            "q01": np.quantile(all_actions, 0.01, axis=0).tolist(),
            "mean": all_actions.mean(axis=0).tolist(),
            "q99": np.quantile(all_actions, 0.99, axis=0).tolist(),
            "max": all_actions.max(axis=0).tolist(),
        },
    }


def make_builder_class(tfds):
    class LeRobotV21TopRlds(tfds.core.GeneratorBasedBuilder, skip_registration=True):
        """Runtime-configured builder for the local Franka top-camera dataset."""

        def __init__(
            self,
            *,
            sources: Sequence[EpisodeSource],
            dataset_name: str,
            output_dir: Path,
            version: str,
            image_height: int,
            image_width: int,
            image_encoding: str,
        ):
            self.name = dataset_name
            self.VERSION = tfds.core.Version(version)
            self._sources = tuple(sources)
            self._image_height = image_height
            self._image_width = image_width
            self._image_encoding = image_encoding
            self.__module__ = "convert_lerobot_v21_top_to_rlds"
            super().__init__(data_dir=str(output_dir), file_format="tfrecord")

        def _info(self):
            return tfds.core.DatasetInfo(
                builder=self,
                description=(
                    "Franka demonstrations converted directly from LeRobot v2.1. "
                    "Contains the top RGB camera and 7-D relative EEF actions."
                ),
                features=tfds.features.FeaturesDict(
                    {
                        "steps": tfds.features.Dataset(
                            {
                                "observation": tfds.features.FeaturesDict(
                                    {
                                        "image": tfds.features.Image(
                                            shape=(self._image_height, self._image_width, 3),
                                            dtype=np.uint8,
                                            encoding_format=self._image_encoding,
                                            doc="Franka top-camera RGB observation.",
                                        ),
                                        "eef_pose": tfds.features.Tensor(
                                            shape=(7,),
                                            dtype=np.float32,
                                            doc="Current EEF pose [x, y, z, qw, qx, qy, qz].",
                                        ),
                                        "gripper_state": tfds.features.Tensor(
                                            shape=(1,),
                                            dtype=np.float32,
                                            doc="Measured gripper state.",
                                        ),
                                    }
                                ),
                                "action": tfds.features.Tensor(
                                    shape=(7,),
                                    dtype=np.float32,
                                    doc="Delta EEF action [dxyz, rotation_vector, open_gripper].",
                                ),
                                "discount": tfds.features.Scalar(dtype=np.float32),
                                "reward": tfds.features.Scalar(dtype=np.float32),
                                "is_first": tfds.features.Scalar(dtype=np.bool_),
                                "is_last": tfds.features.Scalar(dtype=np.bool_),
                                "is_terminal": tfds.features.Scalar(dtype=np.bool_),
                                "language_instruction": tfds.features.Text(),
                            }
                        ),
                        "episode_metadata": tfds.features.FeaturesDict(
                            {
                                "task_name": tfds.features.Text(),
                                "episode_index": tfds.features.Scalar(dtype=np.int64),
                                "source_parquet": tfds.features.Text(),
                                "source_video": tfds.features.Text(),
                            }
                        ),
                    }
                ),
                supervised_keys=None,
                homepage="",
                citation="",
            )

        def _split_generators(self, dl_manager):
            del dl_manager
            return {"train": self._generate_examples()}

        def _generate_examples(self):
            for number, source in enumerate(self._sources, start=1):
                eef_pose, gripper_state, action = load_episode_arrays(source)
                frames = decode_resized_video(source.video_path, self._image_height, self._image_width)
                episode = []
                decoded_count = 0
                for index, frame in enumerate(frames):
                    if index >= source.expected_length:
                        raise ValueError(f"{source.key}: video contains more frames than parquet rows.")
                    is_last = index == source.expected_length - 1
                    episode.append(
                        {
                            "observation": {
                                "image": frame,
                                "eef_pose": eef_pose[index],
                                "gripper_state": gripper_state[index],
                            },
                            "action": action[index],
                            "discount": np.float32(1.0),
                            "reward": np.float32(is_last),
                            "is_first": index == 0,
                            "is_last": is_last,
                            "is_terminal": is_last,
                            "language_instruction": source.instruction,
                        }
                    )
                    decoded_count += 1

                if decoded_count != source.expected_length:
                    raise ValueError(
                        f"{source.key}: decoded {decoded_count} video frames, expected {source.expected_length}."
                    )
                LOGGER.info(
                    "Converting episode %d/%d: %s (%d frames)",
                    number,
                    len(self._sources),
                    source.key,
                    decoded_count,
                )
                yield source.key, {
                    "steps": episode,
                    "episode_metadata": {
                        "task_name": source.task_name,
                        "episode_index": np.int64(source.episode_index),
                        "source_parquet": str(source.parquet_path),
                        "source_video": str(source.video_path),
                    },
                }

    return LeRobotV21TopRlds


def safe_remove_dataset_dir(dataset_dir: Path, output_dir: Path) -> None:
    dataset_dir = dataset_dir.resolve()
    output_dir = output_dir.resolve()
    if output_dir not in dataset_dir.parents:
        raise ValueError(f"Refusing to remove dataset path outside output root: {dataset_dir}")
    if len(dataset_dir.relative_to(output_dir).parts) < 2:
        raise ValueError(f"Refusing to remove an unexpectedly broad dataset path: {dataset_dir}")
    shutil.rmtree(dataset_dir)


def convert_to_rlds(
    sources: Sequence[EpisodeSource],
    output_dir: Path,
    dataset_name: str,
    version: str,
    image_height: int,
    image_width: int,
    image_encoding: str,
    overwrite: bool,
) -> Path:
    tfds = _import_tfds()
    builder_class = make_builder_class(tfds)
    builder = builder_class(
        sources=sources,
        dataset_name=dataset_name,
        output_dir=output_dir,
        version=version,
        image_height=image_height,
        image_width=image_width,
        image_encoding=image_encoding,
    )
    dataset_dir = Path(str(builder.data_dir))
    if dataset_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output dataset already exists: {dataset_dir}. Pass `--overwrite` to rebuild this exact dataset."
            )
        LOGGER.warning("Removing existing dataset version: %s", dataset_dir)
        safe_remove_dataset_dir(dataset_dir, output_dir)

    builder.download_and_prepare(
        download_config=tfds.download.DownloadConfig(try_download_gcs=False, verify_ssl=False)
    )
    return Path(str(builder.data_dir))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert LeRobot v2.1 Franka episodes directly to a top-camera TFDS/RLDS dataset."
    )
    parser.add_argument("--input-root", type=Path, required=True, help="Directory containing task_*/ directories.")
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["task_14", "task_15", "task_16"],
        help="Task directory names to merge.",
    )
    parser.add_argument("--output-dir", type=Path, help="TFDS data root. Required unless --validate-only is used.")
    parser.add_argument("--dataset-name", default="franka_top_rlds")
    parser.add_argument("--version", default="0.1.0")
    parser.add_argument("--camera-key", default=DEFAULT_CAMERA_KEY)
    parser.add_argument("--image-height", type=int, default=224)
    parser.add_argument("--image-width", type=int, default=224)
    parser.add_argument("--image-encoding", choices=("jpeg", "png"), default="jpeg")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate Parquet/action/video alignment without importing TensorFlow or writing output.",
    )
    parser.add_argument(
        "--decode-check",
        action="store_true",
        help="During validation, fully decode all videos instead of trusting header frame counts.",
    )
    parser.add_argument("--max-episodes", type=int, default=None, help="Optional smoke-test episode limit.")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    if not re.fullmatch(r"[a-z][a-z0-9_]*", args.dataset_name):
        raise ValueError("`--dataset-name` must be lowercase snake_case.")
    if not re.fullmatch(r"\d+\.\d+\.\d+", args.version):
        raise ValueError("`--version` must have the form X.Y.Z.")
    if args.image_height <= 0 or args.image_width <= 0:
        raise ValueError("Image dimensions must be positive.")
    if args.max_episodes is not None and args.max_episodes <= 0:
        raise ValueError("`--max-episodes` must be positive.")

    input_root = args.input_root.expanduser().resolve()
    sources = discover_episodes(input_root, args.tasks, args.camera_key)
    if args.max_episodes is not None:
        sources = sources[: args.max_episodes]
    LOGGER.info(
        "Discovered %d episodes and %d frames from %s",
        len(sources),
        sum(source.expected_length for source in sources),
        ", ".join(args.tasks),
    )

    summary = validate_sources(sources, decode_videos=args.decode_check)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.validate_only:
        return
    if args.output_dir is None:
        raise ValueError("`--output-dir` is required unless `--validate-only` is used.")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir = convert_to_rlds(
        sources=sources,
        output_dir=output_dir,
        dataset_name=args.dataset_name,
        version=args.version,
        image_height=args.image_height,
        image_width=args.image_width,
        image_encoding=args.image_encoding,
        overwrite=args.overwrite,
    )
    metadata_path = dataset_dir / "conversion_summary.json"
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                **summary,
                "dataset_name": args.dataset_name,
                "version": args.version,
                "camera_key": args.camera_key,
                "image_shape": [args.image_height, args.image_width, 3],
                "action_format": [
                    "delta_x",
                    "delta_y",
                    "delta_z",
                    "rotvec_x",
                    "rotvec_y",
                    "rotvec_z",
                    "open_gripper",
                ],
            },
            file,
            indent=2,
            ensure_ascii=False,
        )
    LOGGER.info("RLDS conversion complete: %s", dataset_dir)


if __name__ == "__main__":
    main()
