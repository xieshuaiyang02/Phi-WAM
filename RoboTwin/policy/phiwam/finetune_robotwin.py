import json
import math
import os
import pickle
import random
from bisect import bisect_right
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import cv2
import draccus
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import tqdm
import wandb
from accelerate import Accelerator, DistributedDataParallelKwargs, PartialState
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from PIL import Image
from torch.distributed.elastic.multiprocessing.errors import record
from torch.nn.utils.rnn import pad_sequence
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor, BitsAndBytesConfig

from latent_action_model.genie.modules.lam import ControllableDINOLatentActionModel
from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
from prismatic.models.backbones.llm.prompting import PurePromptBuilder
from prismatic.models.policy.transformer_utils import MAPBlock


os.environ["TOKENIZERS_PARALLELISM"] = "false"


DECODER_ARCH_LEGACY_CONCAT = "legacy_concat"
DECODER_ARCH_TYPED_DUAL_POOL_GATED = "typed_dual_pool_gated_v1"


def find_all_hdf5(dataset_dir: Path) -> list[str]:
    hdf5_files = []
    for root, _, files in os.walk(dataset_dir):
        for filename in files:
            if filename.endswith(".hdf5") and "features" not in filename and "mirror" not in filename:
                hdf5_files.append(os.path.join(root, filename))
    hdf5_files.sort()
    print(f"Found {len(hdf5_files)} RoboTwin HDF5 files.")
    return hdf5_files


def read_instruction(root: h5py.File, dataset_path: str) -> str:
    if "language_raw" in root:
        raw = root["language_raw"][()]
        if isinstance(raw, np.ndarray):
            raw = raw.item() if raw.shape == () else raw.tolist()
        if isinstance(raw, bytes):
            return raw.decode("utf-8")
        return str(raw)

    instruction_path = Path(dataset_path).parent / "instructions.json"
    if instruction_path.exists():
        with open(instruction_path, "r", encoding="utf-8") as f:
            instructions = json.load(f).get("instructions", [])
        if instructions:
            return str(instructions[0])

    return Path(dataset_path).stem.split("+")[0].replace("_", " ")


def decode_image(value):
    if isinstance(value, (bytes, np.bytes_)):
        image = cv2.imdecode(np.frombuffer(bytes(value).rstrip(b"\0"), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Failed to decode image bytes from HDF5.")
        return image
    return np.asarray(value)


def parse_camera_names(camera_names: str | Sequence[str], fallback: str = "cam_high") -> list[str]:
    if isinstance(camera_names, str):
        names = [name.strip() for name in camera_names.split(",") if name.strip()]
    else:
        names = [str(name).strip() for name in camera_names if str(name).strip()]
    return names or [fallback]


def compose_camera_image(images: Sequence[np.ndarray | Image.Image]) -> Image.Image:
    pil_images = [
        image.convert("RGB") if isinstance(image, Image.Image) else Image.fromarray(image.astype(np.uint8)).convert("RGB")
        for image in images
    ]
    if len(pil_images) == 1:
        return pil_images[0]

    target_h = pil_images[0].height
    resized = [
        image if image.height == target_h else image.resize((round(image.width * target_h / image.height), target_h))
        for image in pil_images
    ]
    canvas = Image.new("RGB", (sum(image.width for image in resized), target_h))
    x_offset = 0
    for image in resized:
        canvas.paste(image, (x_offset, 0))
        x_offset += image.width
    return canvas


def image_to_pil(image: np.ndarray | Image.Image) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    return Image.fromarray(image.astype(np.uint8)).convert("RGB")


def transform_camera_images(
    images: Sequence[np.ndarray],
    image_transform,
    color_aug=None,
) -> tuple[torch.Tensor, list[Image.Image]]:
    pixel_values = []
    pil_images = []
    for image in images:
        pil_image = Image.fromarray(image.astype(np.uint8)).convert("RGB")
        if color_aug is not None:
            pil_image = color_aug(pil_image)
        transformed = image_transform(pil_image)
        if isinstance(transformed, dict):
            raise TypeError("RoboTwin multi-image training expects a tensor image transform, not a dict.")
        pixel_values.append(transformed)
        pil_images.append(pil_image)
    return torch.stack(pixel_values, dim=0), pil_images


def get_norm_stats(dataset_paths: Sequence[str]) -> dict[str, np.ndarray]:
    all_qpos, all_actions = [], []
    for dataset_path in dataset_paths:
        with h5py.File(dataset_path, "r") as root:
            all_qpos.append(torch.from_numpy(root["/observations/qpos"][()]).float())
            all_actions.append(torch.from_numpy(root["/action"][()]).float())

    all_qpos = torch.cat(all_qpos, dim=0)
    all_actions = torch.cat(all_actions, dim=0)
    action_std = torch.clip(all_actions.std(dim=0), 1e-2, torch.inf)
    qpos_std = torch.clip(all_qpos.std(dim=0), 1e-2, torch.inf)
    return {
        "action_mean": all_actions.mean(dim=0).numpy(),
        "action_std": action_std.numpy(),
        "action_min": all_actions.min(dim=0).values.numpy(),
        "action_max": all_actions.max(dim=0).values.numpy(),
        "qpos_mean": all_qpos.mean(dim=0).numpy(),
        "qpos_std": qpos_std.numpy(),
    }


class RobotWinHDF5Dataset(Dataset):
    def __init__(
        self,
        dataset_paths: Sequence[str],
        camera_names: Sequence[str],
        norm_stats: dict[str, np.ndarray],
        image_transform,
        window_size: int,
        multi_image: bool = True,
        lam_camera_name: Optional[str] = None,
    ):
        self.dataset_paths = list(dataset_paths)
        self.camera_names = list(camera_names)
        self.lam_camera_name = lam_camera_name or self.camera_names[0]
        if self.lam_camera_name not in self.camera_names:
            raise ValueError(
                f"lam_camera_name `{self.lam_camera_name}` must be one of camera_names={self.camera_names}."
            )
        self.norm_stats = norm_stats
        self.image_transform = image_transform
        self.window_size = window_size
        self.multi_image = bool(multi_image)
        self.resize_img = torchvision.transforms.Resize((224, 224))
        self.image_transform_lam = torchvision.transforms.ToTensor()
        self.color_aug = torchvision.transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.05,
        )
        self.episodes = []
        self.window_offsets = [0]
        for dataset_path in self.dataset_paths:
            episode = self._index_episode(dataset_path)
            self.episodes.append(episode)
            self.window_offsets.append(self.window_offsets[-1] + episode["num_windows"])

        print(
            f"Indexed {len(self.episodes)} RoboTwin episodes with "
            f"{self.window_offsets[-1]} valid length-{self.window_size} windows."
        )

    def _index_episode(self, dataset_path: str) -> dict[str, int | str]:
        """Validate one episode and retain metadata only; image arrays stay on disk."""
        with h5py.File(dataset_path, "r") as root:
            qpos = root["/observations/qpos"]
            action = root["/action"]
            if qpos.ndim != 2 or action.ndim != 2:
                raise ValueError(
                    f"{dataset_path} must contain rank-2 qpos/action arrays, "
                    f"got {qpos.shape} and {action.shape}."
                )
            if qpos.shape != action.shape:
                raise ValueError(
                    f"{dataset_path} has mismatched qpos/action shapes: {qpos.shape} vs {action.shape}."
                )

            episode_length = int(action.shape[0])
            for camera_name in self.camera_names:
                image_dataset = root[f"/observations/images/{camera_name}"]
                if len(image_dataset) != episode_length:
                    raise ValueError(
                        f"{dataset_path} camera `{camera_name}` has {len(image_dataset)} frames "
                        f"but {episode_length} actions."
                    )
            if episode_length < self.window_size:
                raise ValueError(
                    f"{dataset_path} is shorter than window_size={self.window_size}: "
                    f"length={episode_length}."
                )
            instruction = read_instruction(root, dataset_path)

        return {
            "path": dataset_path,
            "length": episode_length,
            "num_windows": episode_length - self.window_size + 1,
            "instruction": instruction,
        }

    def __len__(self) -> int:
        return self.window_offsets[-1]

    def __getitem__(self, sample_idx: int) -> dict[str, torch.Tensor | str]:
        sample_idx = int(sample_idx)
        if sample_idx < 0:
            sample_idx += len(self)
        if sample_idx < 0 or sample_idx >= len(self):
            raise IndexError(f"RoboTwin window index {sample_idx} is out of range for dataset length {len(self)}.")

        episode_idx = bisect_right(self.window_offsets, sample_idx) - 1
        episode = self.episodes[episode_idx]
        current_index = sample_idx - self.window_offsets[episode_idx]
        use_history = current_index > 0 and bool(random.randint(0, 1))

        # Match LIBERO's frame-level loading semantics: every valid action-window
        # anchor is an explicit sample.  Only the frames required by that sample
        # are read from HDF5, so the 50-task dataset is never decoded into RAM at once.
        with h5py.File(episode["path"], "r") as root:
            action_chunk = np.asarray(
                root["/action"][current_index : current_index + self.window_size],
                dtype=np.float32,
            )
            qpos = np.asarray(root["/observations/qpos"][current_index], dtype=np.float32)
            current_camera_images = {
                camera_name: decode_image(root[f"/observations/images/{camera_name}"][current_index])
                for camera_name in self.camera_names
            }
            lam_images = root[f"/observations/images/{self.lam_camera_name}"]
            lam_goal_image = decode_image(lam_images[current_index + self.window_size - 1])
            if use_history:
                hist_frame_prev = decode_image(lam_images[current_index - 1])
                hist_frame_goal = decode_image(lam_images[current_index + self.window_size - 2])

        current_camera_image_list = [current_camera_images[name] for name in self.camera_names]
        if self.multi_image:
            pixel_values, _ = transform_camera_images(
                current_camera_image_list,
                self.image_transform,
                self.color_aug,
            )
        else:
            image_vla = compose_camera_image(current_camera_image_list)
            image_vla = self.color_aug(image_vla)
            pixel_values = self.image_transform(image_vla)
        lam_current_image = image_to_pil(current_camera_images[self.lam_camera_name])
        lam_goal_image = image_to_pil(lam_goal_image)

        initial_pixel_values_hist, target_pixel_values_hist = None, None
        if use_history:
            # Previous overlapping latent action is [t - 1, t + H - 2], while
            # the current latent action and continuous target are [t, t + H - 1].
            hist_frame_prev = image_to_pil(hist_frame_prev)
            hist_frame_goal = image_to_pil(hist_frame_goal)
            initial_pixel_values_hist = self.image_transform_lam(self.resize_img(hist_frame_prev))
            target_pixel_values_hist = self.image_transform_lam(self.resize_img(hist_frame_goal))

        action_tensor = torch.from_numpy(
            (action_chunk - self.norm_stats["action_mean"]) / self.norm_stats["action_std"]
        ).float()
        qpos_tensor = torch.from_numpy((qpos - self.norm_stats["qpos_mean"]) / self.norm_stats["qpos_std"]).float()

        return {
            "pixel_values": pixel_values,
            "initial_pixel_values": self.image_transform_lam(self.resize_img(lam_current_image)),
            "target_pixel_values": self.image_transform_lam(self.resize_img(lam_goal_image)),
            "initial_pixel_values_hist": initial_pixel_values_hist,
            "target_pixel_values_hist": target_pixel_values_hist,
            "actions": action_tensor,
            "raw_actions": torch.from_numpy(action_chunk).float(),
            "proprio": qpos_tensor,
            "instruction": episode["instruction"],
        }


@dataclass
class RobotWinCollator:
    pad_token_id: int

    def __call__(self, instances):
        output = {
            "pixel_values": torch.stack([instance["pixel_values"] for instance in instances]),
            "initial_pixel_values": torch.stack([instance["initial_pixel_values"] for instance in instances]),
            "target_pixel_values": torch.stack([instance["target_pixel_values"] for instance in instances]),
            "actions": torch.stack([instance["actions"] for instance in instances]),
            "raw_actions": torch.stack([instance["raw_actions"] for instance in instances]),
            "proprio": torch.stack([instance["proprio"] for instance in instances]),
            "instructions": [instance["instruction"] for instance in instances],
            "with_hist": torch.tensor([instance["initial_pixel_values_hist"] is not None for instance in instances]),
        }
        hist_initial = [instance["initial_pixel_values_hist"] for instance in instances if instance["initial_pixel_values_hist"] is not None]
        hist_target = [instance["target_pixel_values_hist"] for instance in instances if instance["target_pixel_values_hist"] is not None]
        output["initial_pixel_values_hist"] = torch.stack(hist_initial) if hist_initial else []
        output["target_pixel_values_hist"] = torch.stack(hist_target) if hist_target else []
        return output


class ActionDecoder(nn.Module):
    def __init__(
        self,
        window_size: int,
        action_dim: int,
        proprio_dim: int,
        hidden_dim: int = 512,
        visual_dim: int = 4096,
        decoder_arch: str = DECODER_ARCH_LEGACY_CONCAT,
        future_gate_init_bias: float = -1.0,
    ):
        super().__init__()
        self.window_size = window_size
        self.action_dim = action_dim
        self.decoder_arch = decoder_arch
        self.latent_action_pool = MAPBlock(
            n_latents=1,
            vis_dim=visual_dim,
            embed_dim=hidden_dim,
            n_heads=hidden_dim // 64,
        )
        if decoder_arch == DECODER_ARCH_LEGACY_CONCAT:
            self.visual_pool = MAPBlock(
                n_latents=1,
                vis_dim=visual_dim,
                embed_dim=hidden_dim,
                n_heads=hidden_dim // 64,
            )
        elif decoder_arch == DECODER_ARCH_TYPED_DUAL_POOL_GATED:
            self.current_visual_type = nn.Parameter(torch.zeros(1, 1, visual_dim))
            self.future_visual_type = nn.Parameter(torch.zeros(1, 1, visual_dim))
            nn.init.normal_(self.current_visual_type, std=0.02)
            nn.init.normal_(self.future_visual_type, std=0.02)
            self.current_visual_pool = MAPBlock(
                n_latents=1,
                vis_dim=visual_dim,
                embed_dim=hidden_dim,
                n_heads=hidden_dim // 64,
            )
            self.future_visual_pool = MAPBlock(
                n_latents=1,
                vis_dim=visual_dim,
                embed_dim=hidden_dim,
                n_heads=hidden_dim // 64,
            )
            self.future_proj = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.future_gate = nn.Sequential(
                nn.LayerNorm(hidden_dim * 2),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            nn.init.constant_(self.future_gate[-1].bias, future_gate_init_bias)
            self.fusion_norm = nn.LayerNorm(hidden_dim)
        else:
            raise ValueError(f"Unsupported action decoder architecture: {decoder_arch}")
        self.proprio_proj = nn.Sequential(
            nn.Linear(proprio_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.proj = nn.Sequential(nn.Linear(hidden_dim * 2, window_size * action_dim))

    def forward(self, latent_action_tokens, visual_embed, proprio, future_visual_embed=None, return_info: bool = False):
        decoder_info = {}
        if self.decoder_arch == DECODER_ARCH_LEGACY_CONCAT:
            if future_visual_embed is not None:
                visual_embed = torch.cat(
                    [visual_embed, future_visual_embed.to(device=visual_embed.device, dtype=visual_embed.dtype)],
                    dim=1,
                )
            visual_embed = self.visual_pool(visual_embed)
        else:
            visual_embed = visual_embed + self.current_visual_type.to(
                device=visual_embed.device,
                dtype=visual_embed.dtype,
            )
            visual_embed = self.current_visual_pool(visual_embed)

            if future_visual_embed is not None:
                future_visual_embed = future_visual_embed + self.future_visual_type.to(
                    device=future_visual_embed.device,
                    dtype=future_visual_embed.dtype,
                )
                future_visual_embed = self.future_visual_pool(future_visual_embed)
                future_update = self.future_proj(future_visual_embed)
                future_gate = torch.sigmoid(
                    self.future_gate(torch.cat([visual_embed, future_visual_embed], dim=-1))
                )
                decoder_info["future_gate"] = future_gate
                visual_embed = self.fusion_norm(visual_embed + future_gate * future_update)

        latent_action_tokens = latent_action_tokens[:, -4:]
        proprio = self.proprio_proj(proprio)
        action_token = self.latent_action_pool(latent_action_tokens, init_embed=visual_embed)
        action = self.proj(torch.cat([action_token, proprio], dim=-1))
        if return_info:
            return action, decoder_info
        return action


def infer_gripper_indices(action_dim: int, gripper_indices: Optional[str] = None) -> list[int]:
    if gripper_indices:
        parsed = [int(index.strip()) for index in gripper_indices.split(",") if index.strip()]
        if not parsed:
            raise ValueError("`gripper_indices` was provided but no indices were parsed.")
        for index in parsed:
            if index < -action_dim or index >= action_dim:
                raise ValueError(f"Gripper index {index} is out of range for action_dim={action_dim}.")
        return [index % action_dim for index in parsed]

    arm_dim = (action_dim - 2) // 2
    return [arm_dim, arm_dim + 1 + arm_dim]


class WrappedModel(nn.Module):
    def __init__(
        self,
        vla,
        window_size: int,
        action_dim: int,
        proprio_dim: int,
        freeze_vla: bool,
        use_future_prompt: bool,
        gripper_loss_weight: float = 1.0,
        gripper_bce_loss: bool = False,
        gripper_bce_threshold: float = 0.5,
        gripper_indices: Optional[list[int]] = None,
        future_prompt_num_tokens: Optional[int] = None,
        future_dino_dim: int = 768,
        future_gate_loss_coef: float = 0.02,
        future_gate_min: float = 0.2,
        future_gate_max: float = 0.9,
        future_gate_tau: float = 0.25,
        future_gate_init_bias: float = -1.0,
        num_cameras: int = 1,
        multi_image: bool = True,
    ):
        super().__init__()
        self.vla = vla
        self.window_size = window_size
        self.action_dim = action_dim
        self.use_future_prompt = use_future_prompt
        self.num_cameras = int(num_cameras) if multi_image else 1
        self.multi_image = bool(multi_image and self.num_cameras > 1)
        self.gripper_loss_weight = float(gripper_loss_weight)
        self.gripper_bce_loss = bool(gripper_bce_loss)
        self.gripper_bce_threshold = float(gripper_bce_threshold)
        self.gripper_indices = sorted(set(gripper_indices or []))
        self.decoder_arch = (
            DECODER_ARCH_TYPED_DUAL_POOL_GATED
            if self.use_future_prompt
            else DECODER_ARCH_LEGACY_CONCAT
        )
        self.future_gate_loss_coef = future_gate_loss_coef
        self.future_gate_min = future_gate_min
        self.future_gate_max = future_gate_max
        self.future_gate_tau = future_gate_tau
        self.future_prompt_num_tokens = (
            future_prompt_num_tokens
            if future_prompt_num_tokens is not None
            else self.vla.vision_backbone.featurizer.patch_embed.num_patches
        )
        hidden_dim = self.vla.config.text_config.hidden_size
        if self.multi_image:
            self.camera_embedding = nn.Parameter(torch.zeros(1, self.num_cameras, 1, hidden_dim))
            nn.init.normal_(self.camera_embedding, std=0.02)
        else:
            self.camera_embedding = None
        self.action_decoder = ActionDecoder(
            window_size,
            action_dim,
            proprio_dim,
            visual_dim=hidden_dim,
            decoder_arch=self.decoder_arch,
            future_gate_init_bias=future_gate_init_bias,
        )
        if self.use_future_prompt:
            self.future_prompt_projector = nn.Sequential(
                nn.LayerNorm(future_dino_dim),
                nn.Linear(future_dino_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.future_prompt_norm = nn.LayerNorm(hidden_dim)
        if freeze_vla:
            self.vla.requires_grad_(False)

    def _base_vla(self):
        return self.vla.get_base_model() if hasattr(self.vla, "get_base_model") else self.vla

    def visual_prompt_token_count(self):
        return self._base_vla().vision_backbone.featurizer.patch_embed.num_patches * self.num_cameras

    def encode_visual_embeddings(self, pixel_values: torch.Tensor) -> torch.Tensor:
        base_vla = self._base_vla()
        if pixel_values.dim() == 4:
            patch_features = base_vla.vision_backbone(pixel_values)
            return base_vla.projector(patch_features)
        if pixel_values.dim() != 5:
            raise ValueError(f"Expected pixel_values with 4 or 5 dims, got shape {tuple(pixel_values.shape)}.")

        bsz, num_cameras, channels, height, width = pixel_values.shape
        if num_cameras != self.num_cameras:
            raise ValueError(f"Expected {self.num_cameras} camera views, got {num_cameras}.")
        flat_pixels = pixel_values.reshape(bsz * num_cameras, channels, height, width)
        patch_features = base_vla.vision_backbone(flat_pixels)
        projected = base_vla.projector(patch_features)
        projected = projected.reshape(bsz, num_cameras, projected.shape[1], projected.shape[2])
        if self.camera_embedding is not None:
            projected = projected + self.camera_embedding.to(device=projected.device, dtype=projected.dtype)
        return projected.reshape(bsz, num_cameras * projected.shape[2], projected.shape[3])

    def vla_forward_with_visual_embeddings(self, batch, projected_patch_embeddings: torch.Tensor):
        base_vla = self._base_vla()
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        labels = batch["labels"]
        input_embeddings = base_vla.get_input_embeddings()(input_ids)
        visual_attention_mask = torch.full(
            (projected_patch_embeddings.shape[0], projected_patch_embeddings.shape[1]),
            fill_value=True,
            dtype=attention_mask.dtype,
            device=attention_mask.device,
        )
        visual_labels = torch.full(
            (projected_patch_embeddings.shape[0], projected_patch_embeddings.shape[1]),
            fill_value=-100,
            dtype=labels.dtype,
            device=labels.device,
        )
        multimodal_embeddings = torch.cat(
            [input_embeddings[:, :1], projected_patch_embeddings, input_embeddings[:, 1:]], dim=1
        )
        multimodal_attention_mask = torch.cat(
            [attention_mask[:, :1], visual_attention_mask, attention_mask[:, 1:]], dim=1
        )
        multimodal_labels = torch.cat([labels[:, :1], visual_labels, labels[:, 1:]], dim=1)
        return base_vla.language_model(
            input_ids=None,
            attention_mask=multimodal_attention_mask,
            position_ids=None,
            past_key_values=None,
            inputs_embeds=multimodal_embeddings,
            labels=multimodal_labels,
            use_cache=False,
            output_attentions=False,
            output_hidden_states=True,
            return_dict=True,
        )

    def forward(self, batch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            future_projected_patch_embeddings = self.build_future_prompt_embeddings(batch)
            projected_patch_embeddings = self.encode_visual_embeddings(batch["pixel_values"])
            vla_output = self.vla_forward_with_visual_embeddings(batch, projected_patch_embeddings)
        loss, loss_one_step, action_info = self.action_decoder_forward(
            batch,
            vla_output,
            future_projected_patch_embeddings,
        )
        return vla_output, loss, loss_one_step, action_info

    def build_future_prompt_embeddings(self, batch):
        if not self.use_future_prompt or "future_dino_patches" not in batch:
            return None

        future_dino_patches = batch["future_dino_patches"].to(
            device=next(self.future_prompt_projector.parameters()).device,
            dtype=next(self.future_prompt_projector.parameters()).dtype,
        )
        bsz, num_patches, channels = future_dino_patches.shape
        target_num_tokens = self.future_prompt_num_tokens
        if num_patches != target_num_tokens:
            side = int(math.sqrt(num_patches))
            target_side = int(math.sqrt(target_num_tokens))
            if side * side != num_patches or target_side * target_side != target_num_tokens:
                raise ValueError(
                    "`future_dino_patches` and `future_prompt_num_tokens` must be square token grids "
                    "when their token counts differ."
                )
            future_dino_patches = future_dino_patches.transpose(1, 2).reshape(bsz, channels, side, side)
            future_dino_patches = F.adaptive_avg_pool2d(future_dino_patches, (target_side, target_side))
            future_dino_patches = future_dino_patches.flatten(2).transpose(1, 2)

        future_prompt_embeddings = self.future_prompt_projector(future_dino_patches)
        return self.future_prompt_norm(future_prompt_embeddings)

    def pool_dino_patches(self, dino_patches):
        target_num_tokens = self.future_prompt_num_tokens
        if target_num_tokens is None or dino_patches.shape[1] == target_num_tokens:
            return dino_patches

        bsz, num_patches, channels = dino_patches.shape
        side = int(math.sqrt(num_patches))
        target_side = int(math.sqrt(target_num_tokens))
        if side * side != num_patches or target_side * target_side != target_num_tokens:
            raise ValueError(
                "`future_dino_patches` and `future_prompt_num_tokens` must be square token grids "
                "when their token counts differ."
            )
        dino_patches = dino_patches.transpose(1, 2).reshape(bsz, channels, side, side)
        dino_patches = F.adaptive_avg_pool2d(dino_patches, (target_side, target_side))
        return dino_patches.flatten(2).transpose(1, 2)

    def build_future_gate_targets(self, batch):
        if (
            not self.use_future_prompt
            or "future_dino_patches" not in batch
            or "future_dino_targets" not in batch
            or self.future_gate_loss_coef <= 0
        ):
            return None

        future_dino_patches = batch["future_dino_patches"].to(
            device=next(self.future_prompt_projector.parameters()).device,
            dtype=torch.float32,
        )
        future_dino_targets = batch["future_dino_targets"].to(
            device=future_dino_patches.device,
            dtype=torch.float32,
        )
        future_dino_patches = self.pool_dino_patches(future_dino_patches)
        future_dino_targets = self.pool_dino_patches(future_dino_targets)
        future_error = F.mse_loss(future_dino_patches, future_dino_targets, reduction="none").mean(dim=(1, 2))
        quality = torch.exp(-future_error / max(self.future_gate_tau, 1e-6)).clamp(0.0, 1.0)
        gate_target = self.future_gate_min + (self.future_gate_max - self.future_gate_min) * quality
        return {
            "gate_target": gate_target.detach(),
            "future_error": future_error.detach(),
            "future_quality": quality.detach(),
        }

    def action_decoder_forward(self, batch, vla_output, future_projected_patch_embeddings=None):
        visual_prompt_token_count = self.visual_prompt_token_count()
        final_hidden = vla_output.hidden_states[-1]
        visual_embed = final_hidden[:, 1:1 + visual_prompt_token_count].to(torch.float)
        future_visual_embed = None
        if future_projected_patch_embeddings is not None:
            future_visual_embed = future_projected_patch_embeddings.to(
                device=visual_embed.device,
                dtype=visual_embed.dtype,
            )
        text_hidden = torch.cat(
            [final_hidden[:, :1], final_hidden[:, 1 + visual_prompt_token_count:]],
            dim=1,
        )
        action_gt = batch["labels"].to(text_hidden.device)
        mask = action_gt > 32000

        latent_action_tokens = []
        for idx, per_sample_latent_tokens in enumerate(text_hidden):
            latent_action_tokens.append(per_sample_latent_tokens[mask[idx], :])
        latent_action_tokens = torch.stack(latent_action_tokens).to(torch.float)

        pred_action, decoder_info = self.action_decoder(
            latent_action_tokens,
            visual_embed,
            batch["proprio"].to(latent_action_tokens.device),
            future_visual_embed=future_visual_embed,
            return_info=True,
        )
        pred_action = pred_action.reshape(-1, self.window_size, self.action_dim)

        target_actions = batch["actions"].to(pred_action.device, dtype=pred_action.dtype)
        action_info = {}
        if self.gripper_bce_loss and self.gripper_indices:
            if "raw_actions" not in batch:
                raise KeyError("`raw_actions` is required when `gripper_bce_loss=True`.")

            gripper_idx = torch.tensor(self.gripper_indices, device=pred_action.device, dtype=torch.long)
            arm_mask = torch.ones(self.action_dim, device=pred_action.device, dtype=torch.bool)
            arm_mask[gripper_idx] = False

            arm_loss_per_dim = F.l1_loss(pred_action[..., arm_mask], target_actions[..., arm_mask], reduction="none")
            arm_loss = arm_loss_per_dim.mean()

            raw_actions = batch["raw_actions"].to(pred_action.device, dtype=pred_action.dtype)
            gripper_logits = pred_action[..., gripper_idx]
            gripper_targets = (raw_actions[..., gripper_idx] < self.gripper_bce_threshold).to(pred_action.dtype)
            gripper_loss_per_dim = F.binary_cross_entropy_with_logits(
                gripper_logits,
                gripper_targets,
                reduction="none",
            )
            gripper_loss = gripper_loss_per_dim.mean()

            loss = arm_loss + self.gripper_loss_weight * gripper_loss
            loss_one_step = arm_loss_per_dim[:, 0].mean() + self.gripper_loss_weight * gripper_loss_per_dim[:, 0].mean()
            action_info.update(
                {
                    "arm_action_loss": arm_loss.detach(),
                    "gripper_loss": gripper_loss.detach(),
                    "gripper_accuracy": (
                        (torch.sigmoid(gripper_logits) >= 0.5) == gripper_targets.bool()
                    ).float().mean().detach(),
                }
            )
        else:
            loss = F.l1_loss(pred_action, target_actions, reduction="none")
            if self.gripper_indices and self.gripper_loss_weight != 1.0:
                weights = torch.ones(self.action_dim, device=loss.device, dtype=loss.dtype)
                weights[self.gripper_indices] = self.gripper_loss_weight
                loss = loss * weights.view(1, 1, -1)
            loss_one_step = loss[:, 0].mean()
            loss = loss.mean()

            if len(self.gripper_indices) == 2:
                left_gripper_idx, right_gripper_idx = self.gripper_indices
                action_info.update(
                    {
                        "left_arm_l1": F.l1_loss(
                            pred_action[..., :left_gripper_idx],
                            target_actions[..., :left_gripper_idx],
                        ).detach(),
                        "right_arm_l1": F.l1_loss(
                            pred_action[..., left_gripper_idx + 1 : right_gripper_idx],
                            target_actions[..., left_gripper_idx + 1 : right_gripper_idx],
                        ).detach(),
                        "gripper_l1": F.l1_loss(
                            pred_action[..., self.gripper_indices],
                            target_actions[..., self.gripper_indices],
                        ).detach(),
                    }
                )

        action_info["action_loss"] = loss.detach()
        gate_targets = self.build_future_gate_targets(batch)
        future_gate = decoder_info.get("future_gate")
        if gate_targets is not None and future_gate is not None:
            gate_target = gate_targets["gate_target"].to(future_gate.device, dtype=future_gate.dtype)
            gate_loss = F.mse_loss(future_gate, gate_target[:, None].expand_as(future_gate))
            loss = loss + self.future_gate_loss_coef * gate_loss
            action_info.update(
                {
                    "future_gate_loss": gate_loss.detach(),
                    "future_gate_mean": future_gate.detach().mean(),
                    "future_gate_target_mean": gate_target.detach().mean(),
                    "future_error_mean": gate_targets["future_error"].mean(),
                    "future_quality_mean": gate_targets["future_quality"].mean(),
                }
            )

        return loss, loss_one_step, action_info


def _build_lam(cfg, device):
    patch_torch_hub_for_dinov2()
    lam = ControllableDINOLatentActionModel(
        in_dim=3,
        model_dim=cfg.lam_model_dim,
        latent_dim=cfg.lam_latent_dim,
        num_latents=cfg.codebook_size,
        patch_size=cfg.lam_patch_size,
        enc_blocks=cfg.lam_enc_blocks,
        dec_blocks=cfg.lam_dec_blocks,
        num_heads=cfg.lam_num_heads,
        dropout=0.0,
    )
    ckpt = torch.load(cfg.lam_path, map_location="cpu")["state_dict"]
    ckpt = {key.replace("lam.", ""): value for key, value in ckpt.items()}
    lam.load_state_dict(ckpt, strict=True)
    return lam.to(device).eval()


def patch_torch_hub_for_dinov2() -> None:
    if getattr(torch.hub.load, "_univla_dinov2_patched", False):
        return

    original_load = torch.hub.load

    def load_with_dinov2_cache(repo_or_dir, model, *args, **kwargs):
        if repo_or_dir == "facebookresearch/dinov2":
            local_repo = os.environ.get("DINOV2_REPO_DIR")
            if local_repo:
                repo_or_dir = str(Path(local_repo).expanduser().resolve())
                kwargs["source"] = "local"
            else:
                repo_or_dir = os.environ.get("DINOV2_TORCH_HUB_REPO", "facebookresearch/dinov2:main")
                kwargs.setdefault("trust_repo", True)
                kwargs.setdefault("skip_validation", True)
        return original_load(repo_or_dir, model, *args, **kwargs)

    load_with_dinov2_cache._univla_dinov2_patched = True
    torch.hub.load = load_with_dinov2_cache


def distributed_barrier(device: Optional[int] = None) -> None:
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return
    if torch.distributed.get_backend() == "nccl" and device is not None:
        torch.distributed.barrier(device_ids=[int(device)])
    else:
        torch.distributed.barrier()


def load_lam(cfg, device, distributed_state: Optional[PartialState] = None):
    if distributed_state is not None and distributed_state.num_processes > 1:
        if distributed_state.is_main_process:
            lam = _build_lam(cfg, device)
            distributed_barrier(device)
            return lam
        distributed_barrier(device)
    return _build_lam(cfg, device)


def normalize_lam_indices(indices: torch.Tensor) -> torch.Tensor:
    if indices.dim() == 1:
        return indices.unsqueeze(0)
    if indices.dim() == 3 and indices.shape[1] == 1:
        return indices.squeeze(1)
    return indices


def build_vla_inputs(batch, processor, lam, use_future_prompt: bool = False):
    device = batch["pixel_values"].device
    lam_model = lam.module if hasattr(lam, "module") else lam
    with torch.no_grad():
        video = torch.stack([batch["initial_pixel_values"], batch["target_pixel_values"]], dim=1).to(device)
        lam_outputs = lam_model.vq_encode(video)
        latent_action_idx_batch = normalize_lam_indices(lam_outputs["indices"].squeeze())
        if use_future_prompt:
            future_dino_patches = lam_model.decode_future_patches_from_current(
                batch["initial_pixel_values"].to(device),
                latent_action_idx_batch,
            )
            batch["future_dino_patches"] = future_dino_patches.squeeze(1).float()
            batch["future_dino_targets"] = lam_outputs["patches"][:, -1].float()

        latent_action_idx_history = None
        if len(batch["initial_pixel_values_hist"]) > 0:
            hist_video = torch.stack(
                [batch["initial_pixel_values_hist"], batch["target_pixel_values_hist"]],
                dim=1,
            ).to(device)
            latent_action_idx_history = normalize_lam_indices(lam_model.vq_encode(hist_video)["indices"].squeeze())

    input_ids_list, labels_list = [], []
    hist_idx = 0
    for idx, latent_action_idx in enumerate(latent_action_idx_batch):
        current_action_vocab = [f"<ACT_{token.item()}>" for token in latent_action_idx]
        action_tokens = "".join(current_action_vocab)
        input_prompt = f"What action should the robot take to {batch['instructions'][idx].lower()}?"

        if batch["with_hist"][idx] and latent_action_idx_history is not None:
            hist_vocab = [f"<ACT_{token.item()}>" for token in latent_action_idx_history[hist_idx]]
            input_prompt += " History action " + "".join(hist_vocab)
            hist_idx += 1

        prompt_builder = PurePromptBuilder("openvla")
        prompt_builder.add_turn("human", input_prompt)
        prompt_builder.add_turn("gpt", action_tokens)
        input_ids = processor.tokenizer(prompt_builder.get_prompt(), add_special_tokens=True).input_ids
        labels = list(input_ids)
        input_ids, labels = torch.tensor(input_ids), torch.tensor(labels)
        labels[: -(len(current_action_vocab) + 1)] = -100
        input_ids_list.append(input_ids)
        labels_list.append(labels)

    input_ids = pad_sequence(input_ids_list, batch_first=True, padding_value=processor.tokenizer.pad_token_id)
    labels = pad_sequence(labels_list, batch_first=True, padding_value=-100)
    input_ids = input_ids[:, : processor.tokenizer.model_max_length].to(device)
    labels = labels[:, : processor.tokenizer.model_max_length].to(device)
    attention_mask = input_ids.ne(processor.tokenizer.pad_token_id)
    batch["input_ids"] = input_ids
    batch["attention_mask"] = attention_mask
    batch["labels"] = labels
    return batch


@dataclass
class FinetuneRobotWinConfig:
    vla_path: str = "openvla/openvla-7b"
    lam_path: str = "latent_action_model/logs/task_centric_lam_stage2/epoch=0-step=200000.ckpt"
    data_root_dir: Path = Path("data/robotwin/move_can_pot-demo_randomized")
    dataset_name: str = "robotwin"
    run_root_dir: Path = Path("runs/robotwin")
    adapter_tmp_dir: Path = Path("adapter-tmp/robotwin")
    resume_checkpoint_dir: Optional[Path] = None
    resume_step: int = 0

    camera_name: str = "cam_high"
    camera_names: str = "cam_high,cam_left_wrist,cam_right_wrist"
    lam_camera_name: Optional[str] = None
    multi_image: bool = True
    batch_size: int = 4
    max_steps: int = 10000
    save_steps: int = 2500
    learning_rate: float = 3.5e-4
    grad_accumulation_steps: int = 2
    window_size: int = 12
    action_dim: int = 14
    proprio_dim: int = 14
    gripper_loss_weight: float = 1.0
    # ACT and OpenVLA-OFT's ALOHA recipe regress the complete continuous dual-arm
    # action, including grippers, with L1.  Keep BCE as an explicit ablation and
    # for loading older checkpoints, but do not discard RoboTwin's continuous
    # gripper trajectory by default.
    gripper_bce_loss: bool = False
    gripper_bce_threshold: float = 0.5
    gripper_indices: Optional[str] = None
    freeze_vla: bool = False

    codebook_size: int = 16
    lam_model_dim: int = 768
    lam_latent_dim: int = 128
    lam_patch_size: int = 14
    lam_enc_blocks: int = 12
    lam_dec_blocks: int = 12
    lam_num_heads: int = 12

    use_lora: bool = True
    lora_rank: int = 32
    lora_dropout: float = 0.0
    use_quantization: bool = False
    save_latest_checkpoint_only: bool = True
    # Phi-WAM configuration: three current views plus a gated future feature from
    # the selected (normally head) LAM camera.
    use_future_prompt: bool = True
    future_prompt_num_tokens: Optional[int] = None
    future_gate_loss_coef: float = 0.02
    future_gate_min: float = 0.2
    future_gate_max: float = 0.9
    future_gate_tau: float = 0.25
    future_gate_init_bias: float = -1.0

    wandb_project: str = "finetune-robotwin"
    wandb_entity: str = "opendrivelab"
    wandb_mode: str = "offline"
    run_id_note: Optional[str] = None


@record
@draccus.wrap()
def finetune(cfg: FinetuneRobotWinConfig) -> None:
    assert torch.cuda.is_available(), "Fine-tuning assumes at least one GPU is available."
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    distributed_state = PartialState()
    torch.cuda.set_device(device_id := distributed_state.local_process_index)
    torch.cuda.empty_cache()
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(mixed_precision="bf16", kwargs_handlers=[ddp_kwargs])

    exp_id = (
        f"{Path(cfg.vla_path).name}+{cfg.dataset_name}"
        f"+b{cfg.batch_size * cfg.grad_accumulation_steps}"
        f"+lr-{cfg.learning_rate}+qpos{cfg.action_dim}+ws-{cfg.window_size}"
    )
    if cfg.use_lora:
        exp_id += f"+lora-r{cfg.lora_rank}+dropout-{cfg.lora_dropout}"
    if cfg.multi_image:
        exp_id += "+multi-image"
    if cfg.lam_camera_name:
        exp_id += f"+lamcam-{cfg.lam_camera_name}"
    if cfg.gripper_bce_loss:
        exp_id += f"+gripper-bce-t{cfg.gripper_bce_threshold}"
    if cfg.gripper_loss_weight != 1.0:
        exp_id += f"+gripper-w{cfg.gripper_loss_weight}"
    if cfg.use_future_prompt:
        exp_id += f"+{DECODER_ARCH_TYPED_DUAL_POOL_GATED}+fgate-{cfg.future_gate_loss_coef}"
    if cfg.run_id_note:
        exp_id += f"--{cfg.run_id_note}"
    run_dir = cfg.run_root_dir / exp_id
    adapter_dir = cfg.adapter_tmp_dir / exp_id
    if cfg.resume_checkpoint_dir is not None:
        resume_checkpoint_dir = Path(cfg.resume_checkpoint_dir)
        if cfg.resume_step <= 0:
            raise ValueError("resume_step must be positive when resume_checkpoint_dir is set.")
        if resume_checkpoint_dir.name != str(cfg.resume_step):
            raise ValueError(
                f"resume_checkpoint_dir must end in /{cfg.resume_step}, got {resume_checkpoint_dir}."
            )
        if not resume_checkpoint_dir.is_dir():
            raise FileNotFoundError(f"Resume checkpoint directory not found: {resume_checkpoint_dir}")
        run_dir = resume_checkpoint_dir.parent
        adapter_dir = cfg.adapter_tmp_dir / run_dir.name
    elif cfg.resume_step != 0:
        raise ValueError("resume_checkpoint_dir is required when resume_step is non-zero.")
    os.makedirs(run_dir, exist_ok=True)

    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)

    quantization_config = None
    if cfg.use_quantization:
        assert cfg.use_lora, "Quantized training only supports LoRA fine-tuning."
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
        )

    processor = AutoProcessor.from_pretrained(cfg.vla_path, trust_remote_code=True)
    vla = AutoModelForVision2Seq.from_pretrained(
        cfg.vla_path,
        torch_dtype=torch.bfloat16,
        quantization_config=quantization_config,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    if cfg.use_quantization:
        vla = prepare_model_for_kbit_training(vla)
    else:
        vla = vla.to(device_id)

    if cfg.use_lora:
        if cfg.resume_checkpoint_dir is not None:
            resume_adapter_dir = adapter_dir / str(cfg.resume_step)
            if not (resume_adapter_dir / "adapter_config.json").is_file():
                raise FileNotFoundError(f"Resume LoRA adapter not found: {resume_adapter_dir}")
            vla = PeftModel.from_pretrained(vla, resume_adapter_dir, is_trainable=True)
        else:
            lora_config = LoraConfig(
                r=cfg.lora_rank,
                lora_alpha=min(cfg.lora_rank, 16),
                lora_dropout=cfg.lora_dropout,
                target_modules="all-linear",
                init_lora_weights="gaussian",
            )
            vla = get_peft_model(vla, lora_config)
        if distributed_state.is_main_process:
            vla.print_trainable_parameters()

    lam = load_lam(cfg, device_id, distributed_state)
    dataset_paths = find_all_hdf5(cfg.data_root_dir)
    stats = get_norm_stats(dataset_paths)
    stats_dir = cfg.data_root_dir / "stats"
    os.makedirs(stats_dir, exist_ok=True)
    with open(stats_dir / "dataset_stats.pkl", "wb") as f:
        pickle.dump(stats, f)
    with open(run_dir / "dataset_stats.pkl", "wb") as f:
        pickle.dump(stats, f)

    camera_names = parse_camera_names(cfg.camera_names, fallback=cfg.camera_name)
    lam_camera_name = cfg.lam_camera_name or cfg.camera_name
    if lam_camera_name not in camera_names:
        raise ValueError(f"lam_camera_name `{lam_camera_name}` must be included in camera_names={camera_names}.")
    if distributed_state.is_main_process:
        print(f"Using RoboTwin cameras: {camera_names}")
        print(f"Using LAM camera: {lam_camera_name}")
    gripper_indices = infer_gripper_indices(cfg.action_dim, cfg.gripper_indices)
    if distributed_state.is_main_process:
        if cfg.gripper_bce_loss:
            print(
                "Using gripper BCE loss "
                f"weight={cfg.gripper_loss_weight}, threshold={cfg.gripper_bce_threshold}, "
                f"action dims={gripper_indices}"
            )
        else:
            print(f"Using gripper L1 loss weight {cfg.gripper_loss_weight} on action dims {gripper_indices}")

    wrapped_model = WrappedModel(
        vla=vla,
        window_size=cfg.window_size,
        action_dim=cfg.action_dim,
        proprio_dim=cfg.proprio_dim,
        freeze_vla=cfg.freeze_vla,
        use_future_prompt=cfg.use_future_prompt,
        gripper_loss_weight=cfg.gripper_loss_weight,
        gripper_bce_loss=cfg.gripper_bce_loss,
        gripper_bce_threshold=cfg.gripper_bce_threshold,
        gripper_indices=gripper_indices,
        future_prompt_num_tokens=cfg.future_prompt_num_tokens,
        future_gate_loss_coef=cfg.future_gate_loss_coef,
        future_gate_min=cfg.future_gate_min,
        future_gate_max=cfg.future_gate_max,
        future_gate_tau=cfg.future_gate_tau,
        future_gate_init_bias=cfg.future_gate_init_bias,
        num_cameras=len(camera_names),
        multi_image=cfg.multi_image,
    ).to(device_id)
    if cfg.resume_checkpoint_dir is not None:
        decoder_path = Path(cfg.resume_checkpoint_dir) / f"action_decoder-{cfg.resume_step}.pt"
        if not decoder_path.is_file():
            raise FileNotFoundError(f"Resume action decoder not found: {decoder_path}")
        decoder_checkpoint = torch.load(decoder_path, map_location="cpu")
        checkpoint_arch = decoder_checkpoint.get("decoder_arch")
        if checkpoint_arch is not None and checkpoint_arch != wrapped_model.decoder_arch:
            raise ValueError(
                f"Decoder architecture mismatch: checkpoint={checkpoint_arch}, current={wrapped_model.decoder_arch}."
            )
        wrapped_model.action_decoder.load_state_dict(decoder_checkpoint["action_decoder"], strict=True)
        if wrapped_model.camera_embedding is not None:
            wrapped_model.camera_embedding.data.copy_(decoder_checkpoint["camera_embedding"])
        if cfg.use_future_prompt:
            wrapped_model.future_prompt_projector.load_state_dict(
                decoder_checkpoint["future_prompt_projector"], strict=True
            )
            wrapped_model.future_prompt_norm.load_state_dict(
                decoder_checkpoint["future_prompt_norm"], strict=True
            )
        if distributed_state.is_main_process:
            print(
                f"Resumed model weights from step {cfg.resume_step}: "
                f"adapter={adapter_dir / str(cfg.resume_step)}, decoder={decoder_path}"
            )
    optimizer = AdamW([p for p in wrapped_model.parameters() if p.requires_grad], lr=cfg.learning_rate, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=int(cfg.max_steps * 0.8), gamma=0.1)
    if cfg.resume_step > 0:
        lr_scale = scheduler.gamma ** (cfg.resume_step // scheduler.step_size)
        for param_group in optimizer.param_groups:
            param_group["lr"] = cfg.learning_rate * lr_scale
        scheduler.last_epoch = cfg.resume_step
        scheduler._last_lr = [param_group["lr"] for param_group in optimizer.param_groups]

    dataset = RobotWinHDF5Dataset(
        dataset_paths,
        camera_names,
        stats,
        processor.image_processor.apply_transform,
        cfg.window_size,
        cfg.multi_image,
        lam_camera_name,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        pin_memory=False,
        num_workers=4,
        collate_fn=RobotWinCollator(processor.tokenizer.pad_token_id),
    )
    wrapped_model, lam, optimizer, scheduler, dataloader = accelerator.prepare(
        wrapped_model,
        lam,
        optimizer,
        scheduler,
        dataloader,
    )

    wandb_run = None
    if distributed_state.is_main_process and cfg.wandb_mode.lower() != "disabled":
        wandb_run = wandb.init(
            entity=cfg.wandb_entity,
            project=cfg.wandb_project,
            name=f"ft+{exp_id}",
            mode=cfg.wandb_mode,
        )

    recent_losses = deque(maxlen=cfg.grad_accumulation_steps)
    recent_action_accuracies = deque(maxlen=cfg.grad_accumulation_steps)
    current_step = cfg.resume_step
    micro_batch_count = 0
    wrapped_model.train()
    optimizer.zero_grad()
    with tqdm.tqdm(total=cfg.max_steps, initial=cfg.resume_step, leave=False) as progress:
        while current_step < cfg.max_steps:
            for batch_idx, batch in enumerate(dataloader):
                batch["initial_pixel_values"] = batch["initial_pixel_values"].to(device_id)
                batch["target_pixel_values"] = batch["target_pixel_values"].to(device_id)
                batch["pixel_values"] = batch["pixel_values"].to(device_id, dtype=torch.bfloat16)
                batch["actions"] = batch["actions"].to(device_id)
                batch["raw_actions"] = batch["raw_actions"].to(device_id)
                batch["proprio"] = batch["proprio"].to(device_id)
                if len(batch["initial_pixel_values_hist"]) > 0:
                    batch["initial_pixel_values_hist"] = batch["initial_pixel_values_hist"].to(device_id)
                    batch["target_pixel_values_hist"] = batch["target_pixel_values_hist"].to(device_id)

                batch = build_vla_inputs(batch, processor, lam, cfg.use_future_prompt)
                output, act_loss, loss_one_step, action_info = wrapped_model(batch)
                loss = act_loss if cfg.freeze_vla else act_loss + output.loss
                (loss / cfg.grad_accumulation_steps).backward()
                micro_batch_count += 1
                torch.nn.utils.clip_grad_norm_(wrapped_model.parameters(), max_norm=0.3)

                model_for_metrics = wrapped_model.module if hasattr(wrapped_model, "module") else wrapped_model
                visual_prompt_token_count = model_for_metrics.visual_prompt_token_count()
                action_logits = output.logits[:, visual_prompt_token_count:-1]
                action_preds = action_logits.argmax(dim=2)
                action_gt = batch["labels"][:, 1:].to(action_preds.device)
                mask = action_gt > 32000
                action_accuracy = ((action_preds == action_gt) & mask).sum().float() / mask.sum().clamp(min=1).float()
                recent_losses.append(loss.item())
                recent_action_accuracies.append(action_accuracy.item())

                if micro_batch_count % cfg.grad_accumulation_steps == 0:
                    optimizer.step()
                    optimizer.zero_grad()
                    scheduler.step()
                    current_step += 1
                    progress.update()
                    progress.set_description(
                        f"step {current_step} | action_loss {act_loss.item():.4f} | acc {action_accuracy.item():.4f}"
                    )

                    if distributed_state.is_main_process and wandb_run is not None:
                        log_payload = {
                            "train_loss": sum(recent_losses) / len(recent_losses),
                            "latent_action_accuracy": sum(recent_action_accuracies) / len(recent_action_accuracies),
                            "action_loss": action_info.get("action_loss", act_loss.detach()).item(),
                            "decoder_loss": act_loss.item(),
                            "action_loss_1step": loss_one_step.item(),
                            "lr": optimizer.state_dict()["param_groups"][0]["lr"],
                        }
                        for key in (
                            "arm_action_loss",
                            "gripper_loss",
                            "gripper_accuracy",
                            "left_arm_l1",
                            "right_arm_l1",
                            "gripper_l1",
                            "future_gate_loss",
                            "future_gate_mean",
                            "future_gate_target_mean",
                            "future_error_mean",
                            "future_quality_mean",
                        ):
                            if key in action_info:
                                log_payload[key] = action_info[key].item()
                        wandb.log(log_payload, step=current_step)

                    if current_step > 0 and current_step % cfg.save_steps == 0:
                        accelerator.wait_for_everyone()
                        if distributed_state.is_main_process:
                            save_checkpoint(cfg, current_step, wrapped_model, processor, run_dir, adapter_dir)
                        accelerator.wait_for_everyone()

                    if current_step >= cfg.max_steps:
                        break

    if distributed_state.is_main_process and wandb_run is not None:
        wandb.finish()


def save_checkpoint(cfg, step, wrapped_model, processor, run_dir, adapter_dir):
    model_to_save = wrapped_model.module if hasattr(wrapped_model, "module") else wrapped_model
    checkpoint_dir = run_dir / str(step)
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_camera_names = parse_camera_names(cfg.camera_names, fallback=cfg.camera_name)
    lam_camera_name = cfg.lam_camera_name or cfg.camera_name
    decoder_checkpoint = {
        "decoder_arch": model_to_save.decoder_arch,
        "action_decoder": model_to_save.action_decoder.state_dict(),
        "action_dim": cfg.action_dim,
        "proprio_dim": cfg.proprio_dim,
        "window_size": cfg.window_size,
        "use_future_prompt": cfg.use_future_prompt,
        "camera_names": checkpoint_camera_names,
        "lam_camera_name": lam_camera_name,
        "lam_camera_index": checkpoint_camera_names.index(lam_camera_name),
        "multi_image": cfg.multi_image,
        "num_cameras": model_to_save.num_cameras,
        "gripper_loss_weight": cfg.gripper_loss_weight,
        "gripper_bce_loss": cfg.gripper_bce_loss,
        "action_loss_type": "arm_l1_gripper_bce" if cfg.gripper_bce_loss else "l1",
        "gripper_bce_threshold": cfg.gripper_bce_threshold,
        "gripper_indices": infer_gripper_indices(cfg.action_dim, cfg.gripper_indices),
        "future_gate_loss_coef": cfg.future_gate_loss_coef,
        "future_gate_min": cfg.future_gate_min,
        "future_gate_max": cfg.future_gate_max,
        "future_gate_tau": cfg.future_gate_tau,
        "future_gate_init_bias": cfg.future_gate_init_bias,
    }
    if model_to_save.camera_embedding is not None:
        decoder_checkpoint["camera_embedding"] = model_to_save.camera_embedding.detach().cpu()
    if cfg.use_future_prompt:
        decoder_checkpoint.update(
            {
                "future_prompt_projector": model_to_save.future_prompt_projector.state_dict(),
                "future_prompt_norm": model_to_save.future_prompt_norm.state_dict(),
                "future_prompt_num_tokens": model_to_save.future_prompt_num_tokens,
            }
        )
    torch.save(decoder_checkpoint, checkpoint_dir / f"action_decoder-{step}.pt")

    if not cfg.freeze_vla:
        processor.save_pretrained(checkpoint_dir)
        save_dir = adapter_dir / str(step) if cfg.use_lora else checkpoint_dir
        model_to_save.vla.save_pretrained(save_dir)

        if cfg.use_lora:
            base_vla = AutoModelForVision2Seq.from_pretrained(
                cfg.vla_path,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                trust_remote_code=True,
            )
            merged_vla = PeftModel.from_pretrained(base_vla, save_dir).merge_and_unload()
            merged_vla.save_pretrained(checkpoint_dir)

    print(f"Saved RoboTwin checkpoint to {checkpoint_dir}")


if __name__ == "__main__":
    finetune()
