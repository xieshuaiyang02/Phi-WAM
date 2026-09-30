import json
import math
import os
import pickle
import random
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


def compose_camera_image(images: Sequence[np.ndarray]) -> Image.Image:
    pil_images = [Image.fromarray(image.astype(np.uint8)).convert("RGB") for image in images]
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
    ):
        self.dataset_paths = list(dataset_paths)
        self.camera_names = list(camera_names)
        self.norm_stats = norm_stats
        self.image_transform = image_transform
        self.window_size = window_size
        self.resize_img = torchvision.transforms.Resize((224, 224))
        self.image_transform_lam = torchvision.transforms.ToTensor()
        self.color_aug = torchvision.transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.05,
        )
        self.episodes = [self._load_episode(path) for path in self.dataset_paths]

    def _load_episode(self, dataset_path: str):
        print(f"Loading {dataset_path}")
        with h5py.File(dataset_path, "r") as root:
            qpos = root["/observations/qpos"][()].astype(np.float32)
            action = root["/action"][()].astype(np.float32)
            instruction = read_instruction(root, dataset_path)
            camera_images = {}
            for camera_name in self.camera_names:
                image_dataset = root[f"/observations/images/{camera_name}"]
                camera_images[camera_name] = np.stack(
                    [decode_image(image_dataset[idx]) for idx in range(image_dataset.shape[0])]
                )
        if len(action) < self.window_size + 1:
            raise ValueError(f"{dataset_path} is shorter than window_size+1={self.window_size + 1}.")
        return {"qpos": qpos, "action": action, "images": camera_images, "instruction": instruction}

    def __len__(self) -> int:
        return len(self.episodes)

    def __getitem__(self, episode_idx: int) -> dict[str, torch.Tensor | str]:
        episode = self.episodes[episode_idx]
        extra_frame_num = random.randint(0, 1)
        sample_window = self.window_size + extra_frame_num
        image_index = random.randint(0, len(episode["action"]) - sample_window)

        action_chunk = episode["action"][image_index : image_index + self.window_size].copy()
        qpos = episode["qpos"][image_index].copy()
        image_chunks = {
            camera_name: images[image_index : image_index + sample_window]
            for camera_name, images in episode["images"].items()
        }

        image_vla = compose_camera_image(
            [image_chunks[camera_name][extra_frame_num] for camera_name in self.camera_names]
        )
        image_vla = self.color_aug(image_vla)
        goal_image = compose_camera_image([image_chunks[camera_name][-1] for camera_name in self.camera_names])

        initial_pixel_values_hist, target_pixel_values_hist = None, None
        if extra_frame_num > 0:
            hist_frame_prev = compose_camera_image([image_chunks[camera_name][0] for camera_name in self.camera_names])
            hist_frame_goal = compose_camera_image(
                [image_chunks[camera_name][self.window_size] for camera_name in self.camera_names]
            )
            initial_pixel_values_hist = self.image_transform_lam(self.resize_img(hist_frame_prev))
            target_pixel_values_hist = self.image_transform_lam(self.resize_img(hist_frame_goal))

        action_tensor = torch.from_numpy(
            (action_chunk - self.norm_stats["action_mean"]) / self.norm_stats["action_std"]
        ).float()
        qpos_tensor = torch.from_numpy((qpos - self.norm_stats["qpos_mean"]) / self.norm_stats["qpos_std"]).float()

        return {
            "pixel_values": self.image_transform(image_vla),
            "initial_pixel_values": self.image_transform_lam(self.resize_img(image_vla)),
            "target_pixel_values": self.image_transform_lam(self.resize_img(goal_image)),
            "initial_pixel_values_hist": initial_pixel_values_hist,
            "target_pixel_values_hist": target_pixel_values_hist,
            "actions": action_tensor,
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
    def __init__(self, window_size: int, action_dim: int, proprio_dim: int, hidden_dim: int = 512):
        super().__init__()
        self.window_size = window_size
        self.action_dim = action_dim
        self.attn_pool = MAPBlock(n_latents=1, vis_dim=4096, embed_dim=hidden_dim, n_heads=hidden_dim // 64)
        self.visual_pool = MAPBlock(n_latents=1, vis_dim=4096, embed_dim=hidden_dim, n_heads=hidden_dim // 64)
        self.proprio_proj = nn.Sequential(
            nn.Linear(proprio_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.proj = nn.Sequential(nn.Linear(hidden_dim * 2, window_size * action_dim))

    def forward(self, latent_action_tokens, visual_embed, proprio):
        latent_action_tokens = latent_action_tokens[:, -4:]
        visual_embed = self.visual_pool(visual_embed)
        proprio = self.proprio_proj(proprio)
        action_token = self.attn_pool(latent_action_tokens, init_embed=visual_embed)
        return self.proj(torch.cat([action_token, proprio], dim=-1))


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
        gripper_indices: Optional[list[int]] = None,
        future_prompt_num_tokens: Optional[int] = None,
        future_dino_dim: int = 768,
    ):
        super().__init__()
        self.vla = vla
        self.window_size = window_size
        self.action_dim = action_dim
        self.use_future_prompt = use_future_prompt
        self.gripper_loss_weight = float(gripper_loss_weight)
        self.gripper_indices = sorted(set(gripper_indices or []))
        self.future_prompt_num_tokens = (
            future_prompt_num_tokens
            if future_prompt_num_tokens is not None
            else self.vla.vision_backbone.featurizer.patch_embed.num_patches
        )
        self.action_decoder = ActionDecoder(window_size, action_dim, proprio_dim)
        hidden_dim = self.vla.config.text_config.hidden_size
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

    def visual_prompt_token_count(self):
        return self.vla.vision_backbone.featurizer.patch_embed.num_patches

    def forward(self, batch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            future_projected_patch_embeddings = self.build_future_prompt_embeddings(batch)
            vla_output = self.vla(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                pixel_values=batch["pixel_values"],
                labels=batch["labels"],
                output_hidden_states=True,
            )
        loss, loss_one_step = self.action_decoder_forward(batch, vla_output, future_projected_patch_embeddings)
        return vla_output, loss, loss_one_step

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

    def action_decoder_forward(self, batch, vla_output, future_projected_patch_embeddings=None):
        visual_prompt_token_count = self.visual_prompt_token_count()
        visual_embed = vla_output.hidden_states[-1][:, :visual_prompt_token_count].to(torch.float)
        if future_projected_patch_embeddings is not None:
            future_visual_embed = future_projected_patch_embeddings.to(
                device=visual_embed.device,
                dtype=visual_embed.dtype,
            )
            visual_embed = torch.cat([visual_embed, future_visual_embed], dim=1)
        latent_tokens = vla_output.hidden_states[-1][:, visual_prompt_token_count:]
        action_gt = batch["labels"].to(latent_tokens.device)
        mask = action_gt > 32000

        latent_action_tokens = []
        for idx, per_sample_latent_tokens in enumerate(latent_tokens):
            latent_action_tokens.append(per_sample_latent_tokens[mask[idx], :])
        latent_action_tokens = torch.stack(latent_action_tokens).to(torch.float)

        pred_action = self.action_decoder(
            latent_action_tokens,
            visual_embed,
            batch["proprio"].to(latent_action_tokens.device),
        ).reshape(-1, self.window_size, self.action_dim)
        loss = F.l1_loss(pred_action, batch["actions"], reduction="none")
        if self.gripper_indices and self.gripper_loss_weight != 1.0:
            weights = torch.ones(self.action_dim, device=loss.device, dtype=loss.dtype)
            weights[self.gripper_indices] = self.gripper_loss_weight
            loss = loss * weights.view(1, 1, -1)
        return loss.mean(), loss[:, 0].mean()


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
            kwargs.setdefault("trust_repo", True)
            kwargs.setdefault("skip_validation", True)
        return original_load(repo_or_dir, model, *args, **kwargs)

    load_with_dinov2_cache._univla_dinov2_patched = True
    torch.hub.load = load_with_dinov2_cache


def load_lam(cfg, device, distributed_state: Optional[PartialState] = None):
    if distributed_state is None or distributed_state.num_processes == 1:
        return _build_lam(cfg, device)

    if distributed_state.is_main_process:
        lam = _build_lam(cfg, device)
        distributed_state.wait_for_everyone()
        return lam

    distributed_state.wait_for_everyone()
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
        latent_action_idx_batch = normalize_lam_indices(lam_model.vq_encode(video)["indices"].squeeze())
        if use_future_prompt:
            future_dino_patches = lam_model.decode_future_patches_from_current(
                batch["initial_pixel_values"].to(device),
                latent_action_idx_batch,
            )
            batch["future_dino_patches"] = future_dino_patches.squeeze(1).float()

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

    camera_name: str = "cam_high"
    camera_names: str = "cam_high,cam_left_wrist,cam_right_wrist"
    batch_size: int = 4
    max_steps: int = 10000
    save_steps: int = 2500
    learning_rate: float = 3.5e-4
    grad_accumulation_steps: int = 2
    window_size: int = 12
    action_dim: int = 14
    proprio_dim: int = 14
    gripper_loss_weight: float = 1.0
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
    use_future_prompt: bool = False
    future_prompt_num_tokens: Optional[int] = None

    wandb_project: str = "finetune-robotwin"
    wandb_entity: str = "opendrivelab"
    wandb_mode: str = "offline"
    run_id_note: Optional[str] = None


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
    if cfg.gripper_loss_weight != 1.0:
        exp_id += f"+gripper-w{cfg.gripper_loss_weight}"
    if cfg.run_id_note:
        exp_id += f"--{cfg.run_id_note}"
    run_dir = cfg.run_root_dir / exp_id
    adapter_dir = cfg.adapter_tmp_dir / exp_id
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
    if distributed_state.is_main_process:
        print(f"Using RoboTwin cameras: {camera_names}")
    gripper_indices = infer_gripper_indices(cfg.action_dim, cfg.gripper_indices)
    if distributed_state.is_main_process:
        print(f"Using gripper loss weight {cfg.gripper_loss_weight} on action dims {gripper_indices}")

    wrapped_model = WrappedModel(
        vla=vla,
        window_size=cfg.window_size,
        action_dim=cfg.action_dim,
        proprio_dim=cfg.proprio_dim,
        freeze_vla=cfg.freeze_vla,
        use_future_prompt=cfg.use_future_prompt,
        gripper_loss_weight=cfg.gripper_loss_weight,
        gripper_indices=gripper_indices,
        future_prompt_num_tokens=cfg.future_prompt_num_tokens,
    ).to(device_id)
    optimizer = AdamW([p for p in wrapped_model.parameters() if p.requires_grad], lr=cfg.learning_rate, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=int(cfg.max_steps * 0.8), gamma=0.1)

    dataset = RobotWinHDF5Dataset(
        dataset_paths,
        camera_names,
        stats,
        processor.image_processor.apply_transform,
        cfg.window_size,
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
    current_step = 0
    micro_batch_count = 0
    wrapped_model.train()
    optimizer.zero_grad()
    with tqdm.tqdm(total=cfg.max_steps, leave=False) as progress:
        while current_step < cfg.max_steps:
            for batch_idx, batch in enumerate(dataloader):
                batch["initial_pixel_values"] = batch["initial_pixel_values"].to(device_id)
                batch["target_pixel_values"] = batch["target_pixel_values"].to(device_id)
                batch["pixel_values"] = batch["pixel_values"].to(device_id, dtype=torch.bfloat16)
                batch["actions"] = batch["actions"].to(device_id)
                batch["proprio"] = batch["proprio"].to(device_id)
                if len(batch["initial_pixel_values_hist"]) > 0:
                    batch["initial_pixel_values_hist"] = batch["initial_pixel_values_hist"].to(device_id)
                    batch["target_pixel_values_hist"] = batch["target_pixel_values_hist"].to(device_id)

                batch = build_vla_inputs(batch, processor, lam, cfg.use_future_prompt)
                output, act_loss, loss_one_step = wrapped_model(batch)
                loss = act_loss if cfg.freeze_vla else act_loss + output.loss
                (loss / cfg.grad_accumulation_steps).backward()
                micro_batch_count += 1
                torch.nn.utils.clip_grad_norm_(wrapped_model.parameters(), max_norm=0.3)

                visual_prompt_token_count = wrapped_model.module.visual_prompt_token_count()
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
                        wandb.log(
                            {
                                "train_loss": sum(recent_losses) / len(recent_losses),
                                "latent_action_accuracy": sum(recent_action_accuracies) / len(recent_action_accuracies),
                                "action_loss": act_loss.item(),
                                "action_loss_1step": loss_one_step.item(),
                                "lr": optimizer.state_dict()["param_groups"][0]["lr"],
                            },
                            step=current_step,
                        )

                    if current_step > 0 and current_step % cfg.save_steps == 0:
                        save_checkpoint(cfg, current_step, wrapped_model, processor, run_dir, adapter_dir)

                    if current_step >= cfg.max_steps:
                        break

    if distributed_state.is_main_process and wandb_run is not None:
        wandb.finish()


def save_checkpoint(cfg, step, wrapped_model, processor, run_dir, adapter_dir):
    model_to_save = wrapped_model.module if hasattr(wrapped_model, "module") else wrapped_model
    checkpoint_dir = run_dir / str(step)
    os.makedirs(checkpoint_dir, exist_ok=True)
    decoder_checkpoint = {
        "action_decoder": model_to_save.action_decoder.state_dict(),
        "action_dim": cfg.action_dim,
        "proprio_dim": cfg.proprio_dim,
        "window_size": cfg.window_size,
        "use_future_prompt": cfg.use_future_prompt,
        "camera_names": parse_camera_names(cfg.camera_names, fallback=cfg.camera_name),
        "gripper_loss_weight": cfg.gripper_loss_weight,
        "gripper_indices": infer_gripper_indices(cfg.action_dim, cfg.gripper_indices),
    }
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
