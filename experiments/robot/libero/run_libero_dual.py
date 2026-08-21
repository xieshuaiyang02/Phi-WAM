
import os
import sys
import csv
import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
import draccus
import numpy as np
import tqdm

# robosuite checks this at import time. For one-process-per-GPU eval, default EGL
# rendering to the first GPU exposed to the process.
if "MUJOCO_EGL_DEVICE_ID" not in os.environ:
    visible_cuda_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    first_visible_cuda_device = visible_cuda_devices.split(",")[0].strip()
    if first_visible_cuda_device:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = first_visible_cuda_device

from libero.libero import benchmark

import wandb

# Make imports robust when this file is launched by absolute path from another cwd.
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from experiments.robot.libero.libero_utils import (
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
    get_libero_images,
    quat2axisangle,
    save_rollout_video,
)
from experiments.robot.openvla_utils import get_processor
from experiments.robot.robot_utils import (
    DATE_TIME,
    get_latent_action,
    get_image_resize_size,
    get_model,
    invert_gripper_action,
    normalize_gripper_action,
    set_seed_everywhere,
)
from latent_action_model.genie.modules.lam import ControllableDINOLatentActionModel



@dataclass
class GenerateConfig:
    # fmt: off

    #################################################################################################################
    # Model-specific parameters
    #################################################################################################################
    model_family: str = "openvla"                    # Model family
    pretrained_checkpoint: Union[str, Path] = "./vla-scripts/libero_log/finetune-libero"     # Pretrained checkpoint path
    load_in_8bit: bool = False                       # (For OpenVLA only) Load with 8-bit quantization
    load_in_4bit: bool = False                       # (For OpenVLA only) Load with 4-bit quantization
    
    action_decoder_path:str = "./vla-scripts/libero_log/finetune-libero/action_decoder.pt"
    use_future_prompt: bool = True
    auto_use_future_prompt_from_checkpoint: bool = True
    lam_path: str = "latent_action_model/logs/task_centric_lam_stage2/epoch=0-step=200000.ckpt"
    future_prompt_num_tokens: Optional[int] = None
    future_uncontrol_strategy: str = "zero"          # "zero" matches training: no task-irrelevant latent code
    center_crop: bool = True                         # Center crop? (if trained w/ random crop image aug)
    save_video: bool = False                         # Whether to save rollout videos
    live_image_path: str = "./rollouts/live_libero_eval_dual.jpg"  # Overwritten with the latest eval frame if non-empty
    live_image_interval: int = 1                     # Update live image every N policy steps
    live_future_image_path: str = "./rollouts/live_libero_future_dino_dual.jpg"  # Current frame + LAM future DINO PCA view

    #################################################################################################################
    # LIBERO environment-specific parameters
    #################################################################################################################
    task_suite_name: str = "libero_10"               # Task suite. Options: libero_spatial, libero_object, libero_goal, libero_10, libero_90
    benchmark_suite_name: Optional[str] = None       # Benchmark suite key; defaults to task_suite_name with aliases resolved
    unnorm_key: Optional[str] = None                 # Action un-normalization key; defaults to benchmark_suite_name
    num_steps_wait: int = 10                         # Number of steps to wait for objects to stabilize in sim
    num_trials_per_task: int = 50                    # Number of rollouts per task
    window_size: int = 12                             # Number of actions predicted by the decoder
    exec_horizon: int = 6                             # Number of predicted actions to execute before replanning
    no_op_action_retries: int = 2                    # Resample if decoded arm action is almost a no-op
    min_arm_action_norm: float = 1e-3                # Threshold for the first 6 action dims before env.step

    # LAM settings
    codebook_size: int = 16
    lam_model_dim: int = 768
    lam_latent_dim: int = 128
    lam_patch_size: int = 14
    lam_enc_blocks: int = 12
    lam_dec_blocks: int = 12
    lam_num_heads: int = 12

    #################################################################################################################
    # Utils
    #################################################################################################################
    run_id_note: Optional[str] = None                # Extra note to add in run ID for logging
    local_log_dir: str = "./experiments/eval_logs"   # Local directory for eval logs
    libero_plus_task_classification_path: Optional[str] = None
    libero_plus_filter_category: Optional[str] = None # Optional category filter: Camera/Robot/Language/Light/Background/Noise/Layout
    libero_plus_results_csv_path: Optional[str] = None
    use_wandb: bool = False                          # Whether to also log results in Weights & Biases
    wandb_project: str = "YOUR_WANDB_PROJECT"        # Name of W&B project to log to (use default!)
    wandb_entity: str = "YOUR_WANDB_ENTITY"          # Name of entity to log under
    eval_rank: int = int(os.environ.get("EVAL_RANK", "0"))          # Rank for task-parallel evaluation
    eval_world_size: int = int(os.environ.get("EVAL_WORLD_SIZE", "1"))  # Number of parallel eval workers

    seed: int = 7                                    # Random Seed (for reproducibility)


from prismatic.models.policy.transformer_utils import MAPBlock


def add_rank_suffix(path: Optional[str], rank: int, world_size: int) -> Optional[str]:
    if not path or world_size <= 1:
        return path
    path_obj = Path(path)
    return str(path_obj.with_name(f"{path_obj.stem}_rank{rank}{path_obj.suffix}"))


class MLPResNetBlock(nn.Module):
    """One MLP ResNet block with a residual connection."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.ffn = nn.Sequential(  # feedforward network, similar to the ones in Transformers
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.ReLU(),
        )

    def forward(self, x):
        # x: (batch_size, hidden_dim)
        # We follow the module ordering of "Pre-Layer Normalization" feedforward networks in Transformers as
        # described here: https://arxiv.org/pdf/2002.04745.pdf
        identity = x
        x = self.ffn(x)
        x = x + identity
        return x


DECODER_ARCH_LEGACY_CONCAT = "legacy_concat"
DECODER_ARCH_TYPED_DUAL_POOL_GATED = "typed_dual_pool_gated_v1"
DECODER_ARCH_TYPED_DUAL_POOL_NOGATE = "typed_dual_pool_nogate_v1"


class LegacyActionDecoderHead(torch.nn.Module):
    def __init__(self, window_size = 5):
        super().__init__()
        self.latent_action_pool = MAPBlock(n_latents = 1, vis_dim = 4096, embed_dim = 512, n_heads = 8)
        self.visual_pool = MAPBlock(n_latents = 1, vis_dim = 4096, embed_dim = 512, n_heads = 8)

        self.proj = nn.Sequential(
                                nn.Linear(512, 7 * window_size),
                                nn.Tanh(),
                    )

    def forward(self, latent_action_tokens, visual_embed):
        latent_action_tokens = latent_action_tokens[:, -4:]
        visual_embed = self.visual_pool(visual_embed)
        action = self.proj(self.latent_action_pool(latent_action_tokens, init_embed = visual_embed))
        
        return action


class TypedDualPoolActionDecoderHead(torch.nn.Module):
    def __init__(
        self,
        window_size=5,
        hidden_dim=512,
        visual_dim=4096,
        use_future_gate=True,
    ):
        super().__init__()
        self.use_future_gate = use_future_gate
        self.last_future_gate_stats = None
        self.current_visual_type = nn.Parameter(torch.zeros(1, 1, visual_dim))
        self.future_visual_type = nn.Parameter(torch.zeros(1, 1, visual_dim))
        nn.init.normal_(self.current_visual_type, std=0.02)
        nn.init.normal_(self.future_visual_type, std=0.02)

        self.latent_action_pool = MAPBlock(n_latents = 1, vis_dim = visual_dim, embed_dim = hidden_dim, n_heads = hidden_dim // 64)
        self.current_visual_pool = MAPBlock(n_latents = 1, vis_dim = visual_dim, embed_dim = hidden_dim, n_heads = hidden_dim // 64)
        self.future_visual_pool = MAPBlock(n_latents = 1, vis_dim = visual_dim, embed_dim = hidden_dim, n_heads = hidden_dim // 64)
        self.future_proj = nn.Sequential(
                                nn.LayerNorm(hidden_dim),
                                nn.Linear(hidden_dim, hidden_dim),
                                nn.GELU(),
                                nn.Linear(hidden_dim, hidden_dim),
                    )
        if self.use_future_gate:
            self.future_gate = nn.Sequential(
                                    nn.LayerNorm(hidden_dim * 2),
                                    nn.Linear(hidden_dim * 2, hidden_dim),
                                    nn.GELU(),
                                    nn.Linear(hidden_dim, hidden_dim),
                        )
        else:
            self.future_gate = None
        self.fusion_norm = nn.LayerNorm(hidden_dim)

        self.proj = nn.Sequential(
                                nn.Linear(hidden_dim, 7 * window_size),
                                nn.Tanh(),
                    )

    def forward(self, latent_action_tokens, current_visual_embed, future_visual_embed=None):
        self.last_future_gate_stats = None
        current_visual_embed = current_visual_embed + self.current_visual_type.to(
            device=current_visual_embed.device,
            dtype=current_visual_embed.dtype,
        )
        current_visual_embed = self.current_visual_pool(current_visual_embed)

        visual_embed = current_visual_embed
        if future_visual_embed is not None:
            future_visual_embed = future_visual_embed + self.future_visual_type.to(
                device=future_visual_embed.device,
                dtype=future_visual_embed.dtype,
            )
            future_visual_embed = self.future_visual_pool(future_visual_embed)
            future_update = self.future_proj(future_visual_embed)
            if self.use_future_gate:
                future_gate = torch.sigmoid(
                    self.future_gate(torch.cat([current_visual_embed, future_visual_embed], dim=-1))
                )
                future_gate_stats = future_gate.detach().float()
                future_update = future_gate * future_update
                current_norm = torch.linalg.vector_norm(current_visual_embed.detach().float())
                gated_future_norm = torch.linalg.vector_norm(future_update.detach().float())
                self.last_future_gate_stats = {
                    "mean": float(future_gate_stats.mean().cpu().item()),
                    "min": float(future_gate_stats.min().cpu().item()),
                    "max": float(future_gate_stats.max().cpu().item()),
                    "active_gt_0_5": float((future_gate_stats > 0.5).float().mean().cpu().item()),
                    "future_to_current_norm": float(
                        (gated_future_norm / current_norm.clamp_min(1e-8)).cpu().item()
                    ),
                }
            visual_embed = self.fusion_norm(current_visual_embed + future_update)

        latent_action_tokens = latent_action_tokens[:, -4:]
        action = self.proj(self.latent_action_pool(latent_action_tokens, init_embed = visual_embed))

        return action


class ActionDecoder(nn.Module):
    def __init__(self,window_size=5, decoder_arch=DECODER_ARCH_LEGACY_CONCAT, visual_dim=4096):
        super().__init__()
        self.decoder_arch = decoder_arch
        if decoder_arch in (
            DECODER_ARCH_TYPED_DUAL_POOL_GATED,
            DECODER_ARCH_TYPED_DUAL_POOL_NOGATE,
        ):
            self.net = TypedDualPoolActionDecoderHead(
                window_size=window_size,
                visual_dim=visual_dim,
                use_future_gate=decoder_arch == DECODER_ARCH_TYPED_DUAL_POOL_GATED,
            )
        elif decoder_arch == DECODER_ARCH_LEGACY_CONCAT:
            self.net = LegacyActionDecoderHead(window_size=window_size)
        else:
            raise ValueError(f"Unsupported action decoder architecture: {decoder_arch}")

        self.window_size = window_size
        self.temporal_size = window_size
        self.temporal_mask = torch.flip(torch.triu(torch.ones(self.temporal_size, self.temporal_size, dtype=torch.bool)), dims=[1]).numpy()
        
        self.action_buffer = np.zeros((self.temporal_mask.shape[0], self.temporal_mask.shape[0], 7))
        self.action_buffer_mask = np.zeros((self.temporal_mask.shape[0], self.temporal_mask.shape[0]), dtype=np.bool_)

        # Action chunking with temporal aggregation
        balancing_factor = 0.1
        self.temporal_weights = np.array([np.exp(-1 * balancing_factor * i) for i in range(self.temporal_size)])[:, None]


    def reset(self):
        self.action_buffer = np.zeros((self.temporal_mask.shape[0], self.temporal_mask.shape[0], 7))
        self.action_buffer_mask = np.zeros((self.temporal_mask.shape[0], self.temporal_mask.shape[0]), dtype=np.bool_)

    def snapshot(self):
        return self.action_buffer.copy(), self.action_buffer_mask.copy()

    def restore(self, snapshot):
        self.action_buffer, self.action_buffer_mask = snapshot[0].copy(), snapshot[1].copy()

    
    def forward(self, latent_actions, visual_embed, mask, action_low, action_high, exec_horizon=1, future_visual_embed=None):
        if exec_horizon < 1 or exec_horizon > self.window_size:
            raise ValueError(f"`exec_horizon` must be in [1, {self.window_size}], got {exec_horizon}.")

        # Forward action decoder
        if self.decoder_arch == DECODER_ARCH_LEGACY_CONCAT and future_visual_embed is not None:
            visual_embed = torch.cat(
                [visual_embed, future_visual_embed.to(device=visual_embed.device, dtype=visual_embed.dtype)],
                dim=1,
            )
            future_visual_embed = None
        if self.decoder_arch in (
            DECODER_ARCH_TYPED_DUAL_POOL_GATED,
            DECODER_ARCH_TYPED_DUAL_POOL_NOGATE,
        ):
            pred_action = self.net(
                latent_actions.to(torch.float),
                visual_embed.to(torch.float),
                None if future_visual_embed is None else future_visual_embed.to(torch.float),
            ).reshape(-1, self.window_size, 7)
        else:
            pred_action = self.net(
                latent_actions.to(torch.float),
                visual_embed.to(torch.float),
            ).reshape(-1, self.window_size, 7)
        pred_action = np.array(pred_action.tolist())

        if exec_horizon > 1:
            action_chunk = pred_action[0, :exec_horizon]
            return np.where(
                mask,
                0.5 * (action_chunk + 1) * (action_high - action_low) + action_low,
                action_chunk,
            )
        
        # Shift action buffer
        self.action_buffer[1:, :, :] = self.action_buffer[:-1, :, :]
        self.action_buffer_mask[1:, :] = self.action_buffer_mask[:-1, :]
        self.action_buffer[:, :-1, :] = self.action_buffer[:, 1:, :]
        self.action_buffer_mask[:, :-1] = self.action_buffer_mask[:, 1:]
        self.action_buffer_mask = self.action_buffer_mask * self.temporal_mask

        # Add to action buffer
        self.action_buffer[0] = pred_action  
        self.action_buffer_mask[0] = np.array([True] * self.temporal_mask.shape[0], dtype=np.bool_)

        # Ensemble temporally to predict actions
        action_prediction = np.sum(self.action_buffer[:, 0, :] * self.action_buffer_mask[:, 0:1] * self.temporal_weights, axis=0) / np.sum(self.action_buffer_mask[:, 0:1] * self.temporal_weights)
        
        action_prediction = np.where(
            mask,
            0.5 * (action_prediction + 1) * (action_high - action_low) + action_low,
            action_prediction,
        )

        return action_prediction


LIBERO_PLUS_CATEGORY_TO_LEADERBOARD = {
    "Camera Viewpoints": "Camera",
    "Robot Initial States": "Robot",
    "Language Instructions": "Language",
    "Light Conditions": "Light",
    "Background Textures": "Background",
    "Sensor Noise": "Noise",
    "Objects Layout": "Layout",
}

LIBERO_PLUS_LEADERBOARD_ORDER = (
    "Camera",
    "Robot",
    "Language",
    "Light",
    "Background",
    "Noise",
    "Layout",
)

LIBERO_TASK_SUITE_ALIASES = {
    "libero_plus_10": "libero_10",
}


def resolve_libero_task_suite_name(task_suite_name):
    return LIBERO_TASK_SUITE_ALIASES.get(task_suite_name, task_suite_name)


def _empty_success_stats():
    return {"successes": 0, "episodes": 0}


def _update_success_stats(stats, success):
    stats["episodes"] += 1
    stats["successes"] += int(bool(success))


def _success_rate_percent(stats):
    if stats["episodes"] == 0:
        return None
    return stats["successes"] / stats["episodes"] * 100.0


def _format_success_stats(stats):
    rate = _success_rate_percent(stats)
    if rate is None:
        return "N/A"
    return f"{rate:.1f}% ({stats['successes']}/{stats['episodes']})"


def resolve_libero_plus_classification_path(cfg):
    candidates = []
    if cfg.libero_plus_task_classification_path:
        candidates.append(cfg.libero_plus_task_classification_path)

    try:
        candidates.append(str(Path(benchmark.__file__).resolve().parent / "task_classification.json"))
    except (AttributeError, OSError):
        pass

    for candidate in candidates:
        if candidate and os.path.exists(candidate):
            return candidate
    return cfg.libero_plus_task_classification_path


def load_libero_plus_task_metadata(cfg, log_file):
    classification_path = resolve_libero_plus_classification_path(cfg)
    if not classification_path or not os.path.exists(classification_path):
        message = (
            "LIBERO-plus task classification file not found; "
            f"category leaderboard metrics will be skipped. Path: {classification_path}"
        )
        print(message)
        log_file.write(message + "\n")
        return {}, classification_path

    with open(classification_path, "r") as f:
        classification = json.load(f)

    classification_suite_name = resolve_libero_task_suite_name(cfg.task_suite_name)
    suite_entries = classification.get(classification_suite_name)
    if suite_entries is None:
        message = (
            f"Task suite `{classification_suite_name}` not found in LIBERO-plus classification file "
            f"{classification_path}; category leaderboard metrics will be skipped."
        )
        print(message)
        log_file.write(message + "\n")
        return {}, classification_path

    metadata_by_name = {entry["name"]: entry for entry in suite_entries}
    message = (
        f"Loaded LIBERO-plus task classification from {classification_path} "
        f"({len(metadata_by_name)} entries for {classification_suite_name})."
    )
    print(message)
    log_file.write(message + "\n")

    if cfg.num_trials_per_task != 1:
        message = (
            "Note: official LIBERO-plus leaderboard evaluation uses "
            "`num_trials_per_task=1`; current value is "
            f"{cfg.num_trials_per_task}."
        )
        print(message)
        log_file.write(message + "\n")

    return metadata_by_name, classification_path


def get_libero_plus_task_metadata(task, metadata_by_name):
    task_name = getattr(task, "name", "")
    metadata = metadata_by_name.get(task_name)
    if metadata is None:
        return {
            "id": "",
            "name": task_name,
            "category": "Unclassified",
            "difficulty_level": "",
        }
    return metadata


def get_libero_plus_leaderboard_label(category):
    return LIBERO_PLUS_CATEGORY_TO_LEADERBOARD.get(category, category)


def normalize_libero_plus_category_key(category):
    return "".join(ch.lower() for ch in str(category).strip() if ch.isalnum())


def get_libero_plus_category_filter_options(metadata_by_name):
    categories = set(LIBERO_PLUS_CATEGORY_TO_LEADERBOARD)
    categories.update(
        metadata.get("category", "")
        for metadata in metadata_by_name.values()
        if metadata.get("category", "")
    )

    options = {}
    for category in categories:
        options[normalize_libero_plus_category_key(category)] = category
        options[normalize_libero_plus_category_key(get_libero_plus_leaderboard_label(category))] = category
    return options


def filter_libero_plus_task_ids_by_category(
    task_suite,
    task_ids,
    metadata_by_name,
    filter_category,
):
    if not filter_category:
        return list(task_ids), None
    if not metadata_by_name:
        raise ValueError(
            "`--libero_plus_filter_category` requires a LIBERO-plus task classification file, "
            "but no classification metadata was loaded."
        )

    options = get_libero_plus_category_filter_options(metadata_by_name)
    filter_key = normalize_libero_plus_category_key(filter_category)
    if filter_key not in options:
        valid_labels = sorted(
            {
                get_libero_plus_leaderboard_label(category)
                for category in options.values()
            }
        )
        valid_categories = sorted(set(options.values()))
        raise ValueError(
            f"Unknown LIBERO-plus category filter `{filter_category}`. "
            f"Use one of the leaderboard labels {valid_labels} or full categories {valid_categories}."
        )

    target_category = options[filter_key]
    target_label = get_libero_plus_leaderboard_label(target_category)
    target_keys = {
        normalize_libero_plus_category_key(target_category),
        normalize_libero_plus_category_key(target_label),
    }
    filtered_task_ids = []
    for task_id in task_ids:
        task = task_suite.get_task(task_id)
        task_metadata = get_libero_plus_task_metadata(task, metadata_by_name)
        task_category = task_metadata["category"]
        task_label = get_libero_plus_leaderboard_label(task_category)
        task_keys = {
            normalize_libero_plus_category_key(task_category),
            normalize_libero_plus_category_key(task_label),
        }
        if target_keys & task_keys:
            filtered_task_ids.append(task_id)

    if len(filtered_task_ids) == 0:
        raise ValueError(
            f"LIBERO-plus category filter `{filter_category}` matched no tasks in this benchmark suite."
        )

    return filtered_task_ids, target_label


def write_libero_plus_leaderboard_summary(log_file, category_stats, difficulty_stats, total_successes, total_episodes):
    lines = ["\nLIBERO-plus leaderboard metrics:"]
    for label in LIBERO_PLUS_LEADERBOARD_ORDER:
        lines.append(f"{label}: {_format_success_stats(category_stats[label])}")

    total_rate = total_successes / total_episodes * 100.0 if total_episodes > 0 else 0.0
    lines.append(f"Total: {total_rate:.1f}% ({total_successes}/{total_episodes})")

    if difficulty_stats:
        lines.append("LIBERO-plus difficulty metrics:")
        for difficulty_level in sorted(difficulty_stats):
            lines.append(f"Difficulty {difficulty_level}: {_format_success_stats(difficulty_stats[difficulty_level])}")

    summary = "\n".join(lines)
    print(summary)
    log_file.write(summary + "\n")
    log_file.flush()


def load_lam(cfg, device):
    latent_action_model = ControllableDINOLatentActionModel(
        in_dim=3,
        model_dim=cfg.lam_model_dim,
        latent_dim=cfg.lam_latent_dim,
        num_latents=cfg.codebook_size,
        patch_size=cfg.lam_patch_size,
        enc_blocks=cfg.lam_enc_blocks,
        dec_blocks=cfg.lam_dec_blocks,
        num_heads=cfg.lam_num_heads,
        dropout=0.,
    )

    lam_ckpt = torch.load(cfg.lam_path, map_location="cpu")["state_dict"]
    new_ckpt = {}
    for key in lam_ckpt.keys():
        new_ckpt[key.replace("lam.", "")] = lam_ckpt[key]

    latent_action_model.load_state_dict(new_ckpt, strict=True)
    return latent_action_model.to(device).eval()


def _draw_status_badge(draw, x, y, text, fill):
    bbox = draw.textbbox((x, y), text)
    pad_x, pad_y = 6, 3
    box = (bbox[0] - pad_x, bbox[1] - pad_y, bbox[2] + pad_x, bbox[3] + pad_y)
    draw.rectangle(box, fill=fill)
    draw.text((x, y), text, fill=(255, 255, 255))


def get_future_gate_stats(action_decoder):
    decoder_head = getattr(action_decoder, "net", None)
    return getattr(decoder_head, "last_future_gate_stats", None)


def format_future_prompt_detail(action_decoder):
    arch_label = (
        "typed_gate"
        if action_decoder.decoder_arch == DECODER_ARCH_TYPED_DUAL_POOL_GATED
        else action_decoder.decoder_arch
    )
    gate_stats = get_future_gate_stats(action_decoder)
    if gate_stats is None:
        return f"{arch_label} gate=N/A"
    return (
        f"{arch_label} gate m={gate_stats['mean']:.2f} "
        f"M={gate_stats['max']:.2f} >.5={gate_stats['active_gt_0_5'] * 100:.0f}%"
        f" f/c={gate_stats['future_to_current_norm']:.2f}"
    )


def save_live_eval_image(
    img,
    live_image_path,
    task_id,
    num_tasks,
    episode_idx,
    num_trials,
    step,
    task_description,
    future_prompt_used=None,
    future_prompt_detail=None,
    camera_images=None,
):
    if not live_image_path:
        return

    live_image_dir = os.path.dirname(live_image_path)
    if live_image_dir:
        os.makedirs(live_image_dir, exist_ok=True)

    view_names = [
        name for name in ("primary", "wrist")
        if camera_images is not None and name in camera_images
    ]
    if len(view_names) >= 2:
        views = [Image.fromarray(camera_images[name]).convert("RGB") for name in view_names]
        target_size = views[0].size
        views = [view if view.size == target_size else view.resize(target_size) for view in views]
        frame = Image.new("RGB", (target_size[0] * len(views), target_size[1]))
        for view_index, view in enumerate(views):
            frame.paste(view, (view_index * target_size[0], 0))
    else:
        frame = Image.fromarray(img).convert("RGB")
    draw = ImageDraw.Draw(frame)
    label = (
        f"task {task_id + 1}/{num_tasks} | episode {episode_idx + 1}/{num_trials} | "
        f"step {step} | {task_description[:70]}"
    )
    draw.rectangle((0, 0, frame.width, 24), fill=(0, 0, 0))
    draw.text((6, 5), label, fill=(255, 255, 255))
    if len(view_names) >= 2:
        view_width = frame.width // len(view_names)
        display_names = {"primary": "third-person / primary", "wrist": "wrist"}
        for view_index, view_name in enumerate(view_names):
            x = view_index * view_width
            draw.rectangle((x, 24, x + view_width, 46), fill=(0, 0, 0))
            draw.text((x + 6, 28), display_names.get(view_name, view_name), fill=(255, 255, 255))
            if view_index > 0:
                draw.line((x, 0, x, frame.height), fill=(255, 255, 255), width=2)
    if future_prompt_used is not None:
        status = "FUTURE USED" if future_prompt_used else "FUTURE OFF"
        if future_prompt_detail:
            status = f"{status} | {future_prompt_detail}"
        fill = (20, 125, 55) if future_prompt_used else (145, 35, 35)
        _draw_status_badge(draw, 8, max(30, frame.height - 22), status, fill)

    suffix = Path(live_image_path).suffix.lower()
    image_format = "JPEG" if suffix in {".jpg", ".jpeg"} else "PNG"
    tmp_path = f"{live_image_path}.tmp"
    frame.save(tmp_path, format=image_format)
    os.replace(tmp_path, live_image_path)


def dino_patches_to_pca_image(future_dino_patches, output_size):
    patches = future_dino_patches.detach().float().cpu()
    if patches.dim() == 3:
        patches = patches[0]
    elif patches.dim() == 4:
        patches = patches[0, 0]
    if patches.dim() != 2:
        raise ValueError("Expected future DINO patches with shape (N, C), (B, N, C), or (B, T, N, C).")

    num_patches = patches.shape[0]
    side = int(np.sqrt(num_patches))
    if side * side != num_patches:
        raise ValueError("Future DINO patch count must be a square grid for visualization.")

    features = patches.numpy()
    features = features - features.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(features, full_matrices=False)
    pca = features @ vh[: min(3, vh.shape[0])].T
    if pca.shape[1] < 3:
        pca = np.pad(pca, ((0, 0), (0, 3 - pca.shape[1])))

    channels = []
    for channel_idx in range(3):
        channel = pca[:, channel_idx]
        lo, hi = np.percentile(channel, [1, 99])
        if hi - lo < 1e-6:
            channel = np.zeros_like(channel)
        else:
            channel = np.clip((channel - lo) / (hi - lo), 0, 1)
        channels.append(channel)

    rgb = np.stack(channels, axis=-1).reshape(side, side, 3)
    rgb = (rgb * 255).astype(np.uint8)
    return Image.fromarray(rgb).resize(output_size, Image.Resampling.BICUBIC)


def dino_patch_delta_to_heatmap(future_dino_patches, baseline_dino_patches, output_size):
    patches = future_dino_patches.detach().float().cpu()
    baseline = baseline_dino_patches.detach().float().cpu()
    if patches.dim() == 3:
        patches = patches[0]
    elif patches.dim() == 4:
        patches = patches[0, 0]
    if baseline.dim() == 3:
        baseline = baseline[0]
    elif baseline.dim() == 4:
        baseline = baseline[0, 0]
    if patches.dim() != 2 or baseline.dim() != 2:
        raise ValueError("Expected DINO patches with shape (N, C), (B, N, C), or (B, T, N, C).")

    num_patches = patches.shape[0]
    side = int(np.sqrt(num_patches))
    if side * side != num_patches:
        raise ValueError("Future DINO patch count must be a square grid for visualization.")

    delta = torch.linalg.vector_norm(patches - baseline, dim=-1).numpy()
    lo, hi = np.percentile(delta, [1, 99])
    if hi - lo < 1e-6:
        heat = np.zeros_like(delta)
    else:
        heat = np.clip((delta - lo) / (hi - lo), 0, 1)

    # Lightweight magma-like map: dark purple -> orange -> white.
    stops = np.array(
        [
            [18, 8, 55],
            [92, 23, 107],
            [180, 54, 104],
            [245, 135, 48],
            [252, 253, 191],
        ],
        dtype=np.float32,
    ) / 255.0
    scaled = heat * (len(stops) - 1)
    lower = np.floor(scaled).astype(np.int32)
    upper = np.clip(lower + 1, 0, len(stops) - 1)
    alpha = (scaled - lower)[:, None]
    rgb = stops[lower] * (1 - alpha) + stops[upper] * alpha
    rgb = (rgb.reshape(side, side, 3) * 255).astype(np.uint8)
    return Image.fromarray(rgb).resize(output_size, Image.Resampling.BICUBIC)


def save_live_future_dino_image(
    img,
    future_dino_patches,
    baseline_dino_patches,
    latent_action_indices,
    live_future_image_path,
    task_id,
    num_tasks,
    episode_idx,
    num_trials,
    step,
    task_description,
    future_prompt_used=True,
    future_prompt_detail=None,
):
    if not live_future_image_path:
        return

    live_image_dir = os.path.dirname(live_future_image_path)
    if live_image_dir:
        os.makedirs(live_image_dir, exist_ok=True)

    current_frame = Image.fromarray(img)
    future_frame = dino_patches_to_pca_image(future_dino_patches, current_frame.size)
    delta_frame = dino_patch_delta_to_heatmap(future_dino_patches, baseline_dino_patches, current_frame.size)
    header_height = 96
    canvas = Image.new("RGB", (current_frame.width * 3, current_frame.height + header_height), (0, 0, 0))
    canvas.paste(current_frame, (0, header_height))
    canvas.paste(future_frame, (current_frame.width, header_height))
    canvas.paste(delta_frame, (current_frame.width * 2, header_height))

    draw = ImageDraw.Draw(canvas)
    label = (
        f"task {task_id + 1}/{num_tasks} | episode {episode_idx + 1}/{num_trials} | "
        f"step {step} | {task_description[:70]}"
    )
    latent_ids = latent_action_indices.detach().cpu().reshape(-1).tolist()
    draw.text((6, 6), label, fill=(255, 255, 255))
    status = "FUTURE USED BY ACTION DECODER" if future_prompt_used else "FUTURE NOT USED"
    if future_prompt_detail:
        status = f"{status} | {future_prompt_detail}"
    fill = (20, 125, 55) if future_prompt_used else (145, 35, 35)
    _draw_status_badge(draw, 6, 30, status, fill)
    draw.text((6, 58), f"VLM task latent ids: {latent_ids}", fill=(255, 255, 255))
    draw.text((6, 80), "current camera", fill=(255, 255, 255))
    draw.text((current_frame.width + 6, 80), "LAM future DINO from task latent action (PCA RGB)", fill=(255, 255, 255))
    draw.text((current_frame.width * 2 + 6, 80), "task-action effect: ||future - zero-task future||", fill=(255, 255, 255))

    suffix = Path(live_future_image_path).suffix.lower()
    image_format = "JPEG" if suffix in {".jpg", ".jpeg"} else "PNG"
    tmp_path = f"{live_future_image_path}.tmp"
    canvas.save(tmp_path, format=image_format)
    os.replace(tmp_path, live_future_image_path)


def build_future_prompt_modules(checkpoint, hidden_dim, device):
    future_prompt_projector = nn.Sequential(
        nn.LayerNorm(768),
        nn.Linear(768, hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, hidden_dim),
    )
    future_prompt_norm = nn.LayerNorm(hidden_dim)

    future_prompt_projector.load_state_dict(checkpoint["future_prompt_projector"])
    future_prompt_norm.load_state_dict(checkpoint["future_prompt_norm"])
    future_prompt_projector.to(device).eval()
    future_prompt_norm.to(device).eval()
    return future_prompt_projector, future_prompt_norm


def strip_decoder_net_prefix(state_dict):
    return {
        key[len("net."):] if key.startswith("net.") else key: value
        for key, value in state_dict.items()
    }


def infer_decoder_arch(checkpoint, state_dict):
    if isinstance(checkpoint, dict) and "decoder_arch" in checkpoint:
        return checkpoint["decoder_arch"]
    bare_state = strip_decoder_net_prefix(state_dict)
    if any(key.startswith("current_visual_pool.") for key in bare_state):
        if any(key.startswith("future_gate.") for key in bare_state):
            return DECODER_ARCH_TYPED_DUAL_POOL_GATED
        return DECODER_ARCH_TYPED_DUAL_POOL_NOGATE
    return DECODER_ARCH_LEGACY_CONCAT


def load_action_decoder_and_future_prompt(cfg, model, device):
    checkpoint = torch.load(cfg.action_decoder_path, map_location="cpu")
    hidden_dim = model.config.text_config.hidden_size

    future_prompt_projector, future_prompt_norm = None, None
    future_prompt_num_tokens = cfg.future_prompt_num_tokens
    if isinstance(checkpoint, dict) and "action_decoder" in checkpoint:
        decoder_state = checkpoint["action_decoder"]
        decoder_arch = infer_decoder_arch(checkpoint, decoder_state)
        checkpoint_has_future_prompt = (
            "future_prompt_projector" in checkpoint
            and "future_prompt_norm" in checkpoint
        )
        checkpoint_use_future_prompt = bool(checkpoint.get("use_future_prompt", checkpoint_has_future_prompt))
        if cfg.auto_use_future_prompt_from_checkpoint and cfg.use_future_prompt != checkpoint_use_future_prompt:
            print(
                "[*] Overriding use_future_prompt from checkpoint metadata: "
                f"{cfg.use_future_prompt} -> {checkpoint_use_future_prompt}"
            )
            cfg.use_future_prompt = checkpoint_use_future_prompt
        if cfg.use_future_prompt:
            future_prompt_projector, future_prompt_norm = build_future_prompt_modules(checkpoint, hidden_dim, device)
            future_prompt_num_tokens = checkpoint.get("future_prompt_num_tokens", future_prompt_num_tokens)
    else:
        decoder_state = checkpoint
        decoder_arch = infer_decoder_arch(checkpoint, decoder_state)
        if cfg.auto_use_future_prompt_from_checkpoint and cfg.use_future_prompt:
            print("[*] Plain decoder checkpoint detected; disabling use_future_prompt for legacy evaluation.")
            cfg.use_future_prompt = False

    action_decoder = ActionDecoder(cfg.window_size, decoder_arch=decoder_arch, visual_dim=hidden_dim)
    action_decoder.net.load_state_dict(strip_decoder_net_prefix(decoder_state), strict=True)

    if cfg.use_future_prompt and future_prompt_projector is None:
        raise ValueError(
            "`use_future_prompt=True` but the action decoder checkpoint does not contain "
            "`future_prompt_projector` and `future_prompt_norm`."
        )

    action_decoder.eval().to(device)
    multi_image = bool(checkpoint.get("multi_image", False)) if isinstance(checkpoint, dict) else False
    model._univla_multi_image = multi_image
    if multi_image:
        camera_names = tuple(checkpoint.get("camera_names", ("primary", "wrist")))
        num_cameras = int(checkpoint.get("num_cameras", len(camera_names)))
        camera_embedding = checkpoint.get("camera_embedding")
        if camera_embedding is None:
            raise ValueError("Multi-image checkpoint is missing `camera_embedding`.")
        camera_embedding = torch.as_tensor(camera_embedding).float()
        expected_shape = (1, num_cameras, 1, hidden_dim)
        if tuple(camera_embedding.shape) != expected_shape:
            raise ValueError(
                f"camera_embedding has shape {tuple(camera_embedding.shape)}, expected {expected_shape}."
            )
        if len(camera_names) != num_cameras:
            raise ValueError(
                f"Checkpoint camera_names={camera_names} does not match num_cameras={num_cameras}."
            )
        lam_camera_name = str(checkpoint.get("lam_camera_name", "primary"))
        if lam_camera_name not in camera_names:
            raise ValueError(
                f"Checkpoint LAM camera `{lam_camera_name}` is not in camera_names={camera_names}."
            )
        model._univla_camera_names = camera_names
        model._univla_num_cameras = num_cameras
        model._univla_camera_embedding = camera_embedding.to(device)
        model._univla_lam_camera_name = lam_camera_name
        print(f"[*] Enabled independent visual tokens for cameras: {camera_names}")
    print(
        "[*] Loaded action decoder: "
        f"arch={decoder_arch}, use_future_prompt={cfg.use_future_prompt}, "
        f"future_prompt_num_tokens={future_prompt_num_tokens}"
    )
    return action_decoder, future_prompt_projector, future_prompt_norm, future_prompt_num_tokens


def generated_ids_to_latent_indices(generated_ids):
    return (generated_ids[:, -4:] - 32001).clamp(min=0).long()


def pool_future_dino_patches(future_dino_patches, future_prompt_num_tokens):
    if future_prompt_num_tokens is None or future_dino_patches.shape[1] == future_prompt_num_tokens:
        return future_dino_patches

    bsz, num_patches, channels = future_dino_patches.shape
    side = int(np.sqrt(num_patches))
    target_side = int(np.sqrt(future_prompt_num_tokens))
    if side * side != num_patches or target_side * target_side != future_prompt_num_tokens:
        raise ValueError("Future prompt token counts must be square grids when pooling is required.")
    future_dino_patches = future_dino_patches.transpose(1, 2).reshape(bsz, channels, side, side)
    future_dino_patches = F.adaptive_avg_pool2d(future_dino_patches, (target_side, target_side))
    return future_dino_patches.flatten(2).transpose(1, 2)


def predict_future_visual_embed(
    lam,
    image_transform_lam,
    future_prompt_projector,
    future_prompt_norm,
    image,
    generated_ids,
    future_prompt_num_tokens,
    future_uncontrol_strategy,
    return_future_dino_patches=False,
):
    device = lam.device
    current_frame = image_transform_lam(image).unsqueeze(0).to(device)
    latent_action_indices = generated_ids_to_latent_indices(generated_ids).to(device)

    if current_frame.dim() != 4:
        raise ValueError("Expected current frame to have shape (B, C, H, W).")

    with torch.no_grad():
        if future_uncontrol_strategy == "zero":
            latent_action_indices_uncontrol = None
        elif future_uncontrol_strategy == "current":
            video = torch.stack([current_frame[0], current_frame[0]], dim=0).unsqueeze(0)
            latent_action_indices_uncontrol = lam.vq_encode(video)["indices_uncontrol"].squeeze(0)
        else:
            raise ValueError(f"Unsupported future_uncontrol_strategy: {future_uncontrol_strategy}")
        future_dino_patches = lam.decode_future_patches_from_current(
            current_frame,
            latent_action_indices,
            latent_action_indices_uncontrol,
        ).squeeze(1)

        baseline_future_dino_patches = None
        if return_future_dino_patches:
            baseline_future_dino_patches = lam.decode_future_patches_from_current(
                current_frame,
                torch.zeros_like(latent_action_indices),
                latent_action_indices_uncontrol,
            ).squeeze(1)

        future_dino_patches = pool_future_dino_patches(future_dino_patches, future_prompt_num_tokens)
        if baseline_future_dino_patches is not None:
            baseline_future_dino_patches = pool_future_dino_patches(
                baseline_future_dino_patches,
                future_prompt_num_tokens,
            )

        projector_dtype = next(future_prompt_projector.parameters()).dtype
        future_dino_patches = future_dino_patches.to(
            device=next(future_prompt_projector.parameters()).device,
            dtype=projector_dtype,
        )
        future_visual_embed = future_prompt_norm(future_prompt_projector(future_dino_patches))
        future_dino_patches_for_viz = None
        baseline_future_dino_patches_for_viz = None
        if return_future_dino_patches:
            future_dino_patches_for_viz = future_dino_patches.detach().float().cpu()
            baseline_future_dino_patches_for_viz = baseline_future_dino_patches.detach().float().cpu()
        return future_visual_embed, future_dino_patches_for_viz, baseline_future_dino_patches_for_viz, latent_action_indices.detach().cpu()



@draccus.wrap()
def eval_libero(cfg: GenerateConfig) -> None:
    assert cfg.pretrained_checkpoint is not None, "cfg.pretrained_checkpoint must not be None!"
    if "image_aug" in cfg.pretrained_checkpoint:
        assert cfg.center_crop, "Expecting `center_crop==True` because model was trained with image augmentations!"
    assert not (cfg.load_in_8bit and cfg.load_in_4bit), "Cannot use both 8-bit and 4-bit quantization!"
    if cfg.exec_horizon < 1 or cfg.exec_horizon > cfg.window_size:
        raise ValueError(f"`exec_horizon` must be in [1, {cfg.window_size}], got {cfg.exec_horizon}.")
    if "EVAL_RANK" not in os.environ and "LOCAL_RANK" in os.environ:
        cfg.eval_rank = int(os.environ["LOCAL_RANK"])
    if "EVAL_WORLD_SIZE" not in os.environ and "WORLD_SIZE" in os.environ:
        cfg.eval_world_size = int(os.environ["WORLD_SIZE"])
    if cfg.eval_world_size < 1:
        raise ValueError(f"`eval_world_size` must be >= 1, got {cfg.eval_world_size}.")
    if cfg.eval_rank < 0 or cfg.eval_rank >= cfg.eval_world_size:
        raise ValueError(
            f"`eval_rank` must be in [0, {cfg.eval_world_size}), got {cfg.eval_rank}."
        )
    cfg.live_image_path = add_rank_suffix(cfg.live_image_path, cfg.eval_rank, cfg.eval_world_size)
    cfg.live_future_image_path = add_rank_suffix(
        cfg.live_future_image_path, cfg.eval_rank, cfg.eval_world_size
    )
    cfg.libero_plus_results_csv_path = add_rank_suffix(
        cfg.libero_plus_results_csv_path, cfg.eval_rank, cfg.eval_world_size
    )

    # Set random seed
    set_seed_everywhere(cfg.seed)

    # LIBERO-plus uses expanded task files under the original LIBERO suite keys.
    if cfg.benchmark_suite_name is None:
        cfg.benchmark_suite_name = resolve_libero_task_suite_name(cfg.task_suite_name)
    if cfg.unnorm_key is None:
        cfg.unnorm_key = cfg.benchmark_suite_name

    # Load model
    model = get_model(cfg)
    device = model.device

    # Load action decoder and future-prompt modules
    action_decoder, future_prompt_projector, future_prompt_norm, future_prompt_num_tokens = (
        load_action_decoder_and_future_prompt(cfg, model, device)
    )

    lam = None
    image_transform_lam = transforms.ToTensor()
    if cfg.use_future_prompt:
        lam = load_lam(cfg, device)

    # wrapped_model Check that the model contains the action un-normalization key
    if cfg.model_family == "openvla":
        # In some cases, the key must be manually modified (e.g. after training on a modified version of the dataset
        # with the suffix "_no_noops" in the dataset name)
        if cfg.unnorm_key not in model.norm_stats and f"{cfg.unnorm_key}_no_noops" in model.norm_stats:
            cfg.unnorm_key = f"{cfg.unnorm_key}_no_noops"
        available_norm_keys = sorted(model.norm_stats.keys())
        assert cfg.unnorm_key in model.norm_stats, (
            f"Action un-norm key {cfg.unnorm_key} not found in VLA `norm_stats`! "
            f"Available keys: {available_norm_keys}"
        )

    # wrapped_model Get Hugging Face processor
    processor = None
    if cfg.model_family == "openvla":
        processor = get_processor(cfg)

    # Initialize local logging
    run_id = f"EVAL-{cfg.task_suite_name}-{cfg.model_family}-{DATE_TIME}"
    if cfg.run_id_note is not None:
        run_id += f"--{cfg.run_id_note}"
    if cfg.eval_world_size > 1:
        run_id += f"--rank{cfg.eval_rank}-of{cfg.eval_world_size}"
    os.makedirs(cfg.local_log_dir, exist_ok=True)
    local_log_filepath = os.path.join(cfg.local_log_dir, run_id + ".txt")
    log_file = open(local_log_filepath, "w")
    print(f"Logging to local log file: {local_log_filepath}")

    # Initialize Weights & Biases logging as well
    if cfg.use_wandb:
        wandb.init(
            entity=cfg.wandb_entity,
            project=cfg.wandb_project,
            name=run_id,
        )

    # Initialize LIBERO task suite
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[cfg.benchmark_suite_name]()
    num_tasks_in_suite = task_suite.n_tasks
    libero_plus_metadata_by_name, _ = load_libero_plus_task_metadata(cfg, log_file)
    all_task_ids = list(range(num_tasks_in_suite))
    filtered_task_ids, filtered_category_label = filter_libero_plus_task_ids_by_category(
        task_suite,
        all_task_ids,
        libero_plus_metadata_by_name,
        cfg.libero_plus_filter_category,
    )
    task_ids = [
        task_id
        for task_idx, task_id in enumerate(filtered_task_ids)
        if task_idx % cfg.eval_world_size == cfg.eval_rank
    ]
    if filtered_category_label is not None:
        filter_message = (
            f"LIBERO-plus category filter: {filtered_category_label} "
            f"({len(filtered_task_ids)}/{num_tasks_in_suite} tasks before rank split)."
        )
        print(filter_message)
        log_file.write(filter_message + "\n")
    if cfg.eval_world_size > 1:
        parallel_message = (
            f"Eval rank {cfg.eval_rank}/{cfg.eval_world_size} handling task ids: {task_ids}"
        )
        print(parallel_message)
        log_file.write(parallel_message + "\n")
    category_stats = {label: _empty_success_stats() for label in LIBERO_PLUS_LEADERBOARD_ORDER}
    difficulty_stats = {}
    results_csv_file = None
    results_csv_writer = None
    if libero_plus_metadata_by_name:
        matched_task_count = sum(
            1
            for task_idx in range(num_tasks_in_suite)
            if getattr(task_suite.get_task(task_idx), "name", "") in libero_plus_metadata_by_name
        )
        match_message = (
            f"Matched LIBERO-plus classification metadata for "
            f"{matched_task_count}/{num_tasks_in_suite} tasks."
        )
        print(match_message)
        log_file.write(match_message + "\n")
        if matched_task_count == 0:
            warning = (
                "Warning: no current benchmark task names matched the LIBERO-plus classification file. "
                "Check that PYTHONPATH/LIBERO_CONFIG_PATH are pointing to LIBERO-plus, not original LIBERO."
            )
            print(warning)
            log_file.write(warning + "\n")

        results_csv_filepath = (
            cfg.libero_plus_results_csv_path
            if cfg.libero_plus_results_csv_path is not None
            else local_log_filepath.replace(".txt", "_libero_plus_results.csv")
        )
        results_csv_dir = os.path.dirname(results_csv_filepath)
        if results_csv_dir:
            os.makedirs(results_csv_dir, exist_ok=True)
        results_csv_file = open(results_csv_filepath, "w", newline="")
        results_csv_writer = csv.DictWriter(
            results_csv_file,
            fieldnames=[
                "suite",
                "task_index",
                "classification_id",
                "task_name",
                "task_description",
                "category",
                "leaderboard_column",
                "difficulty_level",
                "episode_index",
                "success",
            ],
        )
        results_csv_writer.writeheader()
        log_file.write(f"LIBERO-plus per-episode CSV: {results_csv_filepath}\n")

    log_file.write(f"Task suite: {cfg.task_suite_name}\n")
    if cfg.benchmark_suite_name != cfg.task_suite_name:
        log_file.write(f"Benchmark suite: {cfg.benchmark_suite_name}\n")
    log_file.write(f"Action un-norm key: {cfg.unnorm_key}\n")
    log_file.write(f"Tested Ckpt': {cfg.pretrained_checkpoint.split('/')[-1]} \n")

    # Get expected image dimensions
    resize_size = get_image_resize_size(cfg)

    latent_action_detokenize = [f'<ACT_{i}>' for i in range(32)]

    # Start evaluation
    total_episodes, total_successes = 0, 0
    for task_id in tqdm.tqdm(task_ids):

        # Get task
        task = task_suite.get_task(task_id)
        task_metadata = get_libero_plus_task_metadata(task, libero_plus_metadata_by_name)
        task_category = task_metadata["category"]
        task_leaderboard_label = get_libero_plus_leaderboard_label(task_category)
        task_difficulty_level = task_metadata["difficulty_level"]
        if task_leaderboard_label not in category_stats:
            category_stats[task_leaderboard_label] = _empty_success_stats()

        # Get default LIBERO initial states
        initial_states = task_suite.get_task_init_states(task_id)

        # Initialize LIBERO environment and task description
        env, task_description = get_libero_env(task, cfg.model_family, resolution=256)

        # Start episodes
        task_episodes, task_successes = 0, 0
        for episode_idx in tqdm.tqdm(range(cfg.num_trials_per_task)):
            print(f"\nTask: {task_description}")
            log_file.write(f"\nTask: {task_description}\n")

            # Reset environment
            env.reset()
            action_decoder.reset()
            hist_action = ''
            prev_hist_action = ['']

            # Set initial states
            obs = env.set_init_state(initial_states[episode_idx])

            # Setup
            done = False
            t = 0
            replay_images = []
            if cfg.benchmark_suite_name == "libero_spatial":
                max_steps = 240  # longest training demo has 193 steps
            elif cfg.benchmark_suite_name == "libero_object":
                max_steps = 300  # longest training demo has 254 steps
            elif cfg.benchmark_suite_name == "libero_goal":
                max_steps = 320  # longest training demo has 270 steps
            elif cfg.benchmark_suite_name == "libero_10":
                max_steps = 550  # longest training demo has 505 steps
            elif cfg.benchmark_suite_name == "libero_90":
                max_steps = 420  # longest training demo has 373 steps

            action_queue = deque()
            print(f"Starting episode {task_episodes+1}...")
            log_file.write(f"Starting episode {task_episodes+1}...\n")
            while t < max_steps + cfg.num_steps_wait:
                try:
                    # IMPORTANT: Do nothing for the first few timesteps because the simulator drops objects
                    # and we need to wait for them to fall
                    if t < cfg.num_steps_wait:
                        obs, reward, done, info = env.step(get_libero_dummy_action(cfg.model_family))
                        t += 1
                        continue
                    
                    if len(action_queue) == 0:
                        # Get preprocessed image
                        if getattr(model, "_univla_multi_image", False):
                            images = get_libero_images(obs, resize_size, model._univla_camera_names)
                            img = images[model._univla_lam_camera_name]
                        else:
                            images = None
                            img = get_libero_image(obs, resize_size)

                        if cfg.save_video:
                            replay_images.append(img)
                        should_save_live_image = (
                            bool(cfg.live_image_path)
                            and t % max(1, cfg.live_image_interval) == 0
                        )

                        # Prepare observations dict
                        # Note: UniVLA does not take proprio state as input
                        observation = {
                            "full_image": img,
                            "state": np.concatenate(
                                (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
                            ),
                        }
                        if images is not None:
                            observation["images"] = images

                        # Prepare history latent action tokens
                        start_idx = len(prev_hist_action) if len(prev_hist_action) < 4 else 4
                        prompt_hist_action_list = [prev_hist_action[idx] for idx in range(-1 * start_idx, 0)]
                        prompt_hist_action = ''
                        for latent_action in prompt_hist_action_list:
                            prompt_hist_action += latent_action

                        action_norm_stats = model.get_action_stats(cfg.unnorm_key)
                        mask = action_norm_stats.get("mask", np.ones_like(action_norm_stats["q01"], dtype=bool))
                        action_high, action_low = np.array(action_norm_stats["q99"]), np.array(action_norm_stats["q01"])

                        max_action_attempts = max(1, cfg.no_op_action_retries + 1)
                        decoder_snapshot = action_decoder.snapshot()
                        selected_future_dino_patches = None
                        selected_baseline_future_dino_patches = None
                        selected_latent_action_indices_for_viz = None
                        selected_future_prompt_used = False
                        selected_future_prompt_detail = format_future_prompt_detail(action_decoder)
                        should_save_future_dino = (
                            bool(cfg.live_future_image_path)
                            and t % max(1, cfg.live_image_interval) == 0
                        )

                        for action_attempt in range(max_action_attempts):
                            if action_attempt > 0:
                                action_decoder.restore(decoder_snapshot)

                            # Query model to get action
                            latent_action, visual_embed, generated_ids = get_latent_action(
                                cfg,
                                model,
                                observation,
                                task_description,
                                processor=processor,
                                hist_action=prev_hist_action[-1],
                            )
                            future_visual_embed = None
                            if cfg.use_future_prompt:
                                (
                                    future_visual_embed,
                                    future_dino_patches,
                                    baseline_future_dino_patches,
                                    latent_action_indices_for_viz,
                                ) = predict_future_visual_embed(
                                    lam,
                                    image_transform_lam,
                                    future_prompt_projector,
                                    future_prompt_norm,
                                    img,
                                    generated_ids,
                                    future_prompt_num_tokens,
                                    cfg.future_uncontrol_strategy,
                                    return_future_dino_patches=should_save_future_dino,
                                )
                                selected_future_dino_patches = future_dino_patches
                                selected_baseline_future_dino_patches = baseline_future_dino_patches
                                selected_latent_action_indices_for_viz = latent_action_indices_for_viz

                            action_chunk = action_decoder(
                                latent_action,
                                visual_embed,
                                mask,
                                action_low,
                                action_high,
                                exec_horizon=cfg.exec_horizon,
                                future_visual_embed=future_visual_embed,
                            )
                            current_future_prompt_used = future_visual_embed is not None
                            current_future_prompt_detail = format_future_prompt_detail(action_decoder)
                            action_chunk = np.atleast_2d(action_chunk)
                            processed_action_chunk = []
                            for action in action_chunk:
                                # Normalize gripper action [0,1] -> [-1,+1] because the environment expects the latter
                                action = normalize_gripper_action(action, binarize=True)

                                # wrapped_model The dataloader flips the sign of the gripper action to align with other datasets
                                # (0 = close, 1 = open), so flip it back (-1 = open, +1 = close) before executing the action
                                if cfg.model_family == "openvla":
                                    action = invert_gripper_action(action)
                                processed_action_chunk.append(action)

                            first_action = processed_action_chunk[0]
                            arm_action_norm = float(np.linalg.norm(first_action[:6]))
                            if arm_action_norm >= cfg.min_arm_action_norm or action_attempt == max_action_attempts - 1:
                                selected_future_prompt_used = current_future_prompt_used
                                selected_future_prompt_detail = current_future_prompt_detail
                                if arm_action_norm < cfg.min_arm_action_norm:
                                    message = (
                                        f"Near no-op action after {max_action_attempts} attempts at step {t}: "
                                        f"arm_norm={arm_action_norm:.6f}, action={first_action}"
                                    )
                                    print(message)
                                    log_file.write(message + "\n")
                                elif action_attempt > 0:
                                    message = (
                                        f"Resampled near no-op action at step {t}: "
                                        f"attempt={action_attempt + 1}, arm_norm={arm_action_norm:.6f}"
                                    )
                                    print(message)
                                    log_file.write(message + "\n")
                                break

                            message = (
                                f"Near no-op action at step {t}; resampling "
                                f"({action_attempt + 1}/{max_action_attempts - 1}), arm_norm={arm_action_norm:.6f}"
                            )
                            print(message)
                            log_file.write(message + "\n")

                        if should_save_live_image:
                            save_live_eval_image(
                                img,
                                cfg.live_image_path,
                                task_id,
                                num_tasks_in_suite,
                                episode_idx,
                                cfg.num_trials_per_task,
                                t,
                                task_description,
                                future_prompt_used=selected_future_prompt_used,
                                future_prompt_detail=selected_future_prompt_detail,
                                camera_images=images,
                            )

                        if cfg.use_future_prompt and should_save_future_dino:
                            save_live_future_dino_image(
                                img,
                                selected_future_dino_patches,
                                selected_baseline_future_dino_patches,
                                selected_latent_action_indices_for_viz,
                                cfg.live_future_image_path,
                                task_id,
                                num_tasks_in_suite,
                                episode_idx,
                                cfg.num_trials_per_task,
                                t,
                                task_description,
                                future_prompt_used=selected_future_prompt_used,
                                future_prompt_detail=selected_future_prompt_detail,
                            )

                        # Record history latent actions for the accepted action chunk.
                        hist_action = ''
                        for latent_action_ids in generated_ids[0]:
                            hist_action += latent_action_detokenize[latent_action_ids.item() - 32001]
                        prev_hist_action.append(hist_action)
                        action_queue.extend(processed_action_chunk)

                    action = action_queue.popleft()

                    # Execute action in environment
                    obs, reward, done, info = env.step(action.tolist())
                    if done:
                        task_successes += 1
                        total_successes += 1
                        break
                    t += 1

                except Exception as e:
                    print(f"Caught exception: {e}")
                    log_file.write(f"Caught exception: {e}\n")
                    break

            task_episodes += 1
            total_episodes += 1
            if libero_plus_metadata_by_name:
                success = bool(done)
                _update_success_stats(category_stats[task_leaderboard_label], success)
                if task_difficulty_level != "":
                    difficulty_stats.setdefault(task_difficulty_level, _empty_success_stats())
                    _update_success_stats(difficulty_stats[task_difficulty_level], success)
                if results_csv_writer is not None:
                    results_csv_writer.writerow(
                        {
                            "suite": cfg.task_suite_name,
                            "task_index": task_id,
                            "classification_id": task_metadata["id"],
                            "task_name": task_metadata["name"],
                            "task_description": task_description,
                            "category": task_category,
                            "leaderboard_column": task_leaderboard_label,
                            "difficulty_level": task_difficulty_level,
                            "episode_index": episode_idx,
                            "success": int(success),
                        }
                    )
                    results_csv_file.flush()

            if cfg.save_video:
                # Save a replay video of the episode
                save_rollout_video(
                    replay_images, total_episodes, success=done, task_description=task_description, log_file=log_file
                )

            # Log current results
            print(f"Success: {done}")
            print(f"# episodes completed so far: {total_episodes}")
            print(f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)")
            log_file.write(f"Success: {done}\n")
            log_file.write(f"# episodes completed so far: {total_episodes}\n")
            log_file.write(f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)\n")
            if libero_plus_metadata_by_name:
                current_category_stats = category_stats[task_leaderboard_label]
                category_line = (
                    f"LIBERO-plus category: {task_leaderboard_label} "
                    f"({task_category}), difficulty={task_difficulty_level}, "
                    f"category_success={_format_success_stats(current_category_stats)}"
                )
                print(category_line)
                log_file.write(category_line + "\n")
            log_file.flush()

        # Log final results
        print(f"Current task success rate: {float(task_successes) / float(task_episodes)}")
        print(f"Current total success rate: {float(total_successes) / float(total_episodes)}")
        log_file.write(f"Current task success rate: {float(task_successes) / float(task_episodes)}\n")
        log_file.write(f"Current total success rate: {float(total_successes) / float(total_episodes)}\n")
        log_file.flush()
        if cfg.use_wandb:
            wandb.log(
                {
                    f"success_rate/{task_description}": float(task_successes) / float(task_episodes),
                    f"num_episodes/{task_description}": task_episodes,
                }
            )

    if total_episodes == 0:
        message = f"Eval rank {cfg.eval_rank}/{cfg.eval_world_size} had no assigned tasks."
        print(message)
        log_file.write(message + "\n")
        if results_csv_file is not None:
            results_csv_file.close()
        log_file.close()
        if cfg.use_wandb:
            wandb.save(local_log_filepath)
        return

    if libero_plus_metadata_by_name:
        write_libero_plus_leaderboard_summary(
            log_file,
            category_stats,
            difficulty_stats,
            total_successes,
            total_episodes,
        )

    if results_csv_file is not None:
        results_csv_file.close()

    # Save local log file
    log_file.close()

    # Push total metrics and local log file to wandb
    if cfg.use_wandb:
        wandb_metrics = {
            "success_rate/total": float(total_successes) / float(total_episodes),
            "num_episodes/total": total_episodes,
        }
        if libero_plus_metadata_by_name:
            for label in LIBERO_PLUS_LEADERBOARD_ORDER:
                rate = _success_rate_percent(category_stats[label])
                if rate is not None:
                    wandb_metrics[f"libero_plus_leaderboard/{label}"] = rate
            wandb_metrics["libero_plus_leaderboard/Total"] = total_successes / total_episodes * 100.0
        wandb.log(wandb_metrics)
        wandb.save(local_log_filepath)


if __name__ == "__main__":
    eval_libero()
