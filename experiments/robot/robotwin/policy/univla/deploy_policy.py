import json
import math
import os
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms


def _insert_repo_path(path: Optional[str]) -> None:
    if path is None:
        return
    path = str(Path(path).expanduser().resolve())
    if path not in sys.path:
        sys.path.insert(0, path)


_insert_repo_path(os.environ.get("UNIVLA_REPO"))


@dataclass
class InferenceConfig:
    univla_repo: Optional[str] = None
    checkpoint_path: Optional[str] = None
    action_decoder_path: Optional[str] = None
    lam_path: Optional[str] = None
    action_stats_path: Optional[str] = None
    unnorm_key: Optional[str] = None

    load_in_8bit: bool = False
    load_in_4bit: bool = False
    torch_dtype: str = "bf16"
    attn_implementation: str = "flash_attention_2"
    device: str = "cuda:0"
    center_crop: bool = False

    window_size: int = 12
    exec_horizon: int = 12
    action_dim: Optional[int] = None
    decoder_tanh: bool = False
    normalization: str = "auto"
    history_len: int = 1
    sample_latent_action: bool = True
    temperature: float = 0.75
    top_p: float = 0.9

    use_future_prompt: bool = False
    future_prompt_num_tokens: Optional[int] = None
    future_uncontrol_strategy: str = "zero"

    action_type: str = "qpos"
    controlled_arm: str = "right"
    delta_position_scale: float = 1.0
    delta_rotation_scale: float = 1.0
    gripper_threshold: float = 0.99
    qpos_binarize_gripper: bool = False
    qpos_promote_future_close: bool = False
    qpos_future_close_threshold: float = 0.5
    qpos_gripper_close_delay_steps: int = 0
    qpos_split_gripper_close: bool = False
    qpos_split_gripper_close_threshold: float = 0.7
    qpos_split_gripper_open_threshold: float = 0.8
    qpos_split_gripper_close_max_per_chunk: int = 2
    qpos_force_close_on_stall: bool = False
    qpos_force_close_min_chunks: int = 6
    qpos_stall_move_threshold: float = 0.12
    qpos_force_close_gripper_threshold: float = 1.0
    debug_gripper: bool = True
    debug_qpos: bool = True

    left_arm_dim: Optional[int] = None
    right_arm_dim: Optional[int] = None

    image_camera_names: str = "head_camera,left_camera,right_camera"
    live_frame_dir: Optional[str] = None
    live_frame_camera: str = "head_camera"
    live_frame_name: str = "latest.jpg"


def _torch_dtype(name: str) -> torch.dtype:
    name = str(name).lower()
    if name in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if name in {"fp16", "float16", "half"}:
        return torch.float16
    if name in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"Unsupported torch dtype: {name}")


def _register_univla_hf_classes():
    from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor

    from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
    from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
    from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor

    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)
    return AutoModelForVision2Seq, AutoProcessor


def _strip_module_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k.removeprefix("module."): v for k, v in state_dict.items()}


def _find_projection_weight(state_dict: dict[str, torch.Tensor]) -> tuple[str, torch.Tensor]:
    candidates = [
        (key, value)
        for key, value in state_dict.items()
        if key in {"proj.0.weight", "net.proj.0.weight"} and getattr(value, "ndim", 0) == 2
    ]
    if not candidates:
        raise ValueError("Could not infer decoder output dim: no `proj.0.weight` in checkpoint.")
    return candidates[0]


def _decoder_uses_proprio(state_dict: dict[str, torch.Tensor]) -> bool:
    return any("proprio_proj.0.weight" in key for key in state_dict)


def _find_proprio_weight(state_dict: dict[str, torch.Tensor]) -> Optional[torch.Tensor]:
    for key, value in state_dict.items():
        if key.endswith("proprio_proj.0.weight") and getattr(value, "ndim", 0) == 2:
            return value
    return None


def _normalize_decoder_key(key: str) -> str:
    return key.replace("attn_pool", "latent_action_pool")


def _make_action_decoder_classes(use_proprio: bool):
    from prismatic.models.policy.transformer_utils import MAPBlock

    class ActionDecoderHead(nn.Module):
        def __init__(
            self,
            window_size: int,
            action_dim: int,
            hidden_dim: int = 512,
            use_tanh: bool = False,
            proprio_dim: Optional[int] = None,
        ):
            super().__init__()
            self.latent_action_pool = MAPBlock(
                n_latents=1,
                vis_dim=4096,
                embed_dim=hidden_dim,
                n_heads=hidden_dim // 64,
            )
            self.visual_pool = MAPBlock(
                n_latents=1,
                vis_dim=4096,
                embed_dim=hidden_dim,
                n_heads=hidden_dim // 64,
            )
            self.proprio_proj = None
            proj_dim = hidden_dim
            if use_proprio:
                if proprio_dim is None:
                    raise ValueError("`proprio_dim` is required for a proprio-conditioned action decoder.")
                self.proprio_proj = nn.Sequential(
                    nn.Linear(proprio_dim, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                proj_dim = hidden_dim * 2

            layers: list[nn.Module] = [nn.Linear(proj_dim, action_dim * window_size)]
            if use_tanh:
                layers.append(nn.Tanh())
            self.proj = nn.Sequential(*layers)

        def forward(
            self,
            latent_action_tokens: torch.Tensor,
            visual_embed: torch.Tensor,
            proprio: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            latent_action_tokens = latent_action_tokens[:, -4:]
            visual_embed = self.visual_pool(visual_embed)
            action_token = self.latent_action_pool(latent_action_tokens, init_embed=visual_embed)
            if self.proprio_proj is not None:
                if proprio is None:
                    raise ValueError("This action decoder expects proprio input.")
                proprio = self.proprio_proj(proprio.to(action_token.device, dtype=action_token.dtype))
                action_token = torch.cat([action_token, proprio], dim=-1)
            return self.proj(action_token)

    class ActionDecoder(nn.Module):
        def __init__(
            self,
            window_size: int,
            action_dim: int,
            hidden_dim: int = 512,
            use_tanh: bool = False,
            proprio_dim: Optional[int] = None,
        ):
            super().__init__()
            self.window_size = window_size
            self.action_dim = action_dim
            self.net = ActionDecoderHead(window_size, action_dim, hidden_dim, use_tanh, proprio_dim)

        def forward(
            self,
            latent_actions: torch.Tensor,
            visual_embed: torch.Tensor,
            proprio: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            pred = self.net(latent_actions.to(torch.float), visual_embed.to(torch.float), proprio)
            return pred.reshape(-1, self.window_size, self.action_dim)

    return ActionDecoder


def _load_decoder_checkpoint(path: str) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    checkpoint = torch.load(path, map_location="cpu")
    if isinstance(checkpoint, dict) and "action_decoder" in checkpoint:
        state_dict = checkpoint["action_decoder"]
    else:
        state_dict = checkpoint
    if not isinstance(state_dict, dict):
        raise ValueError(f"Unsupported action decoder checkpoint at {path}")
    state_dict = _strip_module_prefix(state_dict)
    state_dict = {_normalize_decoder_key(key): value for key, value in state_dict.items()}
    return checkpoint if isinstance(checkpoint, dict) else {}, state_dict


def _load_json_or_pickle(path: str) -> Any:
    suffix = Path(path).suffix.lower()
    if suffix in {".pkl", ".pickle"}:
        with open(path, "rb") as f:
            return pickle.load(f)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _as_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float32)


class ActionNormalizer:
    def __init__(self, stats: Optional[dict[str, Any]], mode: str, key: Optional[str] = None):
        self.stats = self._select_stats(stats, key)
        self.mode = self._resolve_mode(mode)

    @staticmethod
    def _select_stats(stats: Optional[dict[str, Any]], key: Optional[str]) -> Optional[dict[str, Any]]:
        if stats is None:
            return None
        if "action" in stats:
            return stats["action"]
        if key and key in stats:
            selected = stats[key]
            return selected.get("action", selected)
        if len(stats) == 1 and isinstance(next(iter(stats.values())), dict):
            selected = next(iter(stats.values()))
            return selected.get("action", selected)
        return stats

    def _resolve_mode(self, mode: str) -> str:
        mode = str(mode).lower()
        if mode != "auto":
            return mode
        if self.stats is None:
            return "none"
        keys = set(self.stats.keys())
        if {"q01", "q99"}.issubset(keys):
            return "q01_q99"
        if {"action_mean", "action_std"}.issubset(keys):
            return "mean_std"
        if {"mean", "std"}.issubset(keys):
            return "mean_std"
        if {"action_min", "action_max"}.issubset(keys):
            return "min_max"
        if {"min", "max"}.issubset(keys):
            return "min_max"
        return "none"

    def __call__(self, actions: np.ndarray) -> np.ndarray:
        if self.stats is None or self.mode == "none":
            return actions.astype(np.float32)

        if self.mode == "q01_q99":
            low = _as_numpy(self.stats["q01"])
            high = _as_numpy(self.stats["q99"])
            mask = _as_numpy(self.stats.get("mask", np.ones_like(low))).astype(bool)
            return np.where(mask, 0.5 * (actions + 1.0) * (high - low) + low, actions).astype(np.float32)

        if self.mode == "min_max":
            low = _as_numpy(self.stats.get("action_min", self.stats.get("min")))
            high = _as_numpy(self.stats.get("action_max", self.stats.get("max")))
            return (0.5 * (actions + 1.0) * (high - low) + low).astype(np.float32)

        if self.mode == "mean_std":
            mean = _as_numpy(self.stats.get("action_mean", self.stats.get("mean")))
            std = _as_numpy(self.stats.get("action_std", self.stats.get("std")))
            return (actions * std + mean).astype(np.float32)

        raise ValueError(f"Unsupported normalization mode: {self.mode}")


class ProprioNormalizer:
    def __init__(self, stats: Optional[dict[str, Any]]):
        self.mean = None
        self.std = None
        selected = self._select_stats(stats)
        if selected is not None:
            mean = selected.get("qpos_mean", selected.get("mean"))
            std = selected.get("qpos_std", selected.get("std"))
            if mean is not None and std is not None:
                self.mean = _as_numpy(mean)
                self.std = np.maximum(_as_numpy(std), 1e-6)

    @staticmethod
    def _select_stats(stats: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
        if stats is None:
            return None
        if "qpos_mean" in stats or "qpos_std" in stats:
            return stats
        if "proprio" in stats:
            return stats["proprio"]
        if len(stats) == 1 and isinstance(next(iter(stats.values())), dict):
            selected = next(iter(stats.values()))
            if "proprio" in selected:
                return selected["proprio"]
            return selected
        return stats

    def __call__(self, proprio: np.ndarray) -> np.ndarray:
        proprio = np.asarray(proprio, dtype=np.float32)
        if self.mean is None or self.std is None:
            return proprio
        return ((proprio - self.mean) / self.std).astype(np.float32)


def _crop_center(image: Image.Image, crop_scale: float = 0.9) -> Image.Image:
    width, height = image.size
    scale = math.sqrt(crop_scale)
    crop_w, crop_h = int(width * scale), int(height * scale)
    left = (width - crop_w) // 2
    top = (height - crop_h) // 2
    return image.crop((left, top, left + crop_w, top + crop_h)).resize((width, height))


def _parse_csv_names(names: str) -> list[str]:
    return [name.strip() for name in str(names).split(",") if name.strip()]


def _compose_camera_images(images: list[Image.Image]) -> Image.Image:
    if len(images) == 1:
        return images[0]

    target_h = images[0].height
    resized = [
        image if image.height == target_h else image.resize((round(image.width * target_h / image.height), target_h))
        for image in images
    ]
    canvas = Image.new("RGB", (sum(image.width for image in resized), target_h))
    x_offset = 0
    for image in resized:
        canvas.paste(image, (x_offset, 0))
        x_offset += image.width
    return canvas


def _delay_gripper_close(values: np.ndarray, current: Any, delay_steps: int) -> np.ndarray:
    if delay_steps <= 0 or values.size == 0:
        return values.astype(np.float32)
    try:
        current_value = float(current)
    except (TypeError, ValueError):
        current_value = float(values[0])
    if not np.isfinite(current_value):
        current_value = float(values[0])
    shifted = np.concatenate(
        [
            np.full(delay_steps, current_value, dtype=np.float32),
            values.astype(np.float32),
        ]
    )[: values.shape[0]]
    return np.maximum(values, shifted).astype(np.float32)


def _finite_float(value: Any, fallback: float) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return fallback
    return result if np.isfinite(result) else fallback


def _split_gripper_close_actions(
    actions: np.ndarray,
    left_gripper_idx: int,
    right_gripper_idx: int,
    cur_left: Any,
    cur_right: Any,
    close_threshold: float,
    open_threshold: float,
    max_splits: int,
) -> tuple[np.ndarray, int]:
    if max_splits <= 0 or actions.shape[0] == 0:
        return actions, 0

    prev_left = _finite_float(cur_left, float(actions[0, left_gripper_idx]))
    prev_right = _finite_float(cur_right, float(actions[0, right_gripper_idx]))
    split_count = 0
    processed: list[np.ndarray] = []

    for action in actions:
        action = action.astype(np.float32, copy=True)
        left_cmd = float(action[left_gripper_idx])
        right_cmd = float(action[right_gripper_idx])
        left_closing = prev_left >= open_threshold and left_cmd <= close_threshold
        right_closing = prev_right >= open_threshold and right_cmd <= close_threshold

        if split_count < max_splits and (left_closing or right_closing):
            preclose = action.copy()
            if left_closing:
                preclose[left_gripper_idx] = prev_left
            if right_closing:
                preclose[right_gripper_idx] = prev_right
            processed.append(preclose)
            split_count += 1

        processed.append(action)
        prev_left = left_cmd
        prev_right = right_cmd

    return np.stack(processed, axis=0).astype(np.float32), split_count


def _axis_angle_to_quat(axis_angle: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(axis_angle))
    if angle < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    axis = axis_angle / angle
    half = angle / 2.0
    return np.array([math.cos(half), *(math.sin(half) * axis)], dtype=np.float32)


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float32,
    )


def _normalize_quat(q: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(q))
    if norm < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return (q / norm).astype(np.float32)


def _generated_ids_to_latent_indices(generated_ids: torch.Tensor) -> torch.Tensor:
    return (generated_ids[:, -4:] - 32001).clamp(min=0).long()


def _pool_future_dino_patches(future_dino_patches: torch.Tensor, target_num_tokens: Optional[int]) -> torch.Tensor:
    if target_num_tokens is None or future_dino_patches.shape[1] == target_num_tokens:
        return future_dino_patches

    bsz, num_patches, channels = future_dino_patches.shape
    side = int(math.sqrt(num_patches))
    target_side = int(math.sqrt(target_num_tokens))
    if side * side != num_patches or target_side * target_side != target_num_tokens:
        raise ValueError("Future prompt token counts must be square grids when pooling is required.")

    future_dino_patches = future_dino_patches.transpose(1, 2).reshape(bsz, channels, side, side)
    future_dino_patches = F.adaptive_avg_pool2d(future_dino_patches, (target_side, target_side))
    return future_dino_patches.flatten(2).transpose(1, 2)


def _build_future_prompt_modules(checkpoint: dict[str, Any], hidden_dim: int, device: torch.device):
    projector = nn.Sequential(
        nn.LayerNorm(768),
        nn.Linear(768, hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, hidden_dim),
    )
    norm = nn.LayerNorm(hidden_dim)
    projector.load_state_dict(checkpoint["future_prompt_projector"])
    norm.load_state_dict(checkpoint["future_prompt_norm"])
    return projector.to(device).eval(), norm.to(device).eval()


def _load_lam(cfg: InferenceConfig, device: torch.device):
    if not cfg.lam_path:
        raise ValueError("`lam_path` is required when `use_future_prompt=True`.")
    from latent_action_model.genie.modules.lam import ControllableDINOLatentActionModel

    lam = ControllableDINOLatentActionModel(
        in_dim=3,
        model_dim=768,
        latent_dim=128,
        num_latents=16,
        patch_size=14,
        enc_blocks=12,
        dec_blocks=12,
        num_heads=12,
        dropout=0.0,
    )
    ckpt = torch.load(cfg.lam_path, map_location="cpu")["state_dict"]
    ckpt = {key.replace("lam.", ""): value for key, value in ckpt.items()}
    lam.load_state_dict(ckpt, strict=True)
    return lam.to(device).eval()


class UniVLARobotWinPolicy:
    def __init__(self, cfg: InferenceConfig):
        if not cfg.checkpoint_path:
            raise ValueError("`checkpoint_path` must point to a UniVLA HF checkpoint.")
        if not cfg.action_decoder_path:
            raise ValueError("`action_decoder_path` must point to an action decoder checkpoint.")
        if cfg.load_in_8bit and cfg.load_in_4bit:
            raise ValueError("Cannot enable both 8-bit and 4-bit loading.")
        if cfg.exec_horizon < 1 or cfg.exec_horizon > cfg.window_size:
            raise ValueError(f"`exec_horizon` must be in [1, {cfg.window_size}], got {cfg.exec_horizon}.")

        _insert_repo_path(cfg.univla_repo)
        AutoModelForVision2Seq, AutoProcessor = _register_univla_hf_classes()

        self.cfg = cfg
        self.device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
        dtype = _torch_dtype(cfg.torch_dtype)

        print(f"[*] Loading UniVLA from {cfg.checkpoint_path}")
        model_kwargs = dict(
            torch_dtype=dtype,
            load_in_8bit=cfg.load_in_8bit,
            load_in_4bit=cfg.load_in_4bit,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        if cfg.attn_implementation:
            model_kwargs["attn_implementation"] = cfg.attn_implementation
        self.vla = AutoModelForVision2Seq.from_pretrained(cfg.checkpoint_path, **model_kwargs)
        if not cfg.load_in_8bit and not cfg.load_in_4bit:
            self.vla = self.vla.to(self.device)
        self.vla.eval()
        self.processor = AutoProcessor.from_pretrained(cfg.checkpoint_path, trust_remote_code=True)

        decoder_checkpoint, decoder_state = _load_decoder_checkpoint(cfg.action_decoder_path)
        proj_key, proj_weight = _find_projection_weight(decoder_state)
        inferred_action_dim = proj_weight.shape[0] // cfg.window_size
        if proj_weight.shape[0] % cfg.window_size != 0:
            raise ValueError(
                f"Decoder projection out dim {proj_weight.shape[0]} is not divisible by window_size={cfg.window_size}."
            )
        action_dim = cfg.action_dim or inferred_action_dim
        if action_dim != inferred_action_dim:
            raise ValueError(f"Config action_dim={action_dim} does not match checkpoint-inferred dim={inferred_action_dim}.")
        self.decoder_uses_proprio = _decoder_uses_proprio(decoder_state)
        proprio_weight = _find_proprio_weight(decoder_state)
        if self.decoder_uses_proprio:
            if proj_weight.shape[1] % 2 != 0:
                raise ValueError("Proprio decoder projection input dim must be divisible by 2.")
            hidden_dim = proj_weight.shape[1] // 2
            proprio_dim = int(proprio_weight.shape[1]) if proprio_weight is not None else action_dim
        else:
            hidden_dim = proj_weight.shape[1]
            proprio_dim = None

        ActionDecoder = _make_action_decoder_classes(self.decoder_uses_proprio)
        self.action_decoder = ActionDecoder(cfg.window_size, action_dim, hidden_dim, cfg.decoder_tanh, proprio_dim)
        try:
            self.action_decoder.load_state_dict(decoder_state, strict=True)
        except RuntimeError:
            bare_state = {
                key.removeprefix("net."): value
                for key, value in decoder_state.items()
            }
            self.action_decoder.net.load_state_dict(bare_state, strict=True)
        self.action_decoder.to(self.device).eval()
        self.action_dim = action_dim

        stats = None
        stats_path = cfg.action_stats_path or os.path.join(cfg.checkpoint_path, "dataset_statistics.json")
        if stats_path and os.path.exists(stats_path):
            stats = _load_json_or_pickle(stats_path)
            print(f"[*] Loaded action stats from {stats_path}")
        elif cfg.normalization != "none":
            print("[!] No action stats found; decoder outputs will be used without unnormalization.")
        self.normalizer = ActionNormalizer(stats, cfg.normalization, cfg.unnorm_key)
        self.proprio_normalizer = ProprioNormalizer(stats)

        self.future_prompt_projector = None
        self.future_prompt_norm = None
        self.future_prompt_num_tokens = cfg.future_prompt_num_tokens
        self.lam = None
        self.image_transform_lam = transforms.ToTensor()
        self.image_camera_names = _parse_csv_names(cfg.image_camera_names) or ["head_camera"]
        if cfg.use_future_prompt:
            if "future_prompt_projector" not in decoder_checkpoint or "future_prompt_norm" not in decoder_checkpoint:
                raise ValueError(
                    "`use_future_prompt=True`, but action_decoder_path does not contain future prompt modules."
                )
            hidden = self.vla.config.text_config.hidden_size
            self.future_prompt_projector, self.future_prompt_norm = _build_future_prompt_modules(
                decoder_checkpoint, hidden, self.device
            )
            self.future_prompt_num_tokens = decoder_checkpoint.get("future_prompt_num_tokens", self.future_prompt_num_tokens)
            self.lam = _load_lam(cfg, self.device)

        self.prev_hist_actions: list[str] = []
        self._qpos_policy_step = 0
        self._validate_control_mode()
        print(
            f"[*] UniVLA RobotTwin policy ready: action_dim={self.action_dim}, "
            f"action_type={self.cfg.action_type}, norm={self.normalizer.mode}, "
            f"proprio_decoder={self.decoder_uses_proprio}"
        )

    def _validate_control_mode(self) -> None:
        if self.cfg.action_type not in {"qpos", "ee"}:
            raise ValueError("`action_type` must be `qpos` or `ee`.")
        if self.cfg.action_type == "qpos":
            if self.cfg.left_arm_dim is not None and self.cfg.right_arm_dim is not None:
                expected = int(self.cfg.left_arm_dim) + int(self.cfg.right_arm_dim) + 2
                if self.action_dim != expected:
                    raise ValueError(
                        f"qpos mode expects action_dim={expected} for this embodiment, "
                        f"but decoder outputs {self.action_dim}. Fine-tune a RobotTwin qpos decoder or use action_type=ee."
                    )
            return
        if self.action_dim not in {7, 16}:
            raise ValueError("ee mode supports either 7D single-arm delta actions or 16D dual-arm absolute ee actions.")
        if self.cfg.controlled_arm not in {"left", "right", "both"}:
            raise ValueError("`controlled_arm` must be left, right, or both.")

    def reset(self) -> None:
        self.prev_hist_actions = []
        self._qpos_policy_step = 0

    def _build_prompt(self, instruction: str) -> str:
        instruction = instruction.lower()
        history = "".join(self.prev_hist_actions[-max(0, self.cfg.history_len):])
        if history:
            return f"In: What action should the robot take to {instruction}? History action {history}\nOut:"
        return f"In: What action should the robot take to {instruction}?\nOut:"

    def _update_history(self, generated_ids: torch.Tensor) -> None:
        pieces = []
        for token_id in generated_ids[0].detach().cpu().tolist():
            idx = int(token_id) - 32001
            if idx >= 0:
                pieces.append(f"<ACT_{idx}>")
        if pieces:
            self.prev_hist_actions.append("".join(pieces))

    def _predict_future_visual_embed(self, image: Image.Image, generated_ids: torch.Tensor) -> torch.Tensor:
        assert self.lam is not None
        assert self.future_prompt_projector is not None
        assert self.future_prompt_norm is not None
        current_frame = self.image_transform_lam(image).unsqueeze(0).to(self.device)
        latent_action_indices = _generated_ids_to_latent_indices(generated_ids).to(self.device)

        with torch.no_grad():
            if self.cfg.future_uncontrol_strategy == "zero":
                latent_action_indices_uncontrol = None
            elif self.cfg.future_uncontrol_strategy == "current":
                video = torch.stack([current_frame[0], current_frame[0]], dim=0).unsqueeze(0)
                latent_action_indices_uncontrol = self.lam.vq_encode(video)["indices_uncontrol"].squeeze(0)
            else:
                raise ValueError(f"Unsupported future_uncontrol_strategy: {self.cfg.future_uncontrol_strategy}")

            future_dino_patches = self.lam.decode_future_patches_from_current(
                current_frame,
                latent_action_indices,
                latent_action_indices_uncontrol,
            ).squeeze(1)
            future_dino_patches = _pool_future_dino_patches(future_dino_patches, self.future_prompt_num_tokens)
            projector_dtype = next(self.future_prompt_projector.parameters()).dtype
            future_dino_patches = future_dino_patches.to(self.device, dtype=projector_dtype)
            return self.future_prompt_norm(self.future_prompt_projector(future_dino_patches))

    def _image_from_obs(self, observation: dict[str, Any]) -> Image.Image:
        images = []
        for camera_name in self.image_camera_names:
            rgb = observation["observation"][camera_name]["rgb"]
            images.append(Image.fromarray(rgb.astype(np.uint8)).convert("RGB"))
        image = _compose_camera_images(images)
        if self.cfg.center_crop:
            image = _crop_center(image)
        return image

    def _proprio_from_obs(self, observation: dict[str, Any]) -> Optional[torch.Tensor]:
        if not self.decoder_uses_proprio:
            return None
        if "joint_action" not in observation or "vector" not in observation["joint_action"]:
            raise ValueError("This UniVLA action decoder expects RoboTwin `joint_action/vector` proprio.")
        proprio = self.proprio_normalizer(observation["joint_action"]["vector"])
        return torch.from_numpy(proprio).unsqueeze(0).to(self.device, dtype=torch.float32)

    def _decode_actions(self, image: Image.Image, instruction: str, observation: dict[str, Any]) -> np.ndarray:
        prompt = self._build_prompt(instruction)
        inputs = self.processor(prompt, image).to(self.device, dtype=_torch_dtype(self.cfg.torch_dtype))
        proprio = self._proprio_from_obs(observation)
        with torch.inference_mode():
            latent_action, visual_embed, generated_ids = self.vla.predict_latent_action(
                **inputs,
                unnorm_key=self.cfg.unnorm_key,
                do_sample=self.cfg.sample_latent_action,
                temperature=self.cfg.temperature,
                top_p=self.cfg.top_p,
            )
            if self.cfg.use_future_prompt:
                future_visual_embed = self._predict_future_visual_embed(image, generated_ids)
                visual_embed = torch.cat(
                    [visual_embed, future_visual_embed.to(device=visual_embed.device, dtype=visual_embed.dtype)],
                    dim=1,
                )
            pred = self.action_decoder(latent_action, visual_embed, proprio)[0]
        self._update_history(generated_ids)
        actions = pred.detach().float().cpu().numpy()
        return self.normalizer(actions)

    def _single_arm_delta_to_ee_action(self, action: np.ndarray, observation: dict[str, Any]) -> np.ndarray:
        if "endpose" not in observation or not observation["endpose"]:
            raise ValueError("RoboTwin observation must include endpose data for 7D ee mode.")
        left_pose = np.asarray(observation["endpose"]["left_endpose"], dtype=np.float32)
        right_pose = np.asarray(observation["endpose"]["right_endpose"], dtype=np.float32)
        left_gripper = float(observation["endpose"].get("left_gripper", 1.0))
        right_gripper = float(observation["endpose"].get("right_gripper", 1.0))

        delta_pos = action[:3] * float(self.cfg.delta_position_scale)
        delta_rot = action[3:6] * float(self.cfg.delta_rotation_scale)
        gripper = 1.0 if float(action[6]) >= float(self.cfg.gripper_threshold) else 0.0

        def apply_delta(pose: np.ndarray) -> np.ndarray:
            target_pos = pose[:3] + delta_pos
            target_quat = _normalize_quat(_quat_mul(_axis_angle_to_quat(delta_rot), pose[3:7]))
            return np.concatenate([target_pos, target_quat]).astype(np.float32)

        if self.cfg.controlled_arm in {"left", "both"}:
            left_pose = apply_delta(left_pose)
            left_gripper = gripper
        if self.cfg.controlled_arm in {"right", "both"}:
            right_pose = apply_delta(right_pose)
            right_gripper = gripper

        return np.concatenate([left_pose, [left_gripper], right_pose, [right_gripper]]).astype(np.float32)

    def _postprocess_for_robotwin(self, actions: np.ndarray, observation: dict[str, Any]) -> np.ndarray:
        if self.cfg.action_type == "qpos":
            self._qpos_policy_step += 1
            actions = actions.astype(np.float32).copy()
            if self.cfg.left_arm_dim is not None and self.cfg.right_arm_dim is not None:
                expected = int(self.cfg.left_arm_dim) + int(self.cfg.right_arm_dim) + 2
                if actions.shape[-1] != expected:
                    raise ValueError(f"Expected qpos action dim {expected}, got {actions.shape[-1]}.")

            if self.cfg.left_arm_dim is not None and self.cfg.right_arm_dim is not None:
                left_gripper_idx = int(self.cfg.left_arm_dim)
                right_gripper_idx = int(self.cfg.left_arm_dim) + 1 + int(self.cfg.right_arm_dim)
            else:
                arm_dim = (actions.shape[-1] - 2) // 2
                left_gripper_idx = arm_dim
                right_gripper_idx = arm_dim + 1 + arm_dim

            exec_horizon = min(int(self.cfg.exec_horizon), actions.shape[0])
            raw_left_full = actions[:, left_gripper_idx].copy()
            raw_right_full = actions[:, right_gripper_idx].copy()
            raw_left = raw_left_full[:exec_horizon]
            raw_right = raw_right_full[:exec_horizon]
            current = observation.get("joint_action", {})
            cur_left = current.get("left_gripper", float("nan"))
            cur_right = current.get("right_gripper", float("nan"))
            close_delay_steps = max(0, int(self.cfg.qpos_gripper_close_delay_steps))
            if close_delay_steps > 0:
                actions[:exec_horizon, left_gripper_idx] = _delay_gripper_close(
                    raw_left, cur_left, close_delay_steps
                )
                actions[:exec_horizon, right_gripper_idx] = _delay_gripper_close(
                    raw_right, cur_right, close_delay_steps
                )
            left_move, right_move = float("nan"), float("nan")
            if "vector" in current:
                qpos = np.asarray(current["vector"], dtype=np.float32)
                if qpos.shape[-1] == actions.shape[-1]:
                    left_move = float(np.linalg.norm(actions[0, :left_gripper_idx] - qpos[:left_gripper_idx]))
                    right_move = float(
                        np.linalg.norm(
                            actions[0, left_gripper_idx + 1:right_gripper_idx]
                            - qpos[left_gripper_idx + 1:right_gripper_idx]
                        )
                    )
            if self.cfg.qpos_binarize_gripper:
                threshold = float(self.cfg.gripper_threshold)
                actions[:, left_gripper_idx] = np.where(actions[:, left_gripper_idx] >= threshold, 1.0, 0.0)
                actions[:, right_gripper_idx] = np.where(actions[:, right_gripper_idx] >= threshold, 1.0, 0.0)

            promoted_close = "none"
            if self.cfg.qpos_promote_future_close:
                future_threshold = float(self.cfg.qpos_future_close_threshold)
                left_full_min = float(raw_left_full.min())
                right_full_min = float(raw_right_full.min())
                if left_full_min <= future_threshold and right_full_min <= future_threshold:
                    if left_full_min <= right_full_min:
                        actions[:exec_horizon, left_gripper_idx] = 0.0
                        promoted_close = "left"
                    else:
                        actions[:exec_horizon, right_gripper_idx] = 0.0
                        promoted_close = "right"
                elif left_full_min <= future_threshold:
                    actions[:exec_horizon, left_gripper_idx] = 0.0
                    promoted_close = "left"
                elif right_full_min <= future_threshold:
                    actions[:exec_horizon, right_gripper_idx] = 0.0
                    promoted_close = "right"

            forced_close = "none"
            if self.cfg.qpos_force_close_on_stall and self._qpos_policy_step >= int(self.cfg.qpos_force_close_min_chunks):
                stall_threshold = float(self.cfg.qpos_stall_move_threshold)
                gripper_signal_threshold = float(self.cfg.qpos_force_close_gripper_threshold)
                left_candidate = (
                    np.isfinite(left_move)
                    and left_move <= stall_threshold
                    and float(raw_left_full.min()) <= gripper_signal_threshold
                )
                right_candidate = (
                    np.isfinite(right_move)
                    and right_move <= stall_threshold
                    and float(raw_right_full.min()) <= gripper_signal_threshold
                )
                if left_candidate and right_candidate:
                    if float(raw_left_full.min()) <= float(raw_right_full.min()):
                        actions[:, left_gripper_idx] = 0.0
                        forced_close = "left"
                    else:
                        actions[:, right_gripper_idx] = 0.0
                        forced_close = "right"
                elif left_candidate:
                    actions[:, left_gripper_idx] = 0.0
                    forced_close = "left"
                elif right_candidate:
                    actions[:, right_gripper_idx] = 0.0
                    forced_close = "right"

            return_actions = actions[:exec_horizon].astype(np.float32)
            split_close_count = 0
            if self.cfg.qpos_split_gripper_close:
                return_actions, split_close_count = _split_gripper_close_actions(
                    return_actions,
                    left_gripper_idx,
                    right_gripper_idx,
                    cur_left,
                    cur_right,
                    float(self.cfg.qpos_split_gripper_close_threshold),
                    float(self.cfg.qpos_split_gripper_open_threshold),
                    int(self.cfg.qpos_split_gripper_close_max_per_chunk),
                )

            if self.cfg.debug_gripper or self.cfg.debug_qpos:
                left_xyz, right_xyz = None, None
                if "endpose" in observation and observation["endpose"]:
                    left_xyz = np.asarray(observation["endpose"].get("left_endpose", [])[:3], dtype=np.float32)
                    right_xyz = np.asarray(observation["endpose"].get("right_endpose", [])[:3], dtype=np.float32)
                left_xyz_str = "nan,nan,nan" if left_xyz is None or left_xyz.shape[0] != 3 else ",".join(
                    f"{v:.3f}" for v in left_xyz
                )
                right_xyz_str = "nan,nan,nan" if right_xyz is None or right_xyz.shape[0] != 3 else ",".join(
                    f"{v:.3f}" for v in right_xyz
                )
                active_arm = "left" if left_move >= right_move else "right"
                print(
                    "[UniVLA gripper] "
                    f"chunk={self._qpos_policy_step} "
                    f"cur=({float(cur_left):.3f},{float(cur_right):.3f}) "
                    f"raw_first=({raw_left[0]:.3f},{raw_right[0]:.3f}) "
                    f"raw_exec_minmax=({raw_left.min():.3f}-{raw_left.max():.3f},"
                    f"{raw_right.min():.3f}-{raw_right.max():.3f}) "
                    f"raw_full_min=({raw_left_full.min():.3f},{raw_right_full.min():.3f}) "
                    f"cmd_first=({actions[0, left_gripper_idx]:.3f},{actions[0, right_gripper_idx]:.3f}) "
                    f"cmd_exec_min=({return_actions[:, left_gripper_idx].min():.3f},"
                    f"{return_actions[:, right_gripper_idx].min():.3f}) "
                    f"move_norm=({left_move:.3f},{right_move:.3f}) "
                    f"active={active_arm} "
                    f"ee_xyz=({left_xyz_str};{right_xyz_str}) "
                    f"mode=raw "
                    f"close_delay={close_delay_steps} "
                    f"split_close={split_close_count} "
                    f"return_steps={len(return_actions)} "
                    f"promoted_close={promoted_close} "
                    f"forced_close={forced_close}",
                    flush=True,
                )
            return return_actions

        if actions.shape[-1] == 16:
            return actions.astype(np.float32)
        return np.stack([self._single_arm_delta_to_ee_action(action, observation) for action in actions], axis=0)

    def get_action(self, observation: dict[str, Any]) -> np.ndarray:
        instruction = observation.get("language") or observation.get("instruction")
        if instruction is None:
            raise ValueError("Observation must include `language`; RoboTwin eval() should set it from TASK_ENV.")
        image = self._image_from_obs(observation)
        actions = self._decode_actions(image, str(instruction), observation)
        return self._postprocess_for_robotwin(actions, observation)


def encode_obs(observation: dict[str, Any]) -> dict[str, Any]:
    return observation


def _save_live_frame(
    model: UniVLARobotWinPolicy,
    observation: dict[str, Any],
    step_idx: Optional[int] = None,
) -> None:
    if not model.cfg.live_frame_dir:
        return
    camera_obs = observation.get("observation", {}).get(model.cfg.live_frame_camera)
    if not camera_obs or "rgb" not in camera_obs:
        return
    live_dir = Path(model.cfg.live_frame_dir).expanduser()
    live_dir.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(camera_obs["rgb"].astype(np.uint8)).convert("RGB")
    latest_path = live_dir / model.cfg.live_frame_name
    tmp_path = live_dir / f".{model.cfg.live_frame_name}.tmp.jpg"
    image.save(tmp_path, format="JPEG", quality=90)
    tmp_path.replace(latest_path)


def get_model(usr_args: dict[str, Any]) -> UniVLARobotWinPolicy:
    cfg_keys = InferenceConfig.__dataclass_fields__.keys()
    kwargs = {key: usr_args.get(key) for key in cfg_keys if key in usr_args}
    kwargs["left_arm_dim"] = usr_args.get("left_arm_dim")
    kwargs["right_arm_dim"] = usr_args.get("right_arm_dim")
    cfg = InferenceConfig(**kwargs)
    return UniVLARobotWinPolicy(cfg)


def eval(TASK_ENV, model: UniVLARobotWinPolicy, observation: dict[str, Any]):
    observation = encode_obs(observation)
    observation["language"] = TASK_ENV.get_instruction()
    _save_live_frame(model, observation, int(getattr(TASK_ENV, "take_action_cnt", 0)))
    actions = model.get_action(observation)
    for action in actions:
        TASK_ENV.take_action(action.tolist(), action_type=model.cfg.action_type)
        if getattr(TASK_ENV, "eval_success", False):
            break
        observation = TASK_ENV.get_obs()
        observation["language"] = TASK_ENV.get_instruction()
        _save_live_frame(model, observation, int(getattr(TASK_ENV, "take_action_cnt", 0)))
    return observation


def reset_model(model: Optional[UniVLARobotWinPolicy] = None) -> None:
    if model is not None:
        model.reset()
