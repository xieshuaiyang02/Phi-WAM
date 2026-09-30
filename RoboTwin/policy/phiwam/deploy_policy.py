import json
import math
import os
import pickle
import sys
import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torchvision import transforms


def _insert_repo_path(path: Optional[str]) -> None:
    if path is None:
        return
    path = str(Path(path).expanduser().resolve())
    if path not in sys.path:
        sys.path.insert(0, path)


_insert_repo_path(os.environ.get("UNIVLA_REPO"))


DECODER_ARCH_LEGACY_CONCAT = "legacy_concat"
DECODER_ARCH_TYPED_DUAL_POOL_GATED = "typed_dual_pool_gated_v1"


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

    # None means: infer from action-decoder checkpoint metadata.  Explicit False
    # remains available for the no-future ablation.
    use_future_prompt: Optional[bool] = None
    future_prompt_num_tokens: Optional[int] = None
    future_uncontrol_strategy: str = "zero"

    action_type: str = "qpos"
    gripper_bce: bool = False
    gripper_bce_threshold: float = 0.5
    debug_gripper: bool = False
    debug_qpos: bool = False

    left_arm_dim: Optional[int] = None
    right_arm_dim: Optional[int] = None

    image_camera_names: str = "head_camera,left_camera,right_camera"
    lam_camera_name: Optional[str] = None
    multi_image: Optional[bool] = None
    live_frame_dir: Optional[str] = None
    live_frame_camera: str = "head_camera"
    live_frame_name: str = "latest.jpg"
    live_future_image_path: Optional[str] = None
    live_future_image_interval: int = 1


def _torch_dtype(name: str) -> torch.dtype:
    name = str(name).lower()
    if name in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if name in {"fp16", "float16", "half"}:
        return torch.float16
    if name in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"Unsupported torch dtype: {name}")


def _resolve_attn_implementation(name: Optional[str]) -> Optional[str]:
    if not name:
        return None
    if str(name).lower() == "flash_attention_2" and importlib.util.find_spec("flash_attn") is None:
        print("[WARN] flash_attention_2 requested but flash_attn is not installed; falling back to sdpa.")
        return "sdpa"
    return name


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


def _find_projection_weight(
    state_dict: dict[str, torch.Tensor],
    window_size: Optional[int] = None,
    action_dim: Optional[int] = None,
) -> tuple[str, torch.Tensor]:
    preferred_keys = ("net.proj.0.weight", "proj.0.weight")
    candidates: list[tuple[str, torch.Tensor]] = []

    for preferred in preferred_keys:
        value = state_dict.get(preferred)
        if getattr(value, "ndim", 0) == 2:
            candidates.append((preferred, value))

    for key, value in state_dict.items():
        if not key.endswith("proj.0.weight") or getattr(value, "ndim", 0) != 2:
            continue
        if key in preferred_keys:
            continue
        if any(blocked in key for blocked in ("latent_action_pool.", "visual_pool.", "proprio_proj.")):
            continue
        candidates.append((key, value))

    def is_compatible(item: tuple[str, torch.Tensor]) -> bool:
        _, value = item
        if window_size is not None and value.shape[0] % int(window_size) != 0:
            return False
        if action_dim is not None and window_size is not None and value.shape[0] != int(action_dim) * int(window_size):
            return False
        return True

    compatible = [item for item in candidates if is_compatible(item)]
    if compatible:
        return compatible[0]

    shapes = ", ".join(
        f"{key}: {tuple(value.shape)}"
        for key, value in state_dict.items()
        if key.endswith("proj.0.weight") and getattr(value, "ndim", 0) == 2
    )
    raise ValueError(
        "Could not infer decoder output projection weight. "
        f"Expected final `net.proj.0.weight`/`proj.0.weight`; candidates: {shapes or 'none'}"
    )


def _decoder_uses_proprio(state_dict: dict[str, torch.Tensor]) -> bool:
    return any("proprio_proj.0.weight" in key for key in state_dict)


def _find_proprio_weight(state_dict: dict[str, torch.Tensor]) -> Optional[torch.Tensor]:
    for key, value in state_dict.items():
        if key.endswith("proprio_proj.0.weight") and getattr(value, "ndim", 0) == 2:
            return value
    return None


def _normalize_decoder_key(key: str) -> str:
    return key.replace("attn_pool", "latent_action_pool")


def _make_action_decoder_classes(
    use_proprio: bool,
    visual_dim: int,
    decoder_arch: str = DECODER_ARCH_LEGACY_CONCAT,
    future_gate_init_bias: float = -1.0,
):
    from prismatic.models.policy.transformer_utils import MAPBlock

    if decoder_arch not in {DECODER_ARCH_LEGACY_CONCAT, DECODER_ARCH_TYPED_DUAL_POOL_GATED}:
        raise ValueError(f"Unsupported action decoder architecture: {decoder_arch}")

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
            self.decoder_arch = decoder_arch
            self.last_future_gate_stats = None
            self.last_future_attention = None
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
            else:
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
            future_visual_embed: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            self.last_future_gate_stats = None
            self.last_future_attention = None
            latent_action_tokens = latent_action_tokens[:, -4:]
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
                    # MAPBlock discards its softmax weights. Recompute the exact
                    # learned-query -> future-patch distribution for visualization;
                    # this does not alter the decoder output or checkpoint format.
                    with torch.no_grad():
                        future_tokens = self.future_visual_pool.projection(future_visual_embed)
                        query_seed = self.future_visual_pool.latents.unsqueeze(0).expand(
                            future_tokens.shape[0], -1, -1
                        )
                        attention_module = self.future_visual_pool.attn
                        batch_size, num_patches, embed_dim = future_tokens.shape
                        num_queries = query_seed.shape[1]
                        num_heads = attention_module.n_heads
                        head_dim = embed_dim // num_heads
                        query = attention_module.q(query_seed).reshape(
                            batch_size, num_queries, num_heads, head_dim
                        ).permute(0, 2, 1, 3)
                        key_value = attention_module.kv(future_tokens).reshape(
                            batch_size, num_patches, 2, num_heads, head_dim
                        ).permute(2, 0, 3, 1, 4)
                        key, _ = key_value.unbind(0)
                        attention = (
                            query @ (key.transpose(-2, -1) * attention_module.scale)
                        ).softmax(dim=-1)
                        self.last_future_attention = attention.mean(dim=(1, 2)).detach().float().cpu()
                    future_visual_embed = self.future_visual_pool(future_visual_embed)
                    future_update = self.future_proj(future_visual_embed)
                    future_gate = torch.sigmoid(
                        self.future_gate(torch.cat([visual_embed, future_visual_embed], dim=-1))
                    )
                    future_gate_stats = future_gate.detach().float()
                    gated_future_update = future_gate * future_update
                    current_norm = torch.linalg.vector_norm(visual_embed.detach().float())
                    gated_future_norm = torch.linalg.vector_norm(gated_future_update.detach().float())
                    self.last_future_gate_stats = {
                        "mean": float(future_gate_stats.mean().cpu().item()),
                        "min": float(future_gate_stats.min().cpu().item()),
                        "max": float(future_gate_stats.max().cpu().item()),
                        "active_gt_0_5": float((future_gate_stats > 0.5).float().mean().cpu().item()),
                        "future_to_current_norm": float(
                            (gated_future_norm / current_norm.clamp_min(1e-8)).cpu().item()
                        ),
                    }
                    visual_embed = self.fusion_norm(visual_embed + gated_future_update)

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
            future_visual_embed: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            pred = self.net(
                latent_actions.to(torch.float),
                visual_embed.to(torch.float),
                proprio,
                future_visual_embed=future_visual_embed,
            )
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


def _sigmoid_np(value: np.ndarray) -> np.ndarray:
    value = np.clip(value, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-value))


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


def _draw_status_badge(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, fill: tuple[int, int, int]) -> None:
    bbox = draw.textbbox((x, y), text)
    padding_x, padding_y = 5, 3
    draw.rectangle(
        (
            bbox[0] - padding_x,
            bbox[1] - padding_y,
            bbox[2] + padding_x,
            bbox[3] + padding_y,
        ),
        fill=fill,
    )
    draw.text((x, y), text, fill=(255, 255, 255))


def _dino_patches_to_pca_image(future_dino_patches: torch.Tensor, output_size: tuple[int, int]) -> Image.Image:
    patches = future_dino_patches.detach().float().cpu()
    if patches.dim() == 3:
        patches = patches[0]
    elif patches.dim() == 4:
        patches = patches[0, 0]
    if patches.dim() != 2:
        raise ValueError("Expected future DINO patches with shape (N, C), (B, N, C), or (B, T, N, C).")

    num_patches = patches.shape[0]
    side = int(math.sqrt(num_patches))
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
    return Image.fromarray(rgb).resize(output_size, Image.BICUBIC)


def _dino_patch_delta_to_heatmap(
    future_dino_patches: torch.Tensor,
    baseline_dino_patches: torch.Tensor,
    output_size: tuple[int, int],
) -> Image.Image:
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
    side = int(math.sqrt(num_patches))
    if side * side != num_patches:
        raise ValueError("Future DINO patch count must be a square grid for visualization.")

    delta = torch.linalg.vector_norm(patches - baseline, dim=-1).numpy()
    lo, hi = np.percentile(delta, [1, 99])
    if hi - lo < 1e-6:
        heat = np.zeros_like(delta)
    else:
        heat = np.clip((delta - lo) / (hi - lo), 0, 1)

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
    return Image.fromarray(rgb).resize(output_size, Image.BICUBIC)


def _future_attention_to_heatmap(
    future_attention: torch.Tensor,
    output_size: tuple[int, int],
) -> tuple[Image.Image, float, float]:
    attention = future_attention.detach().float().cpu()
    if attention.dim() == 2:
        attention = attention[0]
    if attention.dim() != 1:
        raise ValueError("Expected future attention with shape (N,) or (B, N).")

    num_patches = attention.numel()
    side = int(math.sqrt(num_patches))
    if side * side != num_patches:
        raise ValueError("Future attention patch count must be a square grid for visualization.")

    probabilities = attention.clamp_min(0)
    probabilities = probabilities / probabilities.sum().clamp_min(1e-12)
    entropy = float(
        (-(probabilities * probabilities.clamp_min(1e-12).log()).sum() / math.log(num_patches))
        .cpu()
        .item()
    )
    peak = float(probabilities.max().cpu().item())

    values = probabilities.numpy()
    lo, hi = np.percentile(values, [1, 99])
    if hi - lo < 1e-12:
        heat = np.zeros_like(values)
    else:
        heat = np.clip((values - lo) / (hi - lo), 0, 1)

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
    heatmap = Image.fromarray(rgb).resize(output_size, Image.BICUBIC)
    return heatmap, entropy, peak


def _save_live_future_dino_image(
    image: Image.Image,
    future_dino_patches: Optional[torch.Tensor],
    baseline_dino_patches: Optional[torch.Tensor],
    latent_action_indices: Optional[torch.Tensor],
    future_attention: Optional[torch.Tensor],
    live_future_image_path: Optional[str],
    step: int,
    instruction: str,
    future_prompt_used: bool,
    future_prompt_detail: Optional[str] = None,
    eval_episode_current: Optional[int] = None,
    eval_episode_total: Optional[int] = None,
) -> None:
    if (
        not live_future_image_path
        or future_dino_patches is None
        or baseline_dino_patches is None
        or latent_action_indices is None
    ):
        return

    live_path = Path(live_future_image_path).expanduser()
    live_path.parent.mkdir(parents=True, exist_ok=True)

    current_frame = image.convert("RGB")
    future_frame = _dino_patches_to_pca_image(future_dino_patches, current_frame.size)
    delta_frame = _dino_patch_delta_to_heatmap(
        future_dino_patches,
        baseline_dino_patches,
        current_frame.size,
    )
    attention_frame = None
    attention_entropy = None
    attention_peak = None
    if future_attention is not None:
        attention_heatmap, attention_entropy, attention_peak = _future_attention_to_heatmap(
            future_attention,
            current_frame.size,
        )
        attention_frame = Image.blend(future_frame, attention_heatmap, 0.60)

    header_height = 96
    num_panels = 4 if attention_frame is not None else 3
    canvas = Image.new(
        "RGB",
        (current_frame.width * num_panels, current_frame.height + header_height),
        (0, 0, 0),
    )
    canvas.paste(current_frame, (0, header_height))
    canvas.paste(future_frame, (current_frame.width, header_height))
    canvas.paste(delta_frame, (current_frame.width * 2, header_height))
    if attention_frame is not None:
        canvas.paste(attention_frame, (current_frame.width * 3, header_height))

    draw = ImageDraw.Draw(canvas)
    label = f"step {step} | {instruction[:90]}"
    latent_ids = latent_action_indices.detach().cpu().reshape(-1).tolist()
    draw.text((6, 6), label, fill=(255, 255, 255))
    if eval_episode_current is not None and eval_episode_total is not None:
        episode_label = f"EVAL {eval_episode_current}/{eval_episode_total}"
        episode_bbox = draw.textbbox((0, 0), episode_label)
        episode_x = canvas.width - (episode_bbox[2] - episode_bbox[0]) - 12
        _draw_status_badge(draw, episode_x, 6, episode_label, (45, 90, 170))
    status = "FUTURE USED BY ACTION DECODER" if future_prompt_used else "FUTURE NOT USED"
    if future_prompt_detail:
        status = f"{status} | {future_prompt_detail}"
    fill = (20, 125, 55) if future_prompt_used else (145, 35, 35)
    _draw_status_badge(draw, 6, 30, status, fill)
    draw.text((6, 58), f"VLM task latent ids: {latent_ids}", fill=(255, 255, 255))
    draw.text((6, 80), "current observation", fill=(255, 255, 255))
    draw.text(
        (current_frame.width + 6, 80),
        "VLM-action-conditioned future DINO | PCA",
        fill=(255, 255, 255),
    )
    draw.text(
        (current_frame.width * 2 + 6, 80),
        "latent-action effect | future minus code-0",
        fill=(255, 255, 255),
    )
    if attention_frame is not None:
        draw.text(
            (current_frame.width * 3 + 6, 80),
            f"decoder future attention | H={attention_entropy:.2f} peak={attention_peak:.3f}",
            fill=(255, 255, 255),
        )

    image_format = "JPEG" if live_path.suffix.lower() in {".jpg", ".jpeg"} else "PNG"
    tmp_path = live_path.with_name(f".{live_path.name}.tmp")
    canvas.save(tmp_path, format=image_format)
    tmp_path.replace(live_path)




def _format_future_prompt_detail(action_decoder: nn.Module, decoder_arch: str) -> str:
    arch_label = "typed_gate" if decoder_arch == DECODER_ARCH_TYPED_DUAL_POOL_GATED else decoder_arch
    decoder_head = getattr(action_decoder, "net", None)
    gate_stats = getattr(decoder_head, "last_future_gate_stats", None)
    if gate_stats is None:
        return f"{arch_label} gate=N/A"
    return (
        f"{arch_label} gate m={gate_stats['mean']:.2f} "
        f"M={gate_stats['max']:.2f} >.5={gate_stats['active_gt_0_5'] * 100:.0f}% "
        f"f/c={gate_stats['future_to_current_norm']:.2f}"
    )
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
        attn_implementation = _resolve_attn_implementation(cfg.attn_implementation)
        if attn_implementation:
            model_kwargs["attn_implementation"] = attn_implementation
        self.vla = AutoModelForVision2Seq.from_pretrained(cfg.checkpoint_path, **model_kwargs)
        if not cfg.load_in_8bit and not cfg.load_in_4bit:
            self.vla = self.vla.to(self.device)
        self.vla.eval()
        self.processor = AutoProcessor.from_pretrained(cfg.checkpoint_path, trust_remote_code=True)
        self.image_camera_names = _parse_csv_names(cfg.image_camera_names) or ["head_camera"]

        decoder_checkpoint, decoder_state = _load_decoder_checkpoint(cfg.action_decoder_path)
        checkpoint_uses_future = bool(
            decoder_checkpoint.get(
                "use_future_prompt",
                "future_prompt_projector" in decoder_checkpoint and "future_prompt_norm" in decoder_checkpoint,
            )
        )
        if cfg.use_future_prompt is None:
            cfg.use_future_prompt = checkpoint_uses_future
        elif cfg.use_future_prompt and not checkpoint_uses_future:
            raise ValueError(
                "Evaluation requested future prompting, but the action-decoder checkpoint was not trained with it."
            )
        elif checkpoint_uses_future and not cfg.use_future_prompt:
            print("[WARN] Future prompting was trained but explicitly disabled for this evaluation ablation.")

        training_to_eval_camera = {
            "cam_high": "head_camera",
            "cam_left_wrist": "left_camera",
            "cam_right_wrist": "right_camera",
        }
        checkpoint_camera_names = decoder_checkpoint.get("camera_names")
        if checkpoint_camera_names:
            expected_eval_cameras = [
                training_to_eval_camera.get(str(name), str(name)) for name in checkpoint_camera_names
            ]
            if expected_eval_cameras != self.image_camera_names:
                raise ValueError(
                    "Evaluation camera order must match training. "
                    f"Checkpoint expects {expected_eval_cameras}, got {self.image_camera_names}."
                )

        self.decoder_arch = str(decoder_checkpoint.get("decoder_arch", DECODER_ARCH_LEGACY_CONCAT))
        if self.decoder_arch not in {DECODER_ARCH_LEGACY_CONCAT, DECODER_ARCH_TYPED_DUAL_POOL_GATED}:
            raise ValueError(f"Unsupported action decoder architecture in checkpoint: {self.decoder_arch}")
        checkpoint_lam_camera_name = decoder_checkpoint.get("lam_camera_name")
        self.lam_camera_name = cfg.lam_camera_name or checkpoint_lam_camera_name
        if self.lam_camera_name is not None:
            checkpoint_camera_name = str(self.lam_camera_name)
            self.lam_camera_name = training_to_eval_camera.get(checkpoint_camera_name, checkpoint_camera_name)
            if self.lam_camera_name not in self.image_camera_names:
                raise ValueError(
                    f"lam_camera_name `{checkpoint_camera_name}` maps to `{self.lam_camera_name}`, "
                    f"which is not in image_camera_names={self.image_camera_names}."
                )
            if checkpoint_camera_name != self.lam_camera_name:
                print(
                    f"[*] Mapped training LAM camera `{checkpoint_camera_name}` to "
                    f"evaluation camera `{self.lam_camera_name}`."
                )
        proj_key, proj_weight = _find_projection_weight(decoder_state, cfg.window_size, cfg.action_dim)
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

        visual_dim = self.vla.config.text_config.hidden_size
        checkpoint_multi_image = decoder_checkpoint.get("multi_image")
        self.multi_image = bool(checkpoint_multi_image) if cfg.multi_image is None else bool(cfg.multi_image)
        if self.multi_image:
            self.num_cameras = int(decoder_checkpoint.get("num_cameras", len(self.image_camera_names)))
            if len(self.image_camera_names) != self.num_cameras:
                raise ValueError(
                    f"This checkpoint expects {self.num_cameras} camera views, but image_camera_names has "
                    f"{len(self.image_camera_names)}: {self.image_camera_names}"
                )
            camera_embedding = decoder_checkpoint.get("camera_embedding")
            if camera_embedding is None:
                print("[WARN] Multi-image checkpoint has no camera_embedding; using zero camera embeddings.")
                camera_embedding = torch.zeros(1, self.num_cameras, 1, visual_dim)
            else:
                camera_embedding = torch.as_tensor(camera_embedding).detach().float()
                if camera_embedding.ndim == 3:
                    camera_embedding = camera_embedding.unsqueeze(0)
            expected_camera_embedding_shape = (1, self.num_cameras, 1, visual_dim)
            if tuple(camera_embedding.shape) != expected_camera_embedding_shape:
                raise ValueError(
                    f"camera_embedding shape {tuple(camera_embedding.shape)} does not match "
                    f"expected {expected_camera_embedding_shape}."
                )
            self.camera_embedding = camera_embedding.to(self.device, dtype=dtype)
        else:
            self.num_cameras = 1
            self.camera_embedding = None

        ActionDecoder = _make_action_decoder_classes(
            self.decoder_uses_proprio,
            visual_dim,
            self.decoder_arch,
            float(decoder_checkpoint.get("future_gate_init_bias", -1.0)),
        )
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
        self.gripper_indices = [int(index) for index in decoder_checkpoint.get("gripper_indices", [])]
        self.gripper_bce = bool(cfg.gripper_bce or decoder_checkpoint.get("gripper_bce_loss", False))
        self.gripper_bce_threshold = float(cfg.gripper_bce_threshold)
        if self.gripper_bce and not cfg.gripper_bce:
            self.gripper_bce_threshold = float(
                decoder_checkpoint.get("gripper_bce_threshold", self.gripper_bce_threshold)
            )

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
        self.resize_img_lam = transforms.Resize((224, 224))
        self.image_transform_lam = transforms.ToTensor()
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
        self._policy_decode_step = 0
        self._qpos_policy_step = 0
        self._last_observed_qpos: Optional[np.ndarray] = None
        self._validate_control_mode()
        print(
            f"[*] UniVLA RobotTwin policy ready: action_dim={self.action_dim}, "
            f"action_type={self.cfg.action_type}, norm={self.normalizer.mode}, "
            f"decoder_arch={self.decoder_arch}, "
            f"proprio_decoder={self.decoder_uses_proprio}, "
            f"gripper_bce={self.gripper_bce}, "
            f"multi_image={self.multi_image}, "
            f"num_cameras={self.num_cameras}, "
            f"lam_camera={self.lam_camera_name or 'legacy_composed'}"
        )

    def _validate_control_mode(self) -> None:
        if self.cfg.action_type not in {"qpos", "qpos_direct", "ee"}:
            raise ValueError("`action_type` must be `qpos`, `qpos_direct`, or `ee`.")
        if self.cfg.action_type in {"qpos", "qpos_direct"}:
            if self.cfg.left_arm_dim is not None and self.cfg.right_arm_dim is not None:
                expected = int(self.cfg.left_arm_dim) + int(self.cfg.right_arm_dim) + 2
                if self.action_dim != expected:
                    raise ValueError(
                        f"Dual-arm qpos mode expects action_dim={expected} for this embodiment, "
                        f"but decoder outputs {self.action_dim}."
                    )
            elif self.action_dim < 4 or (self.action_dim - 2) % 2 != 0:
                raise ValueError(
                    "Dual-arm qpos mode requires equally sized left/right arms plus two grippers; "
                    f"got action_dim={self.action_dim}."
                )
            return
        if self.action_dim != 16:
            raise ValueError("Dual-arm ee mode requires a 16D absolute end-effector action decoder.")
    def reset(self) -> None:
        self.prev_hist_actions = []
        self._policy_decode_step = 0
        self._qpos_policy_step = 0
        self._last_observed_qpos = None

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

    def _base_vla(self):
        return self.vla.get_base_model() if hasattr(self.vla, "get_base_model") else self.vla

    def _visual_prompt_token_count(self) -> int:
        base_vla = self._base_vla()
        return int(base_vla.vision_backbone.featurizer.patch_embed.num_patches) * int(self.num_cameras)

    def _tokenize_prompt(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        text_inputs = self.processor.tokenizer(prompt, return_tensors="pt")
        input_ids = text_inputs.input_ids.to(self.device)
        attention_mask = text_inputs.attention_mask.to(self.device)
        if not torch.all(input_ids[:, -1] == 29871):
            empty_token = torch.full((input_ids.shape[0], 1), 29871, dtype=input_ids.dtype, device=self.device)
            input_ids = torch.cat([input_ids, empty_token], dim=1)
            attention_mask = torch.cat([attention_mask, torch.ones_like(empty_token)], dim=1)
        return input_ids, attention_mask

    def _pixel_values_from_images(self, images: list[Image.Image]) -> torch.Tensor:
        pixel_values = [
            self.processor.image_processor.apply_transform(image.convert("RGB"))
            for image in images
        ]
        return torch.stack(pixel_values, dim=0).unsqueeze(0).to(
            self.device,
            dtype=_torch_dtype(self.cfg.torch_dtype),
        )

    def _encode_visual_embeddings(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if pixel_values.dim() != 5:
            raise ValueError(f"Expected multi-image pixel_values with shape [B,V,C,H,W], got {tuple(pixel_values.shape)}.")
        bsz, num_cameras, channels, height, width = pixel_values.shape
        if num_cameras != self.num_cameras:
            raise ValueError(f"Expected {self.num_cameras} camera views, got {num_cameras}.")

        base_vla = self._base_vla()
        flat_pixels = pixel_values.reshape(bsz * num_cameras, channels, height, width)
        patch_features = base_vla.vision_backbone(flat_pixels)
        projected = base_vla.projector(patch_features)
        projected = projected.reshape(bsz, num_cameras, projected.shape[1], projected.shape[2])
        if self.camera_embedding is not None:
            projected = projected + self.camera_embedding.to(device=projected.device, dtype=projected.dtype)
        return projected.reshape(bsz, num_cameras * projected.shape[2], projected.shape[3])

    @staticmethod
    def _top_p_filter(logits: torch.Tensor, top_p: float) -> torch.Tensor:
        if top_p <= 0.0 or top_p >= 1.0:
            return logits
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        sorted_remove = cumulative_probs > top_p
        sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
        sorted_remove[..., 0] = False
        remove = torch.zeros_like(logits, dtype=torch.bool).scatter(1, sorted_indices, sorted_remove)
        return logits.masked_fill(remove, torch.finfo(logits.dtype).min)

    def _sample_next_token(self, logits: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        if not self.cfg.sample_latent_action:
            return torch.argmax(logits, dim=-1, keepdim=True)
        logits = logits / max(float(self.cfg.temperature), 1e-6)
        logits = self._top_p_filter(logits, float(self.cfg.top_p))
        probs = torch.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    def _predict_latent_action_multi_image(
        self,
        prompt: str,
        images: list[Image.Image],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        input_ids, attention_mask = self._tokenize_prompt(prompt)
        projected_patch_embeddings = self._encode_visual_embeddings(self._pixel_values_from_images(images))
        base_vla = self._base_vla()
        input_embeddings = base_vla.get_input_embeddings()(input_ids)
        visual_attention_mask = torch.ones(
            (projected_patch_embeddings.shape[0], projected_patch_embeddings.shape[1]),
            dtype=attention_mask.dtype,
            device=attention_mask.device,
        )
        multimodal_embeddings = torch.cat(
            [input_embeddings[:, :1], projected_patch_embeddings, input_embeddings[:, 1:]],
            dim=1,
        )
        generation_attention_mask = torch.cat(
            [attention_mask[:, :1], visual_attention_mask, attention_mask[:, 1:]],
            dim=1,
        )

        output = base_vla.language_model(
            input_ids=None,
            attention_mask=generation_attention_mask,
            position_ids=None,
            past_key_values=None,
            inputs_embeds=multimodal_embeddings,
            labels=None,
            use_cache=True,
            output_attentions=False,
            output_hidden_states=True,
            return_dict=True,
        )
        visual_token_count = self._visual_prompt_token_count()
        visual_embed = output.hidden_states[-1][:, 1:1 + visual_token_count]
        next_logits = output.logits[:, -1, :]
        past_key_values = output.past_key_values
        generated_tokens = []
        latent_action_tokens = []

        for _ in range(4):
            next_token = self._sample_next_token(next_logits)
            generated_tokens.append(next_token)
            generation_attention_mask = torch.cat(
                [
                    generation_attention_mask,
                    torch.ones((generation_attention_mask.shape[0], 1), dtype=generation_attention_mask.dtype, device=self.device),
                ],
                dim=1,
            )
            output = base_vla.language_model(
                input_ids=next_token,
                attention_mask=generation_attention_mask,
                position_ids=None,
                past_key_values=past_key_values,
                inputs_embeds=None,
                labels=None,
                use_cache=True,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            latent_action_tokens.append(output.hidden_states[-1][:, -1:, :])
            next_logits = output.logits[:, -1, :]
            past_key_values = output.past_key_values

        latent_action = torch.cat(latent_action_tokens, dim=1)
        generated_ids = torch.cat(generated_tokens, dim=1)
        latent_mask = generated_ids > 32000
        if torch.any(latent_mask):
            generated_ids = generated_ids[:, latent_mask[0]][:, -4:]
        return latent_action, visual_embed, generated_ids

    def _predict_future_visual_embed(
        self,
        image: Image.Image,
        generated_ids: torch.Tensor,
        return_future_dino_patches: bool = False,
    ):
        assert self.lam is not None
        assert self.future_prompt_projector is not None
        assert self.future_prompt_norm is not None
        current_frame = self.image_transform_lam(self.resize_img_lam(image.convert("RGB"))).unsqueeze(0).to(self.device)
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
            baseline_future_dino_patches = None
            if return_future_dino_patches:
                baseline_future_dino_patches = self.lam.decode_future_patches_from_current(
                    current_frame,
                    torch.zeros_like(latent_action_indices),
                    latent_action_indices_uncontrol,
                ).squeeze(1)

            future_dino_patches = _pool_future_dino_patches(future_dino_patches, self.future_prompt_num_tokens)
            if baseline_future_dino_patches is not None:
                baseline_future_dino_patches = _pool_future_dino_patches(
                    baseline_future_dino_patches,
                    self.future_prompt_num_tokens,
                )

            future_dino_patches_for_viz = None
            baseline_future_dino_patches_for_viz = None
            if return_future_dino_patches:
                future_dino_patches_for_viz = future_dino_patches.detach().float().cpu()
                baseline_future_dino_patches_for_viz = baseline_future_dino_patches.detach().float().cpu()

            projector_dtype = next(self.future_prompt_projector.parameters()).dtype
            future_dino_patches = future_dino_patches.to(self.device, dtype=projector_dtype)
            future_visual_embed = self.future_prompt_norm(self.future_prompt_projector(future_dino_patches))
            if return_future_dino_patches:
                return (
                    future_visual_embed,
                    future_dino_patches_for_viz,
                    baseline_future_dino_patches_for_viz,
                    latent_action_indices.detach().cpu(),
                )
            return future_visual_embed

    def _images_from_obs(self, observation: dict[str, Any]) -> list[Image.Image]:
        images = []
        available = sorted(observation.get("observation", {}).keys())
        for camera_name in self.image_camera_names:
            camera_obs = observation.get("observation", {}).get(camera_name)
            if camera_obs is None or "rgb" not in camera_obs:
                raise ValueError(
                    f"Camera `{camera_name}` is missing from RoboTwin observation. "
                    f"Available cameras: {available}. Set `image_camera_names` to match your fine-tune cameras."
                )
            image = Image.fromarray(camera_obs["rgb"].astype(np.uint8)).convert("RGB")
            if self.cfg.center_crop:
                image = _crop_center(image)
            images.append(image)
        return images

    def _image_from_obs(self, observation: dict[str, Any]) -> Image.Image:
        images = self._images_from_obs(observation)
        return _compose_camera_images(images)

    def _lam_image_from_images(self, images: list[Image.Image]) -> Image.Image:
        if self.lam_camera_name is None:
            return _compose_camera_images(images)
        return images[self.image_camera_names.index(self.lam_camera_name)]

    def _proprio_from_obs(self, observation: dict[str, Any]) -> Optional[torch.Tensor]:
        if not self.decoder_uses_proprio:
            return None
        if "joint_action" not in observation or "vector" not in observation["joint_action"]:
            raise ValueError("This UniVLA action decoder expects RoboTwin `joint_action/vector` proprio.")
        proprio = self.proprio_normalizer(observation["joint_action"]["vector"])
        return torch.from_numpy(proprio).unsqueeze(0).to(self.device, dtype=torch.float32)

    def _qpos_gripper_indices(self, action_dim: int) -> tuple[int, int]:
        if self.cfg.left_arm_dim is not None and self.cfg.right_arm_dim is not None:
            expected = int(self.cfg.left_arm_dim) + int(self.cfg.right_arm_dim) + 2
            if action_dim != expected:
                raise ValueError(f"Expected qpos action dim {expected}, got {action_dim}.")
            left_gripper_idx = int(self.cfg.left_arm_dim)
            right_gripper_idx = int(self.cfg.left_arm_dim) + 1 + int(self.cfg.right_arm_dim)
            return left_gripper_idx, right_gripper_idx

        arm_dim = (action_dim - 2) // 2
        return arm_dim, arm_dim + 1 + arm_dim

    def _gripper_bce_indices(self, action_dim: int) -> list[int]:
        if self.gripper_indices:
            indices = [index for index in self.gripper_indices if 0 <= index < action_dim]
            if indices:
                return indices
        return list(self._qpos_gripper_indices(action_dim))
    def _decode_actions(self, images: list[Image.Image], instruction: str, observation: dict[str, Any]) -> np.ndarray:
        prompt = self._build_prompt(instruction)
        proprio = self._proprio_from_obs(observation)
        self._policy_decode_step += 1
        future_viz_payload = None
        with torch.inference_mode():
            if self.multi_image:
                latent_action, visual_embed, generated_ids = self._predict_latent_action_multi_image(prompt, images)
            else:
                image = _compose_camera_images(images)
                inputs = self.processor(prompt, image).to(self.device, dtype=_torch_dtype(self.cfg.torch_dtype))
                latent_action, visual_embed, generated_ids = self.vla.predict_latent_action(
                    **inputs,
                    unnorm_key=self.cfg.unnorm_key,
                    do_sample=self.cfg.sample_latent_action,
                    temperature=self.cfg.temperature,
                    top_p=self.cfg.top_p,
                )

            future_visual_embed = None
            if self.cfg.use_future_prompt:
                future_prompt_image = self._lam_image_from_images(images)
                future_interval = max(1, int(self.cfg.live_future_image_interval))
                should_save_future_dino = (
                    bool(self.cfg.live_future_image_path)
                    and self._policy_decode_step % future_interval == 0
                )
                if should_save_future_dino:
                    (
                        future_visual_embed,
                        future_dino_patches,
                        baseline_future_dino_patches,
                        latent_action_indices_for_viz,
                    ) = self._predict_future_visual_embed(
                        future_prompt_image,
                        generated_ids,
                        return_future_dino_patches=True,
                    )
                    future_viz_payload = (
                        future_prompt_image,
                        future_dino_patches,
                        baseline_future_dino_patches,
                        latent_action_indices_for_viz,
                    )
                else:
                    future_visual_embed = self._predict_future_visual_embed(future_prompt_image, generated_ids)

            pred = self.action_decoder(
                latent_action,
                visual_embed,
                proprio,
                future_visual_embed=future_visual_embed,
            )[0]

            if future_viz_payload is not None:
                (
                    future_prompt_image,
                    future_dino_patches,
                    baseline_future_dino_patches,
                    latent_action_indices_for_viz,
                ) = future_viz_payload
                _save_live_future_dino_image(
                    future_prompt_image,
                    future_dino_patches,
                    baseline_future_dino_patches,
                    latent_action_indices_for_viz,
                    getattr(self.action_decoder.net, "last_future_attention", None),
                    self.cfg.live_future_image_path,
                    self._policy_decode_step,
                    instruction,
                    future_prompt_used=True,
                    future_prompt_detail=_format_future_prompt_detail(
                        self.action_decoder,
                        self.decoder_arch,
                    ),
                    eval_episode_current=getattr(self, "_eval_episode_current", None),
                    eval_episode_total=getattr(self, "_eval_episode_total", None),
                )

        self._update_history(generated_ids)
        raw_pred = pred.detach().float().cpu().numpy()
        actions = self.normalizer(raw_pred.copy())
        if self.gripper_bce:
            gripper_indices = self._gripper_bce_indices(actions.shape[-1])
            close_prob = _sigmoid_np(raw_pred[:, gripper_indices])
            actions[:, gripper_indices] = np.where(
                close_prob >= self.gripper_bce_threshold,
                0.0,
                1.0,
            )
        return actions
    def _postprocess_for_robotwin(self, actions: np.ndarray, observation: dict[str, Any]) -> np.ndarray:
        if self.cfg.action_type in {"qpos", "qpos_direct"}:
            self._qpos_policy_step += 1
            actions = actions.astype(np.float32, copy=False)
            left_gripper_idx, right_gripper_idx = self._qpos_gripper_indices(actions.shape[-1])

            exec_horizon = min(int(self.cfg.exec_horizon), actions.shape[0])
            return_actions = actions[:exec_horizon].astype(np.float32, copy=True)
            raw_left_full = actions[:, left_gripper_idx]
            raw_right_full = actions[:, right_gripper_idx]
            raw_left = raw_left_full[:exec_horizon]
            raw_right = raw_right_full[:exec_horizon]
            current = observation.get("joint_action", {})
            cur_left = current.get("left_gripper", float("nan"))
            cur_right = current.get("right_gripper", float("nan"))
            left_move, right_move = float("nan"), float("nan")
            left_exec_max, right_exec_max = float("nan"), float("nan")
            observed_qpos_delta = float("nan")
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
                    left_exec_max = float(
                        np.linalg.norm(
                            return_actions[:, :left_gripper_idx] - qpos[None, :left_gripper_idx],
                            axis=1,
                        ).max()
                    )
                    right_exec_max = float(
                        np.linalg.norm(
                            return_actions[:, left_gripper_idx + 1:right_gripper_idx]
                            - qpos[None, left_gripper_idx + 1:right_gripper_idx],
                            axis=1,
                        ).max()
                    )
                    if self._last_observed_qpos is not None and self._last_observed_qpos.shape == qpos.shape:
                        observed_qpos_delta = float(np.linalg.norm(qpos - self._last_observed_qpos))
                    self._last_observed_qpos = qpos.copy()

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
                    f"exec_first=({return_actions[0, left_gripper_idx]:.3f},{return_actions[0, right_gripper_idx]:.3f}) "
                    f"cmd_exec_min=({return_actions[:, left_gripper_idx].min():.3f},"
                    f"{return_actions[:, right_gripper_idx].min():.3f}) "
                    f"move_norm=({left_move:.3f},{right_move:.3f}) "
                    f"exec_max=({left_exec_max:.3f},{right_exec_max:.3f}) "
                    f"obs_qpos_delta={observed_qpos_delta:.6f} "
                    f"active={active_arm} "
                    f"ee_xyz=({left_xyz_str};{right_xyz_str}) "
                    f"mode={'gripper_bce' if self.gripper_bce else 'raw'} "
                    f"exec_steps={len(return_actions)}",
                    flush=True,
                )
            return return_actions

        if actions.shape[-1] != 16:
            raise RuntimeError(f"Expected a 16D dual-arm ee action, got {actions.shape[-1]}D.")
        return actions.astype(np.float32)

    def get_action(self, observation: dict[str, Any]) -> np.ndarray:
        instruction = observation.get("language") or observation.get("instruction")
        if instruction is None:
            raise ValueError("Observation must include `language`; RoboTwin eval() should set it from TASK_ENV.")
        images = self._images_from_obs(observation)
        actions = self._decode_actions(images, str(instruction), observation)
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

    observation_images = observation.get("observation", {})
    camera_names = list(dict.fromkeys([model.cfg.live_frame_camera, *model.image_camera_names]))
    camera_images = []
    for camera_name in camera_names:
        camera_obs = observation_images.get(camera_name)
        if camera_obs and "rgb" in camera_obs:
            camera_images.append(
                (
                    camera_name,
                    Image.fromarray(camera_obs["rgb"].astype(np.uint8)).convert("RGB"),
                )
            )
    if not camera_images:
        return

    target_height = camera_images[0][1].height
    resized_images = []
    for camera_name, image in camera_images:
        if image.height != target_height:
            image = image.resize((round(image.width * target_height / image.height), target_height))
        resized_images.append((camera_name, image))

    image = Image.new("RGB", (sum(frame.width for _, frame in resized_images), target_height))
    draw = ImageDraw.Draw(image)
    labels = {
        "head_camera": "HEAD",
        "left_camera": "LEFT WRIST",
        "right_camera": "RIGHT WRIST",
    }
    x_offset = 0
    for camera_name, frame in resized_images:
        image.paste(frame, (x_offset, 0))
        label = labels.get(camera_name, camera_name.upper())
        label_bbox = draw.textbbox((x_offset + 7, 6), label)
        draw.rectangle(
            (x_offset, 0, x_offset + max(frame.width, label_bbox[2] - x_offset + 7), label_bbox[3] + 6),
            fill=(0, 0, 0),
        )
        draw.text((x_offset + 7, 6), label, fill=(255, 255, 255))
        x_offset += frame.width

    eval_episode_current = getattr(model, "_eval_episode_current", None)
    eval_episode_total = getattr(model, "_eval_episode_total", None)
    if eval_episode_current is not None and eval_episode_total is not None:
        episode_label = f"EVAL {eval_episode_current}/{eval_episode_total}"
        episode_bbox = draw.textbbox((0, 0), episode_label)
        episode_x = image.width - (episode_bbox[2] - episode_bbox[0]) - 12
        _draw_status_badge(draw, episode_x, 6, episode_label, (45, 90, 170))

    live_dir = Path(model.cfg.live_frame_dir).expanduser()
    live_dir.mkdir(parents=True, exist_ok=True)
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
    model._eval_episode_current = getattr(TASK_ENV, "eval_episode_current", None)
    model._eval_episode_total = getattr(TASK_ENV, "eval_episode_total", None)
    observation = encode_obs(observation)
    observation["language"] = TASK_ENV.get_instruction()
    _save_live_frame(model, observation)
    actions = model.get_action(observation)
    env_action_type = "qpos" if model.cfg.action_type == "qpos_direct" else model.cfg.action_type
    for action in actions:
        TASK_ENV.take_action(action.tolist(), action_type=env_action_type)
        if getattr(TASK_ENV, "eval_success", False):
            break
        observation = TASK_ENV.get_obs()
        observation["language"] = TASK_ENV.get_instruction()
        _save_live_frame(model, observation)
    return observation


def reset_model(model: Optional[UniVLARobotWinPolicy] = None) -> None:
    if model is not None:
        model.reset()
