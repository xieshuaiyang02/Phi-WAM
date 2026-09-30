# import json
# import math
# import os
# import pickle
# import sys
# from dataclasses import dataclass
# from pathlib import Path
# from typing import Any, Optional

# import numpy as np
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from PIL import Image
# from torchvision import transforms


# def _insert_repo_path(path: Optional[str]) -> None:
#     if path is None:
#         return
#     path = str(Path(path).expanduser().resolve())
#     if path not in sys.path:
#         sys.path.insert(0, path)


# _insert_repo_path(os.environ.get("UNIVLA_REPO"))


# @dataclass
# class InferenceConfig:
#     univla_repo: Optional[str] = None
#     checkpoint_path: Optional[str] = None
#     action_decoder_path: Optional[str] = None
#     lam_path: Optional[str] = None
#     action_stats_path: Optional[str] = None
#     unnorm_key: Optional[str] = None

#     load_in_8bit: bool = False
#     load_in_4bit: bool = False
#     torch_dtype: str = "bf16"
#     attn_implementation: str = "flash_attention_2"
#     device: str = "cuda:0"
#     center_crop: bool = False

#     window_size: int = 12
#     exec_horizon: int = 12
#     action_dim: Optional[int] = None
#     decoder_tanh: bool = False
#     normalization: str = "auto"
#     history_len: int = 1
#     sample_latent_action: bool = True
#     temperature: float = 0.75
#     top_p: float = 0.9

#     use_future_prompt: bool = False
#     future_prompt_num_tokens: Optional[int] = None
#     future_uncontrol_strategy: str = "zero"

#     action_type: str = "qpos"
#     controlled_arm: str = "right"
#     delta_position_scale: float = 1.0
#     delta_rotation_scale: float = 1.0
#     gripper_threshold: float = 0.99
#     gripper_bce: bool = False
#     gripper_bce_threshold: float = 0.5
#     qpos_binarize_gripper: bool = False
#     qpos_promote_future_close: bool = False
#     qpos_future_close_threshold: float = 0.5
#     qpos_gripper_close_delay_steps: int = 0
#     qpos_split_gripper_close: bool = False
#     qpos_split_gripper_close_threshold: float = 0.7
#     qpos_split_gripper_open_threshold: float = 0.8
#     qpos_split_gripper_close_max_per_chunk: int = 2
#     qpos_force_close_on_stall: bool = False
#     qpos_force_close_min_chunks: int = 6
#     qpos_stall_move_threshold: float = 0.12
#     qpos_force_close_gripper_threshold: float = 1.0
#     debug_gripper: bool = True
#     debug_qpos: bool = True

#     left_arm_dim: Optional[int] = None
#     right_arm_dim: Optional[int] = None

#     image_camera_names: str = "head_camera,left_camera,right_camera"
#     live_frame_dir: Optional[str] = None
#     live_frame_camera: str = "head_camera"
#     live_frame_name: str = "latest.jpg"


# def _torch_dtype(name: str) -> torch.dtype:
#     name = str(name).lower()
#     if name in {"bf16", "bfloat16"}:
#         return torch.bfloat16
#     if name in {"fp16", "float16", "half"}:
#         return torch.float16
#     if name in {"fp32", "float32"}:
#         return torch.float32
#     raise ValueError(f"Unsupported torch dtype: {name}")


# def _register_univla_hf_classes():
#     from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor

#     from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
#     from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
#     from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor

#     AutoConfig.register("openvla", OpenVLAConfig)
#     AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
#     AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
#     AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)
#     return AutoModelForVision2Seq, AutoProcessor


# def _strip_module_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
#     return {k.removeprefix("module."): v for k, v in state_dict.items()}


# def _find_projection_weight(state_dict: dict[str, torch.Tensor]) -> tuple[str, torch.Tensor]:
#     candidates = [
#         (key, value)
#         for key, value in state_dict.items()
#         if key.endswith("proj.0.weight") and getattr(value, "ndim", 0) == 2
#     ]
#     if not candidates:
#         raise ValueError("Could not infer decoder output dim: no `proj.0.weight` in checkpoint.")
#     return candidates[0]


# def _decoder_uses_proprio(state_dict: dict[str, torch.Tensor]) -> bool:
#     return any("proprio_proj.0.weight" in key for key in state_dict)


# def _find_proprio_weight(state_dict: dict[str, torch.Tensor]) -> Optional[torch.Tensor]:
#     for key, value in state_dict.items():
#         if key.endswith("proprio_proj.0.weight") and getattr(value, "ndim", 0) == 2:
#             return value
#     return None


# def _normalize_decoder_key(key: str) -> str:
#     return key.replace("attn_pool", "latent_action_pool")


# def _make_action_decoder_classes(use_proprio: bool):
#     from prismatic.models.policy.transformer_utils import MAPBlock

#     class ActionDecoderHead(nn.Module):
#         def __init__(
#             self,
#             window_size: int,
#             action_dim: int,
#             hidden_dim: int = 512,
#             use_tanh: bool = False,
#             proprio_dim: Optional[int] = None,
#         ):
#             super().__init__()
#             self.latent_action_pool = MAPBlock(
#                 n_latents=1,
#                 vis_dim=4096,
#                 embed_dim=hidden_dim,
#                 n_heads=hidden_dim // 64,
#             )
#             self.visual_pool = MAPBlock(
#                 n_latents=1,
#                 vis_dim=4096,
#                 embed_dim=hidden_dim,
#                 n_heads=hidden_dim // 64,
#             )
#             self.proprio_proj = None
#             proj_dim = hidden_dim
#             if use_proprio:
#                 if proprio_dim is None:
#                     raise ValueError("`proprio_dim` is required for a proprio-conditioned action decoder.")
#                 self.proprio_proj = nn.Sequential(
#                     nn.Linear(proprio_dim, hidden_dim),
#                     nn.GELU(),
#                     nn.Linear(hidden_dim, hidden_dim),
#                 )
#                 proj_dim = hidden_dim * 2

#             layers: list[nn.Module] = [nn.Linear(proj_dim, action_dim * window_size)]
#             if use_tanh:
#                 layers.append(nn.Tanh())
#             self.proj = nn.Sequential(*layers)

#         def forward(
#             self,
#             latent_action_tokens: torch.Tensor,
#             visual_embed: torch.Tensor,
#             proprio: Optional[torch.Tensor] = None,
#         ) -> torch.Tensor:
#             latent_action_tokens = latent_action_tokens[:, -4:]
#             visual_embed = self.visual_pool(visual_embed)
#             action_token = self.latent_action_pool(latent_action_tokens, init_embed=visual_embed)
#             if self.proprio_proj is not None:
#                 if proprio is None:
#                     raise ValueError("This action decoder expects proprio input.")
#                 proprio = self.proprio_proj(proprio.to(action_token.device, dtype=action_token.dtype))
#                 action_token = torch.cat([action_token, proprio], dim=-1)
#             return self.proj(action_token)

#     class ActionDecoder(nn.Module):
#         def __init__(
#             self,
#             window_size: int,
#             action_dim: int,
#             hidden_dim: int = 512,
#             use_tanh: bool = False,
#             proprio_dim: Optional[int] = None,
#         ):
#             super().__init__()
#             self.window_size = window_size
#             self.action_dim = action_dim
#             self.net = ActionDecoderHead(window_size, action_dim, hidden_dim, use_tanh, proprio_dim)

#         def forward(
#             self,
#             latent_actions: torch.Tensor,
#             visual_embed: torch.Tensor,
#             proprio: Optional[torch.Tensor] = None,
#         ) -> torch.Tensor:
#             pred = self.net(latent_actions.to(torch.float), visual_embed.to(torch.float), proprio)
#             return pred.reshape(-1, self.window_size, self.action_dim)

#     return ActionDecoder


# def _load_decoder_checkpoint(path: str) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
#     checkpoint = torch.load(path, map_location="cpu")
#     if isinstance(checkpoint, dict) and "action_decoder" in checkpoint:
#         state_dict = checkpoint["action_decoder"]
#     else:
#         state_dict = checkpoint
#     if not isinstance(state_dict, dict):
#         raise ValueError(f"Unsupported action decoder checkpoint at {path}")
#     state_dict = _strip_module_prefix(state_dict)
#     state_dict = {_normalize_decoder_key(key): value for key, value in state_dict.items()}
#     return checkpoint if isinstance(checkpoint, dict) else {}, state_dict


# def _load_json_or_pickle(path: str) -> Any:
#     suffix = Path(path).suffix.lower()
#     if suffix in {".pkl", ".pickle"}:
#         with open(path, "rb") as f:
#             return pickle.load(f)
#     with open(path, "r", encoding="utf-8") as f:
#         return json.load(f)


# def _as_numpy(value: Any) -> np.ndarray:
#     if isinstance(value, torch.Tensor):
#         value = value.detach().cpu().numpy()
#     return np.asarray(value, dtype=np.float32)


# def _sigmoid_np(value: np.ndarray) -> np.ndarray:
#     value = np.clip(value, -60.0, 60.0)
#     return 1.0 / (1.0 + np.exp(-value))


# class ActionNormalizer:
#     def __init__(self, stats: Optional[dict[str, Any]], mode: str, key: Optional[str] = None):
#         self.stats = self._select_stats(stats, key)
#         self.mode = self._resolve_mode(mode)

#     @staticmethod
#     def _select_stats(stats: Optional[dict[str, Any]], key: Optional[str]) -> Optional[dict[str, Any]]:
#         if stats is None:
#             return None
#         if "action" in stats:
#             return stats["action"]
#         if key and key in stats:
#             selected = stats[key]
#             return selected.get("action", selected)
#         if len(stats) == 1 and isinstance(next(iter(stats.values())), dict):
#             selected = next(iter(stats.values()))
#             return selected.get("action", selected)
#         return stats

#     def _resolve_mode(self, mode: str) -> str:
#         mode = str(mode).lower()
#         if mode != "auto":
#             return mode
#         if self.stats is None:
#             return "none"
#         keys = set(self.stats.keys())
#         if {"q01", "q99"}.issubset(keys):
#             return "q01_q99"
#         if {"action_mean", "action_std"}.issubset(keys):
#             return "mean_std"
#         if {"mean", "std"}.issubset(keys):
#             return "mean_std"
#         if {"action_min", "action_max"}.issubset(keys):
#             return "min_max"
#         if {"min", "max"}.issubset(keys):
#             return "min_max"
#         return "none"

#     def __call__(self, actions: np.ndarray) -> np.ndarray:
#         if self.stats is None or self.mode == "none":
#             return actions.astype(np.float32)

#         if self.mode == "q01_q99":
#             low = _as_numpy(self.stats["q01"])
#             high = _as_numpy(self.stats["q99"])
#             mask = _as_numpy(self.stats.get("mask", np.ones_like(low))).astype(bool)
#             return np.where(mask, 0.5 * (actions + 1.0) * (high - low) + low, actions).astype(np.float32)

#         if self.mode == "min_max":
#             low = _as_numpy(self.stats.get("action_min", self.stats.get("min")))
#             high = _as_numpy(self.stats.get("action_max", self.stats.get("max")))
#             return (0.5 * (actions + 1.0) * (high - low) + low).astype(np.float32)

#         if self.mode == "mean_std":
#             mean = _as_numpy(self.stats.get("action_mean", self.stats.get("mean")))
#             std = _as_numpy(self.stats.get("action_std", self.stats.get("std")))
#             return (actions * std + mean).astype(np.float32)

#         raise ValueError(f"Unsupported normalization mode: {self.mode}")


# class ProprioNormalizer:
#     def __init__(self, stats: Optional[dict[str, Any]]):
#         self.mean = None
#         self.std = None
#         selected = self._select_stats(stats)
#         if selected is not None:
#             mean = selected.get("qpos_mean", selected.get("mean"))
#             std = selected.get("qpos_std", selected.get("std"))
#             if mean is not None and std is not None:
#                 self.mean = _as_numpy(mean)
#                 self.std = np.maximum(_as_numpy(std), 1e-6)

#     @staticmethod
#     def _select_stats(stats: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
#         if stats is None:
#             return None
#         if "qpos_mean" in stats or "qpos_std" in stats:
#             return stats
#         if "proprio" in stats:
#             return stats["proprio"]
#         if len(stats) == 1 and isinstance(next(iter(stats.values())), dict):
#             selected = next(iter(stats.values()))
#             if "proprio" in selected:
#                 return selected["proprio"]
#             return selected
#         return stats

#     def __call__(self, proprio: np.ndarray) -> np.ndarray:
#         proprio = np.asarray(proprio, dtype=np.float32)
#         if self.mean is None or self.std is None:
#             return proprio
#         return ((proprio - self.mean) / self.std).astype(np.float32)


# def _crop_center(image: Image.Image, crop_scale: float = 0.9) -> Image.Image:
#     width, height = image.size
#     scale = math.sqrt(crop_scale)
#     crop_w, crop_h = int(width * scale), int(height * scale)
#     left = (width - crop_w) // 2
#     top = (height - crop_h) // 2
#     return image.crop((left, top, left + crop_w, top + crop_h)).resize((width, height))


# def _parse_csv_names(names: str) -> list[str]:
#     return [name.strip() for name in str(names).split(",") if name.strip()]


# def _compose_camera_images(images: list[Image.Image]) -> Image.Image:
#     if len(images) == 1:
#         return images[0]

#     target_h = images[0].height
#     resized = [
#         image if image.height == target_h else image.resize((round(image.width * target_h / image.height), target_h))
#         for image in images
#     ]
#     canvas = Image.new("RGB", (sum(image.width for image in resized), target_h))
#     x_offset = 0
#     for image in resized:
#         canvas.paste(image, (x_offset, 0))
#         x_offset += image.width
#     return canvas


# def _delay_gripper_close(values: np.ndarray, current: Any, delay_steps: int) -> np.ndarray:
#     if delay_steps <= 0 or values.size == 0:
#         return values.astype(np.float32)
#     try:
#         current_value = float(current)
#     except (TypeError, ValueError):
#         current_value = float(values[0])
#     if not np.isfinite(current_value):
#         current_value = float(values[0])
#     shifted = np.concatenate(
#         [
#             np.full(delay_steps, current_value, dtype=np.float32),
#             values.astype(np.float32),
#         ]
#     )[: values.shape[0]]
#     return np.maximum(values, shifted).astype(np.float32)


# def _finite_float(value: Any, fallback: float) -> float:
#     try:
#         result = float(value)
#     except (TypeError, ValueError):
#         return fallback
#     return result if np.isfinite(result) else fallback


# def _split_gripper_close_actions(
#     actions: np.ndarray,
#     left_gripper_idx: int,
#     right_gripper_idx: int,
#     cur_left: Any,
#     cur_right: Any,
#     close_threshold: float,
#     open_threshold: float,
#     max_splits: int,
# ) -> tuple[np.ndarray, int]:
#     if max_splits <= 0 or actions.shape[0] == 0:
#         return actions, 0

#     prev_left = _finite_float(cur_left, float(actions[0, left_gripper_idx]))
#     prev_right = _finite_float(cur_right, float(actions[0, right_gripper_idx]))
#     split_count = 0
#     processed: list[np.ndarray] = []

#     for action in actions:
#         action = action.astype(np.float32, copy=True)
#         left_cmd = float(action[left_gripper_idx])
#         right_cmd = float(action[right_gripper_idx])
#         left_closing = prev_left >= open_threshold and left_cmd <= close_threshold
#         right_closing = prev_right >= open_threshold and right_cmd <= close_threshold

#         if split_count < max_splits and (left_closing or right_closing):
#             preclose = action.copy()
#             if left_closing:
#                 preclose[left_gripper_idx] = prev_left
#             if right_closing:
#                 preclose[right_gripper_idx] = prev_right
#             processed.append(preclose)
#             split_count += 1

#         processed.append(action)
#         prev_left = left_cmd
#         prev_right = right_cmd

#     return np.stack(processed, axis=0).astype(np.float32), split_count


# def _axis_angle_to_quat(axis_angle: np.ndarray) -> np.ndarray:
#     angle = float(np.linalg.norm(axis_angle))
#     if angle < 1e-8:
#         return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
#     axis = axis_angle / angle
#     half = angle / 2.0
#     return np.array([math.cos(half), *(math.sin(half) * axis)], dtype=np.float32)


# def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
#     w1, x1, y1, z1 = q1
#     w2, x2, y2, z2 = q2
#     return np.array(
#         [
#             w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
#             w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
#             w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
#             w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
#         ],
#         dtype=np.float32,
#     )


# def _normalize_quat(q: np.ndarray) -> np.ndarray:
#     norm = float(np.linalg.norm(q))
#     if norm < 1e-8:
#         return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
#     return (q / norm).astype(np.float32)


# def _generated_ids_to_latent_indices(generated_ids: torch.Tensor) -> torch.Tensor:
#     return (generated_ids[:, -4:] - 32001).clamp(min=0).long()


# def _pool_future_dino_patches(future_dino_patches: torch.Tensor, target_num_tokens: Optional[int]) -> torch.Tensor:
#     if target_num_tokens is None or future_dino_patches.shape[1] == target_num_tokens:
#         return future_dino_patches

#     bsz, num_patches, channels = future_dino_patches.shape
#     side = int(math.sqrt(num_patches))
#     target_side = int(math.sqrt(target_num_tokens))
#     if side * side != num_patches or target_side * target_side != target_num_tokens:
#         raise ValueError("Future prompt token counts must be square grids when pooling is required.")

#     future_dino_patches = future_dino_patches.transpose(1, 2).reshape(bsz, channels, side, side)
#     future_dino_patches = F.adaptive_avg_pool2d(future_dino_patches, (target_side, target_side))
#     return future_dino_patches.flatten(2).transpose(1, 2)


# def _build_future_prompt_modules(checkpoint: dict[str, Any], hidden_dim: int, device: torch.device):
#     projector = nn.Sequential(
#         nn.LayerNorm(768),
#         nn.Linear(768, hidden_dim),
#         nn.GELU(),
#         nn.Linear(hidden_dim, hidden_dim),
#     )
#     norm = nn.LayerNorm(hidden_dim)
#     projector.load_state_dict(checkpoint["future_prompt_projector"])
#     norm.load_state_dict(checkpoint["future_prompt_norm"])
#     return projector.to(device).eval(), norm.to(device).eval()


# def _load_lam(cfg: InferenceConfig, device: torch.device):
#     if not cfg.lam_path:
#         raise ValueError("`lam_path` is required when `use_future_prompt=True`.")
#     from latent_action_model.genie.modules.lam import ControllableDINOLatentActionModel

#     lam = ControllableDINOLatentActionModel(
#         in_dim=3,
#         model_dim=768,
#         latent_dim=128,
#         num_latents=16,
#         patch_size=14,
#         enc_blocks=12,
#         dec_blocks=12,
#         num_heads=12,
#         dropout=0.0,
#     )
#     ckpt = torch.load(cfg.lam_path, map_location="cpu")["state_dict"]
#     ckpt = {key.replace("lam.", ""): value for key, value in ckpt.items()}
#     lam.load_state_dict(ckpt, strict=True)
#     return lam.to(device).eval()


# class UniVLARobotWinPolicy:
#     def __init__(self, cfg: InferenceConfig):
#         if not cfg.checkpoint_path:
#             raise ValueError("`checkpoint_path` must point to a UniVLA HF checkpoint.")
#         if not cfg.action_decoder_path:
#             raise ValueError("`action_decoder_path` must point to an action decoder checkpoint.")
#         if cfg.load_in_8bit and cfg.load_in_4bit:
#             raise ValueError("Cannot enable both 8-bit and 4-bit loading.")
#         if cfg.exec_horizon < 1 or cfg.exec_horizon > cfg.window_size:
#             raise ValueError(f"`exec_horizon` must be in [1, {cfg.window_size}], got {cfg.exec_horizon}.")

#         _insert_repo_path(cfg.univla_repo)
#         AutoModelForVision2Seq, AutoProcessor = _register_univla_hf_classes()

#         self.cfg = cfg
#         self.device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
#         dtype = _torch_dtype(cfg.torch_dtype)

#         print(f"[*] Loading UniVLA from {cfg.checkpoint_path}")
#         model_kwargs = dict(
#             torch_dtype=dtype,
#             load_in_8bit=cfg.load_in_8bit,
#             load_in_4bit=cfg.load_in_4bit,
#             low_cpu_mem_usage=True,
#             trust_remote_code=True,
#         )
#         if cfg.attn_implementation:
#             model_kwargs["attn_implementation"] = cfg.attn_implementation
#         self.vla = AutoModelForVision2Seq.from_pretrained(cfg.checkpoint_path, **model_kwargs)
#         if not cfg.load_in_8bit and not cfg.load_in_4bit:
#             self.vla = self.vla.to(self.device)
#         self.vla.eval()
#         self.processor = AutoProcessor.from_pretrained(cfg.checkpoint_path, trust_remote_code=True)

#         decoder_checkpoint, decoder_state = _load_decoder_checkpoint(cfg.action_decoder_path)
#         proj_key, proj_weight = _find_projection_weight(decoder_state)
#         inferred_action_dim = proj_weight.shape[0] // cfg.window_size
#         if proj_weight.shape[0] % cfg.window_size != 0:
#             raise ValueError(
#                 f"Decoder projection out dim {proj_weight.shape[0]} is not divisible by window_size={cfg.window_size}."
#             )
#         action_dim = cfg.action_dim or inferred_action_dim
#         if action_dim != inferred_action_dim:
#             raise ValueError(f"Config action_dim={action_dim} does not match checkpoint-inferred dim={inferred_action_dim}.")
#         self.decoder_uses_proprio = _decoder_uses_proprio(decoder_state)
#         proprio_weight = _find_proprio_weight(decoder_state)
#         if self.decoder_uses_proprio:
#             if proj_weight.shape[1] % 2 != 0:
#                 raise ValueError("Proprio decoder projection input dim must be divisible by 2.")
#             hidden_dim = proj_weight.shape[1] // 2
#             proprio_dim = int(proprio_weight.shape[1]) if proprio_weight is not None else action_dim
#         else:
#             hidden_dim = proj_weight.shape[1]
#             proprio_dim = None

#         ActionDecoder = _make_action_decoder_classes(self.decoder_uses_proprio)
#         self.action_decoder = ActionDecoder(cfg.window_size, action_dim, hidden_dim, cfg.decoder_tanh, proprio_dim)
#         try:
#             self.action_decoder.load_state_dict(decoder_state, strict=True)
#         except RuntimeError:
#             bare_state = {
#                 key.removeprefix("net."): value
#                 for key, value in decoder_state.items()
#             }
#             self.action_decoder.net.load_state_dict(bare_state, strict=True)
#         self.action_decoder.to(self.device).eval()
#         self.action_dim = action_dim
#         self.gripper_indices = [int(index) for index in decoder_checkpoint.get("gripper_indices", [])]
#         self.gripper_bce = bool(cfg.gripper_bce or decoder_checkpoint.get("gripper_bce_loss", False))
#         self.gripper_bce_threshold = float(cfg.gripper_bce_threshold)
#         if self.gripper_bce and not cfg.gripper_bce:
#             self.gripper_bce_threshold = float(
#                 decoder_checkpoint.get("gripper_bce_threshold", self.gripper_bce_threshold)
#             )

#         stats = None
#         stats_path = cfg.action_stats_path or os.path.join(cfg.checkpoint_path, "dataset_statistics.json")
#         if stats_path and os.path.exists(stats_path):
#             stats = _load_json_or_pickle(stats_path)
#             print(f"[*] Loaded action stats from {stats_path}")
#         elif cfg.normalization != "none":
#             print("[!] No action stats found; decoder outputs will be used without unnormalization.")
#         self.normalizer = ActionNormalizer(stats, cfg.normalization, cfg.unnorm_key)
#         self.proprio_normalizer = ProprioNormalizer(stats)

#         self.future_prompt_projector = None
#         self.future_prompt_norm = None
#         self.future_prompt_num_tokens = cfg.future_prompt_num_tokens
#         self.lam = None
#         self.image_transform_lam = transforms.ToTensor()
#         self.image_camera_names = _parse_csv_names(cfg.image_camera_names) or ["head_camera"]
#         if cfg.use_future_prompt:
#             if "future_prompt_projector" not in decoder_checkpoint or "future_prompt_norm" not in decoder_checkpoint:
#                 raise ValueError(
#                     "`use_future_prompt=True`, but action_decoder_path does not contain future prompt modules."
#                 )
#             hidden = self.vla.config.text_config.hidden_size
#             self.future_prompt_projector, self.future_prompt_norm = _build_future_prompt_modules(
#                 decoder_checkpoint, hidden, self.device
#             )
#             self.future_prompt_num_tokens = decoder_checkpoint.get("future_prompt_num_tokens", self.future_prompt_num_tokens)
#             self.lam = _load_lam(cfg, self.device)

#         self.prev_hist_actions: list[str] = []
#         self._qpos_policy_step = 0
#         self._validate_control_mode()
#         print(
#             f"[*] UniVLA RobotTwin policy ready: action_dim={self.action_dim}, "
#             f"action_type={self.cfg.action_type}, norm={self.normalizer.mode}, "
#             f"proprio_decoder={self.decoder_uses_proprio}, "
#             f"gripper_bce={self.gripper_bce}"
#         )

#     def _validate_control_mode(self) -> None:
#         if self.cfg.action_type not in {"qpos", "qpos_direct", "ee"}:
#             raise ValueError("`action_type` must be `qpos`, `qpos_direct`, or `ee`.")
#         if self.cfg.action_type in {"qpos", "qpos_direct"}:
#             if self.cfg.left_arm_dim is not None and self.cfg.right_arm_dim is not None:
#                 expected = int(self.cfg.left_arm_dim) + int(self.cfg.right_arm_dim) + 2
#                 if self.action_dim != expected:
#                     raise ValueError(
#                         f"qpos mode expects action_dim={expected} for this embodiment, "
#                         f"but decoder outputs {self.action_dim}. Fine-tune a RobotTwin qpos decoder or use action_type=ee."
#                     )
#             return
#         if self.action_dim not in {7, 16}:
#             raise ValueError("ee mode supports either 7D single-arm delta actions or 16D dual-arm absolute ee actions.")
#         if self.cfg.controlled_arm not in {"left", "right", "both"}:
#             raise ValueError("`controlled_arm` must be left, right, or both.")

#     def reset(self) -> None:
#         self.prev_hist_actions = []
#         self._qpos_policy_step = 0

#     def _build_prompt(self, instruction: str) -> str:
#         instruction = instruction.lower()
#         history = "".join(self.prev_hist_actions[-max(0, self.cfg.history_len):])
#         if history:
#             return f"In: What action should the robot take to {instruction}? History action {history}\nOut:"
#         return f"In: What action should the robot take to {instruction}?\nOut:"

#     def _update_history(self, generated_ids: torch.Tensor) -> None:
#         pieces = []
#         for token_id in generated_ids[0].detach().cpu().tolist():
#             idx = int(token_id) - 32001
#             if idx >= 0:
#                 pieces.append(f"<ACT_{idx}>")
#         if pieces:
#             self.prev_hist_actions.append("".join(pieces))

#     def _predict_future_visual_embed(self, image: Image.Image, generated_ids: torch.Tensor) -> torch.Tensor:
#         assert self.lam is not None
#         assert self.future_prompt_projector is not None
#         assert self.future_prompt_norm is not None
#         current_frame = self.image_transform_lam(image).unsqueeze(0).to(self.device)
#         latent_action_indices = _generated_ids_to_latent_indices(generated_ids).to(self.device)

#         with torch.no_grad():
#             if self.cfg.future_uncontrol_strategy == "zero":
#                 latent_action_indices_uncontrol = None
#             elif self.cfg.future_uncontrol_strategy == "current":
#                 video = torch.stack([current_frame[0], current_frame[0]], dim=0).unsqueeze(0)
#                 latent_action_indices_uncontrol = self.lam.vq_encode(video)["indices_uncontrol"].squeeze(0)
#             else:
#                 raise ValueError(f"Unsupported future_uncontrol_strategy: {self.cfg.future_uncontrol_strategy}")

#             future_dino_patches = self.lam.decode_future_patches_from_current(
#                 current_frame,
#                 latent_action_indices,
#                 latent_action_indices_uncontrol,
#             ).squeeze(1)
#             future_dino_patches = _pool_future_dino_patches(future_dino_patches, self.future_prompt_num_tokens)
#             projector_dtype = next(self.future_prompt_projector.parameters()).dtype
#             future_dino_patches = future_dino_patches.to(self.device, dtype=projector_dtype)
#             return self.future_prompt_norm(self.future_prompt_projector(future_dino_patches))

#     def _image_from_obs(self, observation: dict[str, Any]) -> Image.Image:
#         images = []
#         available = sorted(observation.get("observation", {}).keys())
#         for camera_name in self.image_camera_names:
#             camera_obs = observation.get("observation", {}).get(camera_name)
#             if camera_obs is None or "rgb" not in camera_obs:
#                 raise ValueError(
#                     f"Camera `{camera_name}` is missing from RoboTwin observation. "
#                     f"Available cameras: {available}. Set `image_camera_names` to match your fine-tune cameras."
#                 )
#             images.append(Image.fromarray(camera_obs["rgb"].astype(np.uint8)).convert("RGB"))
#         image = _compose_camera_images(images)
#         if self.cfg.center_crop:
#             image = _crop_center(image)
#         return image

#     def _proprio_from_obs(self, observation: dict[str, Any]) -> Optional[torch.Tensor]:
#         if not self.decoder_uses_proprio:
#             return None
#         if "joint_action" not in observation or "vector" not in observation["joint_action"]:
#             raise ValueError("This UniVLA action decoder expects RoboTwin `joint_action/vector` proprio.")
#         proprio = self.proprio_normalizer(observation["joint_action"]["vector"])
#         return torch.from_numpy(proprio).unsqueeze(0).to(self.device, dtype=torch.float32)

#     def _qpos_gripper_indices(self, action_dim: int) -> tuple[int, int]:
#         if self.cfg.left_arm_dim is not None and self.cfg.right_arm_dim is not None:
#             expected = int(self.cfg.left_arm_dim) + int(self.cfg.right_arm_dim) + 2
#             if action_dim != expected:
#                 raise ValueError(f"Expected qpos action dim {expected}, got {action_dim}.")
#             left_gripper_idx = int(self.cfg.left_arm_dim)
#             right_gripper_idx = int(self.cfg.left_arm_dim) + 1 + int(self.cfg.right_arm_dim)
#             return left_gripper_idx, right_gripper_idx

#         arm_dim = (action_dim - 2) // 2
#         return arm_dim, arm_dim + 1 + arm_dim

#     def _gripper_bce_indices(self, action_dim: int) -> list[int]:
#         if self.gripper_indices:
#             indices = [index for index in self.gripper_indices if 0 <= index < action_dim]
#             if indices:
#                 return indices
#         if self.cfg.action_type == "ee" and action_dim == 7:
#             return [6]
#         return list(self._qpos_gripper_indices(action_dim))

#     def _decode_actions(self, image: Image.Image, instruction: str, observation: dict[str, Any]) -> np.ndarray:
#         prompt = self._build_prompt(instruction)
#         inputs = self.processor(prompt, image).to(self.device, dtype=_torch_dtype(self.cfg.torch_dtype))
#         proprio = self._proprio_from_obs(observation)
#         with torch.inference_mode():
#             latent_action, visual_embed, generated_ids = self.vla.predict_latent_action(
#                 **inputs,
#                 unnorm_key=self.cfg.unnorm_key,
#                 do_sample=self.cfg.sample_latent_action,
#                 temperature=self.cfg.temperature,
#                 top_p=self.cfg.top_p,
#             )
#             if self.cfg.use_future_prompt:
#                 future_visual_embed = self._predict_future_visual_embed(image, generated_ids)
#                 visual_embed = torch.cat(
#                     [visual_embed, future_visual_embed.to(device=visual_embed.device, dtype=visual_embed.dtype)],
#                     dim=1,
#                 )
#             pred = self.action_decoder(latent_action, visual_embed, proprio)[0]
#         self._update_history(generated_ids)
#         raw_pred = pred.detach().float().cpu().numpy()
#         actions = self.normalizer(raw_pred.copy())
#         if self.gripper_bce:
#             gripper_indices = self._gripper_bce_indices(actions.shape[-1])
#             close_prob = _sigmoid_np(raw_pred[:, gripper_indices])
#             actions[:, gripper_indices] = np.where(
#                 close_prob >= self.gripper_bce_threshold,
#                 0.0,
#                 1.0,
#             )
#         return actions

#     def _single_arm_delta_to_ee_action(self, action: np.ndarray, observation: dict[str, Any]) -> np.ndarray:
#         if "endpose" not in observation or not observation["endpose"]:
#             raise ValueError("RoboTwin observation must include endpose data for 7D ee mode.")
#         left_pose = np.asarray(observation["endpose"]["left_endpose"], dtype=np.float32)
#         right_pose = np.asarray(observation["endpose"]["right_endpose"], dtype=np.float32)
#         left_gripper = float(observation["endpose"].get("left_gripper", 1.0))
#         right_gripper = float(observation["endpose"].get("right_gripper", 1.0))

#         delta_pos = action[:3] * float(self.cfg.delta_position_scale)
#         delta_rot = action[3:6] * float(self.cfg.delta_rotation_scale)
#         gripper = 1.0 if float(action[6]) >= float(self.cfg.gripper_threshold) else 0.0

#         def apply_delta(pose: np.ndarray) -> np.ndarray:
#             target_pos = pose[:3] + delta_pos
#             target_quat = _normalize_quat(_quat_mul(_axis_angle_to_quat(delta_rot), pose[3:7]))
#             return np.concatenate([target_pos, target_quat]).astype(np.float32)

#         if self.cfg.controlled_arm in {"left", "both"}:
#             left_pose = apply_delta(left_pose)
#             left_gripper = gripper
#         if self.cfg.controlled_arm in {"right", "both"}:
#             right_pose = apply_delta(right_pose)
#             right_gripper = gripper

#         return np.concatenate([left_pose, [left_gripper], right_pose, [right_gripper]]).astype(np.float32)

#     def _postprocess_for_robotwin(self, actions: np.ndarray, observation: dict[str, Any]) -> np.ndarray:
#         if self.cfg.action_type in {"qpos", "qpos_direct"}:
#             self._qpos_policy_step += 1
#             actions = actions.astype(np.float32).copy()
#             left_gripper_idx, right_gripper_idx = self._qpos_gripper_indices(actions.shape[-1])

#             exec_horizon = min(int(self.cfg.exec_horizon), actions.shape[0])
#             raw_left_full = actions[:, left_gripper_idx].copy()
#             raw_right_full = actions[:, right_gripper_idx].copy()
#             raw_left = raw_left_full[:exec_horizon]
#             raw_right = raw_right_full[:exec_horizon]
#             current = observation.get("joint_action", {})
#             cur_left = current.get("left_gripper", float("nan"))
#             cur_right = current.get("right_gripper", float("nan"))
#             close_delay_steps = max(0, int(self.cfg.qpos_gripper_close_delay_steps))
#             if close_delay_steps > 0:
#                 actions[:exec_horizon, left_gripper_idx] = _delay_gripper_close(
#                     raw_left, cur_left, close_delay_steps
#                 )
#                 actions[:exec_horizon, right_gripper_idx] = _delay_gripper_close(
#                     raw_right, cur_right, close_delay_steps
#                 )
#             left_move, right_move = float("nan"), float("nan")
#             if "vector" in current:
#                 qpos = np.asarray(current["vector"], dtype=np.float32)
#                 if qpos.shape[-1] == actions.shape[-1]:
#                     left_move = float(np.linalg.norm(actions[0, :left_gripper_idx] - qpos[:left_gripper_idx]))
#                     right_move = float(
#                         np.linalg.norm(
#                             actions[0, left_gripper_idx + 1:right_gripper_idx]
#                             - qpos[left_gripper_idx + 1:right_gripper_idx]
#                         )
#                     )
#             if self.cfg.qpos_binarize_gripper:
#                 threshold = float(self.cfg.gripper_threshold)
#                 actions[:, left_gripper_idx] = np.where(actions[:, left_gripper_idx] >= threshold, 1.0, 0.0)
#                 actions[:, right_gripper_idx] = np.where(actions[:, right_gripper_idx] >= threshold, 1.0, 0.0)

#             promoted_close = "none"
#             if self.cfg.qpos_promote_future_close:
#                 future_threshold = float(self.cfg.qpos_future_close_threshold)
#                 left_full_min = float(raw_left_full.min())
#                 right_full_min = float(raw_right_full.min())
#                 if left_full_min <= future_threshold and right_full_min <= future_threshold:
#                     if left_full_min <= right_full_min:
#                         actions[:exec_horizon, left_gripper_idx] = 0.0
#                         promoted_close = "left"
#                     else:
#                         actions[:exec_horizon, right_gripper_idx] = 0.0
#                         promoted_close = "right"
#                 elif left_full_min <= future_threshold:
#                     actions[:exec_horizon, left_gripper_idx] = 0.0
#                     promoted_close = "left"
#                 elif right_full_min <= future_threshold:
#                     actions[:exec_horizon, right_gripper_idx] = 0.0
#                     promoted_close = "right"

#             forced_close = "none"
#             if self.cfg.qpos_force_close_on_stall and self._qpos_policy_step >= int(self.cfg.qpos_force_close_min_chunks):
#                 stall_threshold = float(self.cfg.qpos_stall_move_threshold)
#                 gripper_signal_threshold = float(self.cfg.qpos_force_close_gripper_threshold)
#                 left_candidate = (
#                     np.isfinite(left_move)
#                     and left_move <= stall_threshold
#                     and float(raw_left_full.min()) <= gripper_signal_threshold
#                 )
#                 right_candidate = (
#                     np.isfinite(right_move)
#                     and right_move <= stall_threshold
#                     and float(raw_right_full.min()) <= gripper_signal_threshold
#                 )
#                 if left_candidate and right_candidate:
#                     if float(raw_left_full.min()) <= float(raw_right_full.min()):
#                         actions[:, left_gripper_idx] = 0.0
#                         forced_close = "left"
#                     else:
#                         actions[:, right_gripper_idx] = 0.0
#                         forced_close = "right"
#                 elif left_candidate:
#                     actions[:, left_gripper_idx] = 0.0
#                     forced_close = "left"
#                 elif right_candidate:
#                     actions[:, right_gripper_idx] = 0.0
#                     forced_close = "right"

#             return_actions = actions[:exec_horizon].astype(np.float32)
#             split_close_count = 0
#             if self.cfg.qpos_split_gripper_close:
#                 return_actions, split_close_count = _split_gripper_close_actions(
#                     return_actions,
#                     left_gripper_idx,
#                     right_gripper_idx,
#                     cur_left,
#                     cur_right,
#                     float(self.cfg.qpos_split_gripper_close_threshold),
#                     float(self.cfg.qpos_split_gripper_open_threshold),
#                     int(self.cfg.qpos_split_gripper_close_max_per_chunk),
#                 )

#             if self.cfg.debug_gripper or self.cfg.debug_qpos:
#                 left_xyz, right_xyz = None, None
#                 if "endpose" in observation and observation["endpose"]:
#                     left_xyz = np.asarray(observation["endpose"].get("left_endpose", [])[:3], dtype=np.float32)
#                     right_xyz = np.asarray(observation["endpose"].get("right_endpose", [])[:3], dtype=np.float32)
#                 left_xyz_str = "nan,nan,nan" if left_xyz is None or left_xyz.shape[0] != 3 else ",".join(
#                     f"{v:.3f}" for v in left_xyz
#                 )
#                 right_xyz_str = "nan,nan,nan" if right_xyz is None or right_xyz.shape[0] != 3 else ",".join(
#                     f"{v:.3f}" for v in right_xyz
#                 )
#                 active_arm = "left" if left_move >= right_move else "right"
#                 print(
#                     "[UniVLA gripper] "
#                     f"chunk={self._qpos_policy_step} "
#                     f"cur=({float(cur_left):.3f},{float(cur_right):.3f}) "
#                     f"raw_first=({raw_left[0]:.3f},{raw_right[0]:.3f}) "
#                     f"raw_exec_minmax=({raw_left.min():.3f}-{raw_left.max():.3f},"
#                     f"{raw_right.min():.3f}-{raw_right.max():.3f}) "
#                     f"raw_full_min=({raw_left_full.min():.3f},{raw_right_full.min():.3f}) "
#                     f"cmd_first=({actions[0, left_gripper_idx]:.3f},{actions[0, right_gripper_idx]:.3f}) "
#                     f"cmd_exec_min=({return_actions[:, left_gripper_idx].min():.3f},"
#                     f"{return_actions[:, right_gripper_idx].min():.3f}) "
#                     f"move_norm=({left_move:.3f},{right_move:.3f}) "
#                     f"active={active_arm} "
#                     f"ee_xyz=({left_xyz_str};{right_xyz_str}) "
#                     f"mode={'gripper_bce' if self.gripper_bce else 'raw'} "
#                     f"close_delay={close_delay_steps} "
#                     f"split_close={split_close_count} "
#                     f"return_steps={len(return_actions)} "
#                     f"promoted_close={promoted_close} "
#                     f"forced_close={forced_close}",
#                     flush=True,
#                 )
#             return return_actions

#         if actions.shape[-1] == 16:
#             return actions.astype(np.float32)
#         return np.stack([self._single_arm_delta_to_ee_action(action, observation) for action in actions], axis=0)

#     def get_action(self, observation: dict[str, Any]) -> np.ndarray:
#         instruction = observation.get("language") or observation.get("instruction")
#         if instruction is None:
#             raise ValueError("Observation must include `language`; RoboTwin eval() should set it from TASK_ENV.")
#         image = self._image_from_obs(observation)
#         actions = self._decode_actions(image, str(instruction), observation)
#         return self._postprocess_for_robotwin(actions, observation)


# def encode_obs(observation: dict[str, Any]) -> dict[str, Any]:
#     return observation


# def _save_live_frame(
#     model: UniVLARobotWinPolicy,
#     observation: dict[str, Any],
#     step_idx: Optional[int] = None,
# ) -> None:
#     if not model.cfg.live_frame_dir:
#         return
#     camera_obs = observation.get("observation", {}).get(model.cfg.live_frame_camera)
#     if not camera_obs or "rgb" not in camera_obs:
#         return
#     live_dir = Path(model.cfg.live_frame_dir).expanduser()
#     live_dir.mkdir(parents=True, exist_ok=True)
#     image = Image.fromarray(camera_obs["rgb"].astype(np.uint8)).convert("RGB")
#     latest_path = live_dir / model.cfg.live_frame_name
#     tmp_path = live_dir / f".{model.cfg.live_frame_name}.tmp.jpg"
#     image.save(tmp_path, format="JPEG", quality=90)
#     tmp_path.replace(latest_path)


# def get_model(usr_args: dict[str, Any]) -> UniVLARobotWinPolicy:
#     cfg_keys = InferenceConfig.__dataclass_fields__.keys()
#     kwargs = {key: usr_args.get(key) for key in cfg_keys if key in usr_args}
#     kwargs["left_arm_dim"] = usr_args.get("left_arm_dim")
#     kwargs["right_arm_dim"] = usr_args.get("right_arm_dim")
#     cfg = InferenceConfig(**kwargs)
#     return UniVLARobotWinPolicy(cfg)


# def eval(TASK_ENV, model: UniVLARobotWinPolicy, observation: dict[str, Any]):
#     observation = encode_obs(observation)
#     observation["language"] = TASK_ENV.get_instruction()
#     _save_live_frame(model, observation)
#     actions = model.get_action(observation)
#     for action in actions:
#         TASK_ENV.take_action(action.tolist(), action_type=model.cfg.action_type)
#         if getattr(TASK_ENV, "eval_success", False):
#             break
#         observation = TASK_ENV.get_obs()
#         observation["language"] = TASK_ENV.get_instruction()
#         _save_live_frame(model, observation)
#     return observation


# def reset_model(model: Optional[UniVLARobotWinPolicy] = None) -> None:
#     if model is not None:
#         model.reset()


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

    use_future_prompt: bool = False
    future_prompt_num_tokens: Optional[int] = None
    future_uncontrol_strategy: str = "zero"

    action_type: str = "qpos"
    controlled_arm: str = "right"
    delta_position_scale: float = 1.0
    delta_rotation_scale: float = 1.0
    gripper_threshold: float = 0.99
    gripper_bce: bool = False
    gripper_bce_threshold: float = 0.5
    debug_gripper: bool = True
    debug_qpos: bool = True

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
                    future_visual_embed = self.future_visual_pool(future_visual_embed)
                    future_update = self.future_proj(future_visual_embed)
                    future_gate = torch.sigmoid(
                        self.future_gate(torch.cat([visual_embed, future_visual_embed], dim=-1))
                    )
                    visual_embed = self.fusion_norm(visual_embed + future_gate * future_update)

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


def _save_live_future_dino_image(
    image: Image.Image,
    future_dino_patches: Optional[torch.Tensor],
    baseline_dino_patches: Optional[torch.Tensor],
    latent_action_indices: Optional[torch.Tensor],
    live_future_image_path: Optional[str],
    step: int,
    instruction: str,
    future_prompt_used: bool,
    future_prompt_detail: Optional[str] = None,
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
    delta_frame = _dino_patch_delta_to_heatmap(future_dino_patches, baseline_dino_patches, current_frame.size)

    header_height = 96
    canvas = Image.new("RGB", (current_frame.width * 3, current_frame.height + header_height), (0, 0, 0))
    canvas.paste(current_frame, (0, header_height))
    canvas.paste(future_frame, (current_frame.width, header_height))
    canvas.paste(delta_frame, (current_frame.width * 2, header_height))

    draw = ImageDraw.Draw(canvas)
    label = f"step {step} | {instruction[:90]}"
    latent_ids = latent_action_indices.detach().cpu().reshape(-1).tolist()
    draw.text((6, 6), label, fill=(255, 255, 255))
    status = "FUTURE USED BY ACTION DECODER" if future_prompt_used else "FUTURE NOT USED"
    if future_prompt_detail:
        status = f"{status} | {future_prompt_detail}"
    fill = (20, 125, 55) if future_prompt_used else (145, 35, 35)
    _draw_status_badge(draw, 6, 30, status, fill)
    draw.text((6, 58), f"VLM task latent ids: {latent_ids}", fill=(255, 255, 255))
    draw.text((6, 80), "current LAM camera", fill=(255, 255, 255))
    draw.text((current_frame.width + 6, 80), "LAM future DINO from task latent action (PCA RGB)", fill=(255, 255, 255))
    draw.text((current_frame.width * 2 + 6, 80), "task-action effect: ||future - zero-task future||", fill=(255, 255, 255))

    image_format = "JPEG" if live_path.suffix.lower() in {".jpg", ".jpeg"} else "PNG"
    tmp_path = live_path.with_name(f".{live_path.name}.tmp")
    canvas.save(tmp_path, format=image_format)
    tmp_path.replace(live_path)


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
        self.decoder_arch = str(decoder_checkpoint.get("decoder_arch", DECODER_ARCH_LEGACY_CONCAT))
        if self.decoder_arch not in {DECODER_ARCH_LEGACY_CONCAT, DECODER_ARCH_TYPED_DUAL_POOL_GATED}:
            raise ValueError(f"Unsupported action decoder architecture in checkpoint: {self.decoder_arch}")
        checkpoint_lam_camera_name = decoder_checkpoint.get("lam_camera_name")
        self.lam_camera_name = cfg.lam_camera_name or checkpoint_lam_camera_name
        if self.lam_camera_name is not None:
            training_to_eval_camera = {
                "cam_high": "head_camera",
                "cam_left_wrist": "left_camera",
                "cam_right_wrist": "right_camera",
            }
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
        if self.cfg.action_type == "ee" and action_dim == 7:
            return [6]
        return list(self._qpos_gripper_indices(action_dim))

    def _decode_actions(self, images: list[Image.Image], instruction: str, observation: dict[str, Any]) -> np.ndarray:
        prompt = self._build_prompt(instruction)
        proprio = self._proprio_from_obs(observation)
        self._policy_decode_step += 1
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
                    _save_live_future_dino_image(
                        future_prompt_image,
                        future_dino_patches,
                        baseline_future_dino_patches,
                        latent_action_indices_for_viz,
                        self.cfg.live_future_image_path,
                        self._policy_decode_step,
                        instruction,
                        future_prompt_used=True,
                        future_prompt_detail=f"decoder_arch={self.decoder_arch}",
                    )
                else:
                    future_visual_embed = self._predict_future_visual_embed(future_prompt_image, generated_ids)
            pred = self.action_decoder(
                latent_action,
                visual_embed,
                proprio,
                future_visual_embed=future_visual_embed,
            )[0]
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

        if actions.shape[-1] == 16:
            return actions.astype(np.float32)
        return np.stack([self._single_arm_delta_to_ee_action(action, observation) for action in actions], axis=0)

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
