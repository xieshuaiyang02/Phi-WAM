import os

# TensorFlow is imported indirectly by the RLDS pipeline. Suppress noisy Grappler
# cost-estimator warnings for dynamic CropAndResize shapes.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import draccus
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import torch.distributed as dist
import tqdm
from ema_pytorch import EMA
from accelerate import PartialState
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.elastic.multiprocessing.errors import record
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoModelForVision2Seq, AutoProcessor, BitsAndBytesConfig
from transformers import AutoConfig, AutoImageProcessor
from transformers.modeling_outputs import CausalLMOutputWithPast

import wandb
from prismatic.models.backbones.llm.prompting import PurePromptBuilder, VicunaV15ChatPromptBuilder
from prismatic.util.data_utils_siglip import PaddedCollatorForActionPrediction_LIBERO
from prismatic.vla.action_tokenizer import ActionTokenizer
from prismatic.vla.datasets.datasets_siglip import RLDSBatchTransformLIBERO, RLDSBatchTransformLIBERO_withHis, RLDSDataset
from prismatic.vla.datasets.rlds.utils.data_utils import save_dataset_statistics

from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
from prismatic.models.policy.siglip_relevance_gate import DEFAULT_SIGLIP_MODEL_NAME, SigLIPTaskRelevanceGate

# Sane Defaults
os.environ["TOKENIZERS_PARALLELISM"] = "false"


from prismatic.models.policy.transformer_utils import MAPBlock


DECODER_ARCH_TYPED_DUAL_POOL_GATED = "typed_dual_pool_gated_v1"


def parse_camera_names(camera_names: str) -> tuple[str, ...]:
    names = tuple(name.strip() for name in camera_names.split(",") if name.strip())
    if not names:
        raise ValueError("`camera_names` must contain at least one camera name.")
    if len(set(names)) != len(names):
        raise ValueError(f"`camera_names` contains duplicates: {names}")
    return names


class ActionDecoder(torch.nn.Module):
    def __init__(
        self,
        window_size = 12,
        hidden_dim = 512,
        visual_dim = 4096,
        future_gate_init_bias: float = -1.0,
    ):
        super().__init__()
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
        self.future_gate = nn.Sequential(
                                nn.LayerNorm(hidden_dim * 2),
                                nn.Linear(hidden_dim * 2, hidden_dim),
                                nn.GELU(),
                                nn.Linear(hidden_dim, hidden_dim),
                    )
        nn.init.constant_(self.future_gate[-1].bias, future_gate_init_bias)
        self.fusion_norm = nn.LayerNorm(hidden_dim)

        self.proj = nn.Sequential(
                                nn.Linear(hidden_dim, 7 * window_size),
                                nn.Tanh(),
                    )

    def forward(self, latent_action_tokens, current_visual_embed, future_visual_embed=None, return_info=False):
        decoder_info = {}
        if current_visual_embed.dim() != 3:
            raise ValueError(f"current_visual_embed must be [B, N, H], got {tuple(current_visual_embed.shape)}.")
        current_visual_embed = current_visual_embed + self.current_visual_type.to(
            device=current_visual_embed.device,
            dtype=current_visual_embed.dtype,
        )
        current_visual_embed = self.current_visual_pool(current_visual_embed)
        if current_visual_embed.dim() != 2:
            raise ValueError(f"current visual summary must be [B, H], got {tuple(current_visual_embed.shape)}.")

        visual_embed = current_visual_embed
        if future_visual_embed is not None:
            if future_visual_embed.dim() != 3:
                raise ValueError(f"future_visual_embed must be [B, N, H], got {tuple(future_visual_embed.shape)}.")
            future_visual_embed = future_visual_embed + self.future_visual_type.to(
                device=future_visual_embed.device,
                dtype=future_visual_embed.dtype,
            )
            future_visual_embed = self.future_visual_pool(future_visual_embed)
            if future_visual_embed.shape != current_visual_embed.shape:
                raise ValueError(
                    f"future visual summary {tuple(future_visual_embed.shape)} must match current "
                    f"{tuple(current_visual_embed.shape)}."
                )
            future_update = self.future_proj(future_visual_embed)
            future_gate = torch.sigmoid(
                self.future_gate(torch.cat([current_visual_embed, future_visual_embed], dim=-1))
            )
            decoder_info["future_gate"] = future_gate
            visual_embed = self.fusion_norm(current_visual_embed + future_gate * future_update)
            if visual_embed.shape != current_visual_embed.shape:
                raise ValueError(f"fused visual summary must be [B, H], got {tuple(visual_embed.shape)}.")

        latent_action_tokens = latent_action_tokens[:, -4:]
        action_token = self.latent_action_pool(latent_action_tokens, init_embed = visual_embed)

        action = self.proj(action_token)

        if return_info:
            return action, decoder_info
        return action

class Wrapped_Model(torch.nn.Module):
    def __init__(
        self,
        vla,
        freeze_vla = False,
        window_size = 12,
        use_future_prompt: bool = False,
        future_prompt_num_tokens: Optional[int] = None,
        future_dino_dim: int = 768,
        future_prompt_dropout_prob: float = 0.1,
        future_prompt_shuffle_prob: float = 0.0,
        future_gate_loss_coef: float = 0.02,
        future_gate_min: float = 0.2,
        future_gate_max: float = 0.9,
        future_gate_tau: float = 0.25,
        future_gate_init_bias: float = -1.0,
        num_cameras: int = 1,
        multi_image: bool = False,
        use_siglip_relevance_gate: bool = False,
        siglip_model_name: str = DEFAULT_SIGLIP_MODEL_NAME,
        freeze_siglip: bool = True,
        siglip_relevance_alpha_init: float = 0.1,
        siglip_relevance_mode: str = "residual",
        siglip_relevance_temperature: float = 4.0,
        siglip_relevance_normalize: bool = True,
        siglip_relevance_centered: bool = True,
        siglip_gate_sparse_coef: float = 0.0,
    ):
        super().__init__()
        self.vla = vla
        self.window_size = window_size
        self.use_future_prompt = use_future_prompt
        self.future_prompt_dropout_prob = future_prompt_dropout_prob
        self.future_prompt_shuffle_prob = future_prompt_shuffle_prob
        self.future_gate_loss_coef = future_gate_loss_coef
        self.future_gate_min = future_gate_min
        self.future_gate_max = future_gate_max
        self.future_gate_tau = future_gate_tau
        self.use_siglip_relevance_gate = bool(use_siglip_relevance_gate)
        self.siglip_gate_sparse_coef = siglip_gate_sparse_coef
        self.num_cameras = int(num_cameras) if multi_image else 1
        self.multi_image = bool(multi_image and self.num_cameras > 1)
        if self.use_siglip_relevance_gate and not self.use_future_prompt:
            raise ValueError("`use_siglip_relevance_gate=True` requires `use_future_prompt=True`.")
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
            window_size=window_size,
            visual_dim=hidden_dim,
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
            self.siglip_relevance_gate = (
                SigLIPTaskRelevanceGate(
                    siglip_model_name=siglip_model_name,
                    freeze_siglip=freeze_siglip,
                    alpha_init=siglip_relevance_alpha_init,
                    relevance_mode=siglip_relevance_mode,
                    relevance_temperature=siglip_relevance_temperature,
                    normalize_relevance_logits=siglip_relevance_normalize,
                    centered_modulation=siglip_relevance_centered,
                    local_files_only=True,
                )
                if self.use_siglip_relevance_gate
                else None
            )
        else:
            self.siglip_relevance_gate = None

        if freeze_vla:
            self.vla.requires_grad_(False)

    def _base_vla(self):
        return self.vla.get_base_model() if hasattr(self.vla, "get_base_model") else self.vla

    def encode_visual_embeddings(self, pixel_values: torch.Tensor) -> torch.Tensor:
        base_vla = self._base_vla()
        if pixel_values.dim() == 4:
            patch_features = base_vla.vision_backbone(pixel_values)
            return base_vla.projector(patch_features)
        if pixel_values.dim() != 5:
            raise ValueError(f"Expected pixel_values with 4 or 5 dims, got {tuple(pixel_values.shape)}.")

        bsz, num_cameras, channels, height, width = pixel_values.shape
        if not self.multi_image or num_cameras != self.num_cameras:
            raise ValueError(
                f"Expected {self.num_cameras} independent camera views, got {num_cameras}."
            )
        flat_pixels = pixel_values.reshape(bsz * num_cameras, channels, height, width)
        patch_features = base_vla.vision_backbone(flat_pixels)
        projected = base_vla.projector(patch_features)
        projected = projected.reshape(bsz, num_cameras, projected.shape[1], projected.shape[2])
        projected = projected + self.camera_embedding.to(device=projected.device, dtype=projected.dtype)
        return projected.flatten(1, 2)

    def vla_forward_with_visual_embeddings(self, batch, visual_embeddings: torch.Tensor):
        base_vla = self._base_vla()
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        labels = batch["labels"]
        input_embeddings = base_vla.get_input_embeddings()(input_ids)
        visual_attention_mask = torch.ones(
            visual_embeddings.shape[:2], dtype=attention_mask.dtype, device=attention_mask.device
        )
        visual_labels = torch.full(
            visual_embeddings.shape[:2], -100, dtype=labels.dtype, device=labels.device
        )
        multimodal_embeddings = torch.cat(
            [input_embeddings[:, :1], visual_embeddings, input_embeddings[:, 1:]], dim=1
        )
        multimodal_attention_mask = torch.cat(
            [attention_mask[:, :1], visual_attention_mask, attention_mask[:, 1:]], dim=1
        )
        multimodal_labels = torch.cat(
            [labels[:, :1], visual_labels, labels[:, 1:]], dim=1
        )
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
            # Previous path:
            # future_projected_patch_embeddings = self.build_future_prompt_embeddings(batch)
            future_projected_patch_embeddings, future_prompt_info = self.build_future_prompt_embeddings(batch)
            future_projected_patch_embeddings, future_prompt_regularization = self.regularize_future_prompt_embeddings(
                future_projected_patch_embeddings
            )
            future_prompt_regularization.update(future_prompt_info)
            if self.multi_image:
                visual_embeddings = self.encode_visual_embeddings(batch["pixel_values"])
                vla_output = self.vla_forward_with_visual_embeddings(batch, visual_embeddings)
            else:
                vla_output = self.vla(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    pixel_values=batch["pixel_values"],
                    labels=batch["labels"],
                    output_hidden_states=True,
                )
        loss, loss_one_step, latent_action_tokens, action_info = self.action_decoder_forward(
            batch, vla_output, future_projected_patch_embeddings, future_prompt_regularization
        )

        return vla_output, loss, loss_one_step, latent_action_tokens, action_info

    def build_future_prompt_embeddings(self, batch):
        if not self.use_future_prompt or "future_dino_patches" not in batch:
            return None, {}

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
            future_dino_patches = F.adaptive_avg_pool2d(
                future_dino_patches, (target_side, target_side)
            )
            future_dino_patches = future_dino_patches.flatten(2).transpose(1, 2)

        if future_dino_patches.dim() != 3:
            raise ValueError(f"future_dino_patches must be [B, Nd, D], got {tuple(future_dino_patches.shape)}.")

        # Previous future-only projection path:
        # future_prompt_embeddings = self.future_prompt_projector(future_dino_patches)
        # return self.future_prompt_norm(future_prompt_embeddings)
        future_prompt_embeddings = self.future_prompt_projector(future_dino_patches)
        future_prompt_info = {}
        if self.use_siglip_relevance_gate:
            if "siglip_pixel_values" not in batch or "instruction" not in batch:
                raise ValueError(
                    "`use_siglip_relevance_gate=True` requires `siglip_pixel_values` and `instruction` in the batch."
                )
            future_prompt_embeddings, task_relevance = self.siglip_relevance_gate(
                image=batch["siglip_pixel_values"],
                instruction=batch["instruction"],
                future_dino_patches=future_dino_patches,
                future_features=future_prompt_embeddings,
            )
            future_prompt_info["task_relevance"] = task_relevance
            if task_relevance.shape != future_dino_patches.shape[:2] + (1,):
                raise ValueError(
                    f"task_relevance must be [B, Nd, 1], got {tuple(task_relevance.shape)} for "
                    f"future_dino_patches={tuple(future_dino_patches.shape)}."
                )
        if future_prompt_embeddings.shape[:2] != future_dino_patches.shape[:2]:
            raise ValueError(
                f"future_task must be [B, Nd, H], got {tuple(future_prompt_embeddings.shape)} for "
                f"future_dino_patches={tuple(future_dino_patches.shape)}."
            )
        return self.future_prompt_norm(future_prompt_embeddings), future_prompt_info

    def regularize_future_prompt_embeddings(self, future_prompt_embeddings):
        regularization_info = {
            "dropped": False,
            "shuffle_mask": None,
            "permutation": None,
        }
        if future_prompt_embeddings is None or not self.training:
            return future_prompt_embeddings, regularization_info

        bsz = future_prompt_embeddings.shape[0]
        if self.future_prompt_dropout_prob > 0:
            drop_future = torch.rand((), device=future_prompt_embeddings.device) < self.future_prompt_dropout_prob
            if drop_future:
                regularization_info["dropped"] = True
                return None, regularization_info

        if self.future_prompt_shuffle_prob > 0 and bsz > 1:
            shuffle_mask = torch.rand(bsz, device=future_prompt_embeddings.device) < self.future_prompt_shuffle_prob
            if shuffle_mask.any():
                permutation = torch.randperm(bsz, device=future_prompt_embeddings.device)
                shuffled_embeddings = future_prompt_embeddings[permutation]
                future_prompt_embeddings = torch.where(
                    shuffle_mask[:, None, None],
                    shuffled_embeddings,
                    future_prompt_embeddings,
                )
                regularization_info["shuffle_mask"] = shuffle_mask
                regularization_info["permutation"] = permutation

        return future_prompt_embeddings, regularization_info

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

    def build_future_gate_targets(self, batch, future_prompt_regularization):
        if (
            not self.use_future_prompt
            or future_prompt_regularization.get("dropped", False)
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

        shuffle_mask = future_prompt_regularization.get("shuffle_mask")
        permutation = future_prompt_regularization.get("permutation")
        if shuffle_mask is not None and permutation is not None:
            shuffled_patches = future_dino_patches[permutation]
            future_dino_patches = torch.where(
                shuffle_mask[:, None, None],
                shuffled_patches,
                future_dino_patches,
            )

        future_error = F.mse_loss(future_dino_patches, future_dino_targets, reduction="none").mean(dim=(1, 2))
        quality = torch.exp(-future_error / max(self.future_gate_tau, 1e-6)).clamp(0.0, 1.0)
        gate_target = self.future_gate_min + (self.future_gate_max - self.future_gate_min) * quality
        return {
            "gate_target": gate_target.detach(),
            "future_error": future_error.detach(),
            "future_quality": quality.detach(),
        }

    def visual_prompt_token_count(self, batch):
        return self._base_vla().vision_backbone.featurizer.patch_embed.num_patches * self.num_cameras

    def action_prediction_logits(self, vla_output):
        # The first original text token is predicted by the final visual-token position.
        # This slice therefore aligns exactly with batch labels[:, 1:] for either one or many views.
        visual_token_count = self.visual_prompt_token_count(None)
        return vla_output.logits[:, visual_token_count:-1]

    def action_decoder_forward(
        self,
        batch,
        vla_output,
        future_projected_patch_embeddings=None,
        future_prompt_regularization=None,
    ):
        future_prompt_regularization = future_prompt_regularization or {}
        visual_prompt_token_count = self.visual_prompt_token_count(batch)
        final_hidden = vla_output.hidden_states[-1]
        if self.multi_image:
            visual_embed = final_hidden[:, 1:1 + visual_prompt_token_count].to(torch.float)
            latent_tokens = torch.cat(
                [final_hidden[:, :1], final_hidden[:, 1 + visual_prompt_token_count:]], dim=1
            )
        else:
            visual_embed = final_hidden[:, :visual_prompt_token_count].to(torch.float)
            latent_tokens = final_hidden[:, visual_prompt_token_count:]
        future_visual_embed = None
        if future_projected_patch_embeddings is not None:
            future_visual_embed = future_projected_patch_embeddings.to(
                device=visual_embed.device,
                dtype=visual_embed.dtype,
            )
        action_gt = batch["labels"].to(latent_tokens.device)
        mask = action_gt > 32000

        latent_action_tokens = []
        for idx, per_sample_latent_tokens in enumerate(latent_tokens):
            per_sample_latent_action_tokens = per_sample_latent_tokens[mask[idx], :]
            latent_action_tokens.append(per_sample_latent_action_tokens)
        latent_action_tokens = torch.stack(latent_action_tokens).to(torch.float)

        pred_action, decoder_info = self.action_decoder(
            latent_action_tokens,
            visual_embed,
            future_visual_embed,
            return_info=True,
        )
        pred_action = pred_action.reshape(-1, self.window_size, 7)
        loss = torch.nn.functional.l1_loss(pred_action, batch['actions'], reduction='none')
        loss_one_step = loss[:,0].mean()
        action_l1_loss = loss.mean()

        action_info = {
            "action_l1_loss": action_l1_loss.detach(),
        }
        total_loss = action_l1_loss
        task_relevance = future_prompt_regularization.get("task_relevance")
        if task_relevance is not None:
            relevance_detached = task_relevance.detach()
            action_info.update(
                {
                    "task_relevance_mean": relevance_detached.mean(),
                    "task_relevance_min": relevance_detached.min(),
                    "task_relevance_max": relevance_detached.max(),
                    "task_relevance_span": relevance_detached.max() - relevance_detached.min(),
                    "siglip_alpha": self.siglip_relevance_gate.alpha.detach().float(),
                }
            )
            if not future_prompt_regularization.get("dropped", False) and self.siglip_gate_sparse_coef > 0:
                # Optional regularizer; default is 0.0, preserving the original objective.
                siglip_sparse_loss = task_relevance.mean()
                total_loss = total_loss + self.siglip_gate_sparse_coef * siglip_sparse_loss
                action_info["siglip_sparse_loss"] = siglip_sparse_loss.detach()
        gate_targets = self.build_future_gate_targets(batch, future_prompt_regularization)
        future_gate = decoder_info.get("future_gate")
        if future_gate is not None:
            # Keep the detached per-sample/channel gate available to held-out
            # diagnostic collectors without retaining the training graph.
            action_info["future_gate_values"] = future_gate.detach()
        if gate_targets is not None and future_gate is not None:
            gate_target = gate_targets["gate_target"].to(future_gate.device, dtype=future_gate.dtype)
            gate_loss = F.mse_loss(future_gate, gate_target[:, None].expand_as(future_gate))
            total_loss = total_loss + self.future_gate_loss_coef * gate_loss
            action_info.update(
                {
                    "future_gate_loss": gate_loss.detach(),
                    "future_gate_mean": future_gate.detach().mean(),
                    "future_gate_target_mean": gate_target.detach().mean(),
                    "future_error_mean": gate_targets["future_error"].mean(),
                    "future_quality_mean": gate_targets["future_quality"].mean(),
                }
            )

        return total_loss, loss_one_step, latent_action_tokens, action_info



@dataclass
class FinetuneConfig:
    # fmt: off
    vla_path: str = "openvla/openvla-7b"                            # Local checkpoint path or Hugging Face model ID
    lam_path: str = "latent_action_model/logs/task_centric_lam_stage2/epoch=0-step=200000.ckpt"
    # Directory Paths
    data_root_dir: Path = Path("data/modified_libero_rlds")         # Path to Open-X dataset directory
    dataset_name: str = "libero_spatial_no_noops"                   # Name of fine-tuning dataset (e.g., `droid_wipe`)
    run_root_dir: Path = Path("runs")                               # Path to directory to store logs & checkpoints
    adapter_tmp_dir: Path = Path("adapter-tmp")                     # Temporary directory for LoRA weights before fusing

    # Fine-tuning Parameters
    batch_size: int = 8                                             # Fine-tuning batch size
    max_steps: int = 30000                                          # Max number of fine-tuning steps
    save_steps: int = 30000                                         # Interval for checkpoint saving
    learning_rate: float = 3.5e-4                                   # Fine-tuning learning rate
    grad_accumulation_steps: int = 2                                # Gradient accumulation steps
    image_aug: bool = True                                          # Whether to train with image augmentations
    shuffle_buffer_size: int = 16000                                # Dataloader shuffle buffer size (can reduce if OOM)
    save_latest_checkpoint_only: bool = True                        # Whether to save only one checkpoint per run and
                                                                    #   continually overwrite the latest checkpoint
                                                                    #   (If False, saves all checkpoints)
    # LAM setting
    codebook_size: int = 16
    lam_model_dim: int = 768
    lam_latent_dim: int = 128
    lam_patch_size: int = 14
    lam_enc_blocks: int = 12
    lam_dec_blocks: int = 12
    lam_num_heads: int = 12
    window_size: int = 12
    multi_image: bool = True                                        # Independent visual-token stream per camera
    camera_names: str = "primary,wrist"                             # RLDS image suffixes, in stable token order
    lam_camera_name: str = "primary"                                # The pretrained LAM remains single-view
    use_future_prompt: bool = True
    future_prompt_num_tokens: Optional[int] = None
    future_prompt_dropout_prob: float = 0.1
    future_prompt_shuffle_prob: float = 0.0
    future_gate_loss_coef: float = 0.02
    future_gate_min: float = 0.2
    future_gate_max: float = 0.9
    future_gate_tau: float = 0.25
    future_gate_init_bias: float = -1.0
    use_siglip_relevance_gate: bool = False
    siglip_model_name: str = DEFAULT_SIGLIP_MODEL_NAME
    freeze_siglip: bool = True
    siglip_relevance_alpha_init: float = 0.1
    siglip_relevance_mode: str = "residual"
    siglip_relevance_temperature: float = 4.0
    siglip_relevance_normalize: bool = True
    siglip_relevance_centered: bool = True
    siglip_gate_sparse_coef: float = 0.0
        
    # LoRA Arguments
    freeze_vla: bool = False
    use_lora: bool = True                                           # Whether to use LoRA fine-tuning
    lora_rank: int = 32                                             # Rank of LoRA weight matrix
    lora_dropout: float = 0.0                                       # Dropout applied to LoRA weights
    use_quantization: bool = False                                  # Whether to 4-bit quantize VLA for LoRA fine-tuning
                                                                    #   => CAUTION: Reduces memory but hurts performance

    # Tracking Parameters
    wandb_project: str = "fientune-LIBERO"                          # Name of W&B project to log to (use default!)
    wandb_entity: str = "opendrivelab"                              # Name of entity to log under
    wandb_mode: str = "offline"                                      # "offline", "online", or "disabled"
    run_id_note: Optional[str] = None                               # Extra note for logging, Weights & Biases



@record
@draccus.wrap()
def finetune(cfg: FinetuneConfig) -> None:
    print(f"Fine-tuning OpenVLA Model `{cfg.vla_path}` on `{cfg.dataset_name}`")

    camera_names = parse_camera_names(cfg.camera_names)
    if cfg.lam_camera_name not in camera_names:
        raise ValueError(
            f"lam_camera_name `{cfg.lam_camera_name}` must be included in camera_names={camera_names}."
        )
    if cfg.multi_image and len(camera_names) < 2:
        raise ValueError("`multi_image=True` requires at least two camera names.")
    if not cfg.multi_image and len(camera_names) != 1:
        raise ValueError("`multi_image=False` requires exactly one camera name.")

    # [Validate] Ensure GPU Available & Set Device / Distributed Context
    assert torch.cuda.is_available(), "Fine-tuning assumes at least one GPU is available!"
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    distributed_state = PartialState()
    torch.cuda.set_device(device_id := distributed_state.local_process_index)
    torch.cuda.empty_cache()

    # Configure Unique Experiment ID & Log Directory
    exp_id = (
        f"{cfg.vla_path.split('/')[-1]}+{cfg.dataset_name}"
        f"+b{cfg.batch_size * cfg.grad_accumulation_steps}"
        f"+lr-{cfg.learning_rate}"
    )
    if cfg.use_lora:
        exp_id += f"+lora-r{cfg.lora_rank}+dropout-{cfg.lora_dropout}"
    if cfg.use_quantization:
        exp_id += "+q-4bit"
    if cfg.run_id_note is not None:
        exp_id += f"--{cfg.run_id_note}"
    if cfg.image_aug:
        exp_id += "--image_aug"
    if cfg.multi_image:
        exp_id += "+multi-image-" + "-".join(camera_names)

    exp_id += f'=w-LowLevelDecoder-ws-{cfg.window_size}'
    if cfg.use_siglip_relevance_gate and not cfg.use_future_prompt:
        raise ValueError("`use_siglip_relevance_gate=True` requires `use_future_prompt=True`.")
    if cfg.use_future_prompt:
        exp_id += f"+{DECODER_ARCH_TYPED_DUAL_POOL_GATED}"
        if cfg.future_prompt_dropout_prob > 0:
            exp_id += f"+fdrop-{cfg.future_prompt_dropout_prob}"
        if cfg.future_prompt_shuffle_prob > 0:
            exp_id += f"+fshuffle-{cfg.future_prompt_shuffle_prob}"
        if cfg.future_gate_loss_coef > 0:
            exp_id += f"+fgate-{cfg.future_gate_loss_coef}"
        if cfg.use_siglip_relevance_gate:
            exp_id += "+siglip-relevance"
            if cfg.siglip_gate_sparse_coef > 0:
                exp_id += f"+siglip-sparse-{cfg.siglip_gate_sparse_coef}"
   
    # Start =>> Build Directories
    run_dir, adapter_dir = cfg.run_root_dir / exp_id, cfg.adapter_tmp_dir / exp_id
    os.makedirs(run_dir, exist_ok=True)

    # Quantization Config =>> only if LoRA fine-tuning
    quantization_config = None
    if cfg.use_quantization:
        assert cfg.use_lora, "Quantized training only supported for LoRA fine-tuning!"
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
        )

    # Register OpenVLA model to HF Auto Classes (not needed if the model is on HF Hub)
    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)

    # Load OpenVLA Processor and Model using HF AutoClasses
    processor = AutoProcessor.from_pretrained(cfg.vla_path, trust_remote_code=True)
    vla = AutoModelForVision2Seq.from_pretrained(
        cfg.vla_path,
        torch_dtype=torch.bfloat16,
        quantization_config=quantization_config,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )


    # Device Placement =>> note that BitsAndBytes automatically handles for quantized training
    if cfg.use_quantization:
        vla = prepare_model_for_kbit_training(vla)
    else:
        vla = vla.to(device_id)

    # [LoRA] Wrap Model w/ PEFT `LoraConfig` =>> by default we set `target_modules=all-linear`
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

    # Create Action Tokenizer
    action_tokenizer = ActionTokenizer(processor.tokenizer)

    wrapped_model = Wrapped_Model(
        vla=vla,
        freeze_vla=cfg.freeze_vla,
        window_size=cfg.window_size,
        use_future_prompt=cfg.use_future_prompt,
        future_prompt_num_tokens=cfg.future_prompt_num_tokens,
        future_prompt_dropout_prob=cfg.future_prompt_dropout_prob,
        future_prompt_shuffle_prob=cfg.future_prompt_shuffle_prob,
        future_gate_loss_coef=cfg.future_gate_loss_coef,
        future_gate_min=cfg.future_gate_min,
        future_gate_max=cfg.future_gate_max,
        future_gate_tau=cfg.future_gate_tau,
        future_gate_init_bias=cfg.future_gate_init_bias,
        num_cameras=len(camera_names),
        multi_image=cfg.multi_image,
        use_siglip_relevance_gate=cfg.use_siglip_relevance_gate,
        siglip_model_name=cfg.siglip_model_name,
        freeze_siglip=cfg.freeze_siglip,
        siglip_relevance_alpha_init=cfg.siglip_relevance_alpha_init,
        siglip_relevance_mode=cfg.siglip_relevance_mode,
        siglip_relevance_temperature=cfg.siglip_relevance_temperature,
        siglip_relevance_normalize=cfg.siglip_relevance_normalize,
        siglip_relevance_centered=cfg.siglip_relevance_centered,
        siglip_gate_sparse_coef=cfg.siglip_gate_sparse_coef,
    ).to(device_id)

    
    trainable_total_params = sum(p.numel() for p in wrapped_model.parameters() if p.requires_grad)
    if distributed_state.is_main_process:
        print('Total Trainable Params: ', trainable_total_params)
        siglip_trainable = [
            (name, param.numel())
            for name, param in wrapped_model.named_parameters()
            if param.requires_grad and "siglip" in name
        ]
        if siglip_trainable:
            print("SigLIP relevance gate trainable params:", siglip_trainable)
    # Wrap VLA in PyTorch DDP Wrapper for Multi-GPU Training
    wrapped_model = DDP(wrapped_model, device_ids=[device_id], find_unused_parameters=True, gradient_as_bucket_view=True)
    

    # Create Optimizer =>> note that we default to a simple constant learning rate!
    trainable_params = [param for param in wrapped_model.parameters() if param.requires_grad]
    optimizer = AdamW(trainable_params, lr=cfg.learning_rate, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size = int(cfg.max_steps * 0.8), gamma=0.1)

        
    from latent_action_model.genie.modules.lam import ControllableDINOLatentActionModel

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

    lam_ckpt = torch.load(cfg.lam_path, map_location="cpu")['state_dict']
    new_ckpt = {}
    for key in lam_ckpt.keys():
        new_ckpt[key.replace("lam.", "")] = lam_ckpt[key]

    latent_action_model.load_state_dict(new_ckpt, strict=True)
    latent_action_model = latent_action_model.to(device_id).eval()
    
    batch_transform = RLDSBatchTransformLIBERO_withHis(
        latent_action_model,
        processor.tokenizer,
        image_transform=processor.image_processor.apply_transform,
        image_transform_lam=transforms.ToTensor(),
        prompt_builder_fn=PurePromptBuilder if "v01" not in cfg.vla_path else VicunaV15ChatPromptBuilder,
        window_size=cfg.window_size,
        use_future_prompt=cfg.use_future_prompt,
        camera_names=camera_names,
        lam_camera_name=cfg.lam_camera_name,
        multi_image=cfg.multi_image,
        siglip_image_transform=(
            wrapped_model.module.siglip_relevance_gate.preprocess_image
            if cfg.use_siglip_relevance_gate
            else None
        ),
    )
    

    vla_dataset = RLDSDataset(
        cfg.data_root_dir,
        cfg.dataset_name,
        batch_transform,
        resize_resolution=tuple(wrapped_model.module.vla.config.image_sizes),
        shuffle_buffer_size=cfg.shuffle_buffer_size,
        image_aug=cfg.image_aug,
        window_size=cfg.window_size + 1,        # for constructing history latent actions
        training_phase='post-training',
        load_camera_views=camera_names,
    )

    # [Important] Save Dataset Statistics =>> used to de-normalize actions for inference!
    if distributed_state.is_main_process:
        save_dataset_statistics(vla_dataset.dataset_statistics, run_dir)

    # Create Collator and DataLoader
    collator = PaddedCollatorForActionPrediction_LIBERO(
        processor.tokenizer.model_max_length, processor.tokenizer.pad_token_id, padding_side="right"
    )
    dataloader = DataLoader(
        vla_dataset,
        batch_size=cfg.batch_size,
        sampler=None,
        collate_fn=collator,
        num_workers=0,  # Important =>> Set to 0 if using RLDS; TFDS rolls its own parallelism!
    )

    # Initialize Logging =>> W&B. Keep training alive on clusters without network access.
    wandb_run = None
    if distributed_state.is_main_process and cfg.wandb_mode.lower() != "disabled":
        try:
            wandb_run = wandb.init(
                entity=cfg.wandb_entity,
                project=cfg.wandb_project,
                name=f"ft+{exp_id}",
                mode=cfg.wandb_mode,
                settings=wandb.Settings(init_timeout=30),
            )
        except Exception as exc:
            print(f"W&B init failed ({exc}); continuing without W&B logging.")

    # Deque to store recent train metrics (used for computing smoothened metrics for gradient accumulation)
    recent_losses = deque(maxlen=cfg.grad_accumulation_steps)
    recent_action_accuracies = deque(maxlen=cfg.grad_accumulation_steps)
    current_step = 0
    micro_batch_count = 0

    # Train!
    with tqdm.tqdm(total=cfg.max_steps, leave=False) as progress:
        wrapped_model.train()
        optimizer.zero_grad()
        while current_step < cfg.max_steps:
            for batch in dataloader:
                batch["input_ids"] = batch["input_ids"].to(device_id)
                batch["attention_mask"] = batch["attention_mask"].to(device_id)
                batch["labels"] = batch["labels"].to(device_id)
                batch["pixel_values"] = batch["pixel_values"].to(torch.bfloat16).to(device_id)
                batch['actions'] = batch['actions'].to(device_id)
                batch['latent_action_idx'] = batch['latent_action_idx'].to(device_id)
                if "future_dino_patches" in batch:
                    batch["future_dino_patches"] = batch["future_dino_patches"].to(device_id)
                if "future_dino_targets" in batch:
                    batch["future_dino_targets"] = batch["future_dino_targets"].to(device_id)
                if "siglip_pixel_values" in batch:
                    batch["siglip_pixel_values"] = batch["siglip_pixel_values"].to(device_id)

                # Forward pass
                output, act_loss, loss_one_step, latent_action_proj, action_info = wrapped_model(batch)
                loss = act_loss if cfg.freeze_vla else act_loss + output.loss
                if (
                    distributed_state.is_main_process
                    and cfg.use_siglip_relevance_gate
                    and current_step < 3
                    and "task_relevance_mean" in action_info
                ):
                    print(
                        "[SigLIP relevance] "
                        f"step={current_step} "
                        f"mean={action_info['task_relevance_mean'].item():.4f} "
                        f"min={action_info['task_relevance_min'].item():.4f} "
                        f"max={action_info['task_relevance_max'].item():.4f} "
                        f"span={action_info['task_relevance_span'].item():.4f} "
                        f"alpha={action_info['siglip_alpha'].item():.4f}"
                    )

                # Backward pass
                normalized_loss = loss / cfg.grad_accumulation_steps
                normalized_loss.backward()
                micro_batch_count += 1

                # Compute Accuracy and L1 Loss for Logging
                action_logits = wrapped_model.module.action_prediction_logits(output)
                action_preds = action_logits.argmax(dim=2)
                action_gt = batch["labels"][:, 1:].to(action_preds.device)
                mask = action_gt > 32000

                correct_preds = (action_preds == action_gt) & mask
                action_accuracy = correct_preds.sum().float() / mask.sum().clamp(min=1).float()

                # Store recent train metrics
                recent_losses.append(loss.item())
                recent_action_accuracies.append(action_accuracy.item())

                if micro_batch_count % cfg.grad_accumulation_steps != 0:
                    continue

                torch.nn.utils.clip_grad_norm_(wrapped_model.parameters(), max_norm=1.)
                optimizer.step()
                optimizer.zero_grad()
                scheduler.step()
                current_step += 1
                progress.update()
                progress.set_description(
                    f"step {current_step} | loss {loss.item():.4f} | action_loss {act_loss.item():.4f} "
                    f"| acc {action_accuracy.item():.4f}"
                )

                smoothened_loss = sum(recent_losses) / len(recent_losses)
                smoothened_action_accuracy = sum(recent_action_accuracies) / len(recent_action_accuracies)

                # Push Metrics to W&B (every 5 gradient steps)
                if distributed_state.is_main_process and wandb_run is not None and current_step % 5 == 0:
                    log_payload = {
                        "train_loss": smoothened_loss,
                        "latent_action_accuracy": smoothened_action_accuracy,
                        "action_loss": action_info.get("action_l1_loss", act_loss.detach()).item(),
                        "decoder_loss": act_loss.item(),
                        "action_loss_1step": loss_one_step.item(),
                        "lr": optimizer.state_dict()['param_groups'][0]['lr'],
                    }
                    for key in (
                        "future_gate_loss",
                        "future_gate_mean",
                        "future_gate_target_mean",
                        "future_error_mean",
                        "future_quality_mean",
                        "task_relevance_mean",
                        "task_relevance_min",
                        "task_relevance_max",
                        "task_relevance_span",
                        "siglip_alpha",
                        "siglip_sparse_loss",
                    ):
                        if key in action_info:
                            log_payload[key] = action_info[key].item()
                    wandb.log(log_payload, step=current_step)

                # Save Model Checkpoint =>> by default, only keeps the latest checkpoint, continually overwriting it!
                if current_step > 0 and current_step % cfg.save_steps == 0:
                    if distributed_state.is_main_process:
                        print(f"Saving Model Checkpoint for Step {current_step}")

                        # If LoRA, we first save adapter weights, then merge into full model; otherwise, default save!
                        save_dir = adapter_dir if cfg.use_lora else run_dir

                        # Save Processor & Weights
                        if not cfg.freeze_vla:
                            processor.save_pretrained(run_dir)
                            wrapped_model.module.vla.save_pretrained(save_dir)

                        # Save low-level policy
                        decoder_checkpoint = {
                            "decoder_arch": DECODER_ARCH_TYPED_DUAL_POOL_GATED,
                            "action_decoder": wrapped_model.module.action_decoder.state_dict(),
                            "multi_image": wrapped_model.module.multi_image,
                            "num_cameras": wrapped_model.module.num_cameras,
                            "camera_names": list(camera_names),
                            "lam_camera_name": cfg.lam_camera_name,
                            "use_future_prompt": cfg.use_future_prompt,
                            "window_size": cfg.window_size,
                            "future_prompt_dropout_prob": cfg.future_prompt_dropout_prob,
                            "future_prompt_shuffle_prob": cfg.future_prompt_shuffle_prob,
                            "future_gate_loss_coef": cfg.future_gate_loss_coef,
                            "future_gate_min": cfg.future_gate_min,
                            "future_gate_max": cfg.future_gate_max,
                            "future_gate_tau": cfg.future_gate_tau,
                            "future_gate_init_bias": cfg.future_gate_init_bias,
                            "use_siglip_relevance_gate": cfg.use_siglip_relevance_gate,
                            "siglip_model_name": cfg.siglip_model_name,
                            "freeze_siglip": cfg.freeze_siglip,
                            "siglip_relevance_alpha_init": cfg.siglip_relevance_alpha_init,
                            "siglip_relevance_mode": cfg.siglip_relevance_mode,
                            "siglip_relevance_temperature": cfg.siglip_relevance_temperature,
                            "siglip_relevance_normalize": cfg.siglip_relevance_normalize,
                            "siglip_relevance_centered": cfg.siglip_relevance_centered,
                            "siglip_gate_sparse_coef": cfg.siglip_gate_sparse_coef,
                        }
                        if wrapped_model.module.camera_embedding is not None:
                            decoder_checkpoint["camera_embedding"] = (
                                wrapped_model.module.camera_embedding.detach().float().cpu()
                            )
                        if cfg.use_future_prompt:
                            decoder_checkpoint.update(
                                {
                                    "future_prompt_projector": wrapped_model.module.future_prompt_projector.state_dict(),
                                    "future_prompt_norm": wrapped_model.module.future_prompt_norm.state_dict(),
                                    "future_prompt_num_tokens": wrapped_model.module.future_prompt_num_tokens,
                                }
                            )
                            if cfg.use_siglip_relevance_gate:
                                decoder_checkpoint["siglip_relevance_gate"] = (
                                    wrapped_model.module.siglip_relevance_gate.trainable_state_dict()
                                )
                        torch.save(decoder_checkpoint, str(run_dir) + f'/action_decoder-{current_step}.pt')

                    # Wait for processor and adapter weights to be saved by main process
                    dist.barrier()

                    # Merge LoRA weights into model backbone for faster inference
                    #   =>> Note that merging is slow and can be done post-hoc to speed up training
                    if cfg.use_lora and distributed_state.is_main_process:
                        base_vla = AutoModelForVision2Seq.from_pretrained(
                            cfg.vla_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True
                        )
                        merged_vla = PeftModel.from_pretrained(base_vla, adapter_dir)
                        merged_vla = merged_vla.merge_and_unload()
                        if cfg.save_latest_checkpoint_only:
                            # Overwrite latest checkpoint
                            merged_vla.save_pretrained(run_dir)

                            print(f"Saved Model Checkpoint for Step {current_step} at: {run_dir}")
                        else:
                            # Prepare to save checkpoint in new directory
                            checkpoint_dir = Path(str(run_dir) + f"--{current_step}_chkpt")
                            os.makedirs(checkpoint_dir, exist_ok=True)

                            # Save dataset statistics to new directory
                            save_dataset_statistics(vla_dataset.dataset_statistics, checkpoint_dir)

                            # Save processor and model weights to new directory
                            processor.save_pretrained(checkpoint_dir)
                            merged_vla.save_pretrained(checkpoint_dir)

                            print(f"Saved Model Checkpoint for Step {current_step} at: {checkpoint_dir}")
                        del base_vla, merged_vla
                        torch.cuda.empty_cache()

                    # Block on Main Process Checkpointing
                    dist.barrier()

                if current_step >= cfg.max_steps:
                    break

        if distributed_state.is_main_process:
            print(f"Max step {cfg.max_steps} reached! Stopping training...")


if __name__ == "__main__":
    finetune()
