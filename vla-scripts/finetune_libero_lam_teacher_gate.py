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
from prismatic.util.data_utils import PaddedCollatorForActionPrediction_LIBERO
from prismatic.vla.action_tokenizer import ActionTokenizer
from prismatic.vla.datasets import RLDSDataset
from prismatic.vla.datasets.datasets_lam_teacher_gate import RLDSBatchTransformLIBEROLAMTeacherGate
from prismatic.vla.datasets.rlds.utils.data_utils import save_dataset_statistics

from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor

# Sane Defaults
os.environ["TOKENIZERS_PARALLELISM"] = "false"


from prismatic.models.policy.transformer_utils import MAPBlock


DECODER_ARCH_TYPED_DUAL_POOL_GATED = "typed_dual_pool_gated_v1"
DECODER_ARCH_TYPED_DUAL_POOL_NOGATE = "typed_dual_pool_nogate_v1"


class LAMTeacherGateCollator(PaddedCollatorForActionPrediction_LIBERO):
    """Extend the stock collator without changing shared project code."""

    def __call__(self, instances):
        batch = super().__call__(instances)
        if "lam_current_pixel_values" in instances[0]:
            batch["lam_current_pixel_values"] = torch.stack(
                [instance["lam_current_pixel_values"] for instance in instances], dim=0
            )
        if "lam_teacher_future_patches" in instances[0]:
            batch["lam_teacher_future_patches"] = torch.stack(
                [instance["lam_teacher_future_patches"] for instance in instances], dim=0
            )
        return batch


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
        use_future_gate: bool = True,
        future_gate_init_bias: float = -1.0,
        proprio_dim: Optional[int] = None,
    ):
        super().__init__()
        self.use_future_gate = use_future_gate
        self.proprio_dim = proprio_dim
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
            nn.init.constant_(self.future_gate[-1].bias, future_gate_init_bias)
        else:
            self.future_gate = None
        self.fusion_norm = nn.LayerNorm(hidden_dim)

        if self.proprio_dim is not None:
            self.proprio_proj = nn.Sequential(
                nn.Linear(self.proprio_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            projection_input_dim = hidden_dim * 2
        else:
            self.proprio_proj = None
            projection_input_dim = hidden_dim

        self.proj = nn.Sequential(
                                nn.Linear(projection_input_dim, 7 * window_size),
                                nn.Tanh(),
                    )

    def forward(
        self,
        latent_action_tokens,
        current_visual_embed,
        future_visual_embed=None,
        proprio=None,
        return_info=False,
    ):
        decoder_info = {}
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
                decoder_info["future_gate"] = future_gate
                future_update = future_gate * future_update
            visual_embed = self.fusion_norm(current_visual_embed + future_update)

        latent_action_tokens = latent_action_tokens[:, -4:]
        action_token = self.latent_action_pool(latent_action_tokens, init_embed = visual_embed)

        if self.proprio_proj is not None:
            if proprio is None:
                raise ValueError("This action decoder requires proprio input, but none was provided.")
            if proprio.ndim != 2 or proprio.shape[-1] != self.proprio_dim:
                raise ValueError(
                    f"Expected proprio shape [B, {self.proprio_dim}], got {tuple(proprio.shape)}."
                )
            proprio_embed = self.proprio_proj(
                proprio.to(device=action_token.device, dtype=action_token.dtype)
            )
            action_token = torch.cat([action_token, proprio_embed], dim=-1)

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
        use_future_gate: bool = True,
        future_gate_loss_coef: float = 0.02,
        future_gate_min: float = 0.2,
        future_gate_max: float = 0.9,
        future_gate_tau: float = 0.25,
        future_gate_init_bias: float = -1.0,
        num_cameras: int = 1,
        multi_image: bool = False,
        use_proprio: bool = True,
        proprio_dim: int = 9,
        codebook_size: int = 16,
    ):
        super().__init__()
        self.vla = vla
        self.window_size = window_size
        self.use_future_prompt = use_future_prompt
        self.future_prompt_dropout_prob = future_prompt_dropout_prob
        self.future_prompt_shuffle_prob = future_prompt_shuffle_prob
        self.use_future_gate = use_future_gate
        self.future_gate_loss_coef = future_gate_loss_coef
        self.future_gate_min = future_gate_min
        self.future_gate_max = future_gate_max
        self.future_gate_tau = future_gate_tau
        self.num_cameras = int(num_cameras) if multi_image else 1
        self.multi_image = bool(multi_image and self.num_cameras > 1)
        self.use_proprio = bool(use_proprio)
        self.proprio_dim = int(proprio_dim)
        self.codebook_size = int(codebook_size)
        self._lam_teacher = None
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
            use_future_gate=use_future_gate,
            future_gate_init_bias=future_gate_init_bias,
            proprio_dim=self.proprio_dim if self.use_proprio else None,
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

    def attach_frozen_lam(self, lam):
        """Attach LAM without registering it in this checkpoint or optimizer."""
        lam.eval().requires_grad_(False)
        object.__setattr__(self, "_lam_teacher", lam)

    def predict_transition_indices(self, batch, vla_output):
        """Decode the VLM's own task-centric token predictions, as at inference."""
        action_logits = self.action_prediction_logits(vla_output)
        shifted_labels = batch["labels"][:, 1:].to(action_logits.device)
        latent_mask = shifted_labels > 32000
        predicted_indices = []
        for sample_index in range(action_logits.shape[0]):
            sample_logits = action_logits[sample_index][latent_mask[sample_index]]
            if sample_logits.shape[0] != 4:
                raise ValueError(
                    "Expected exactly four latent-transition token positions, "
                    f"got {sample_logits.shape[0]} for sample {sample_index}."
                )
            code_logits = sample_logits[:, 32001 : 32001 + self.codebook_size]
            if code_logits.shape[-1] != self.codebook_size:
                raise ValueError(
                    f"VLM vocabulary does not contain {self.codebook_size} latent action tokens."
                )
            predicted_indices.append(code_logits.argmax(dim=-1))
        return torch.stack(predicted_indices, dim=0)

    def decode_student_future(self, batch, vla_output):
        """Use predicted transition tokens to produce the train-time future input."""
        if self._lam_teacher is None:
            raise RuntimeError("Frozen LAM must be attached before training.")
        if "lam_current_pixel_values" not in batch:
            raise KeyError("Batch is missing `lam_current_pixel_values`.")
        predicted_indices = self.predict_transition_indices(batch, vla_output)
        with torch.no_grad():
            student_future = self._lam_teacher.decode_future_patches_from_current(
                batch["lam_current_pixel_values"].to(self._lam_teacher.device, dtype=torch.float32),
                predicted_indices.to(self._lam_teacher.device),
            )
        return student_future.squeeze(1).float()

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

        if self.use_future_prompt:
            # Student: the future representation available at inference, decoded
            # from the VLM's own predicted transition tokens.
            batch["future_dino_patches"] = self.decode_student_future(batch, vla_output)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            future_projected_patch_embeddings = self.build_future_prompt_embeddings(batch)
            future_projected_patch_embeddings, future_prompt_regularization = self.regularize_future_prompt_embeddings(
                future_projected_patch_embeddings
            )
        loss, loss_one_step, latent_action_tokens, action_info = self.action_decoder_forward(
            batch, vla_output, future_projected_patch_embeddings, future_prompt_regularization
        )

        return vla_output, loss, loss_one_step, latent_action_tokens, action_info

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
            future_dino_patches = F.adaptive_avg_pool2d(
                future_dino_patches, (target_side, target_side)
            )
            future_dino_patches = future_dino_patches.flatten(2).transpose(1, 2)

        future_prompt_embeddings = self.future_prompt_projector(future_dino_patches)
        return self.future_prompt_norm(future_prompt_embeddings)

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
            or not self.use_future_gate
            or future_prompt_regularization.get("dropped", False)
            or "future_dino_patches" not in batch
            or "lam_teacher_future_patches" not in batch
            or self.future_gate_loss_coef <= 0
        ):
            return None

        future_dino_patches = batch["future_dino_patches"].to(
            device=next(self.future_prompt_projector.parameters()).device,
            dtype=torch.float32,
        )
        lam_teacher_future_patches = batch["lam_teacher_future_patches"].to(
            device=future_dino_patches.device,
            dtype=torch.float32,
        )
        future_dino_patches = self.pool_dino_patches(future_dino_patches)
        lam_teacher_future_patches = self.pool_dino_patches(lam_teacher_future_patches)

        shuffle_mask = future_prompt_regularization.get("shuffle_mask")
        permutation = future_prompt_regularization.get("permutation")
        if shuffle_mask is not None and permutation is not None:
            shuffled_patches = future_dino_patches[permutation]
            future_dino_patches = torch.where(
                shuffle_mask[:, None, None],
                shuffled_patches,
                future_dino_patches,
            )

        # The supervision target is another LAM prediction, not the raw DINO
        # encoding of the observed future.  The teacher uses IDM-derived z*,
        # while the student above uses the VLM-predicted z-hat.
        teacher_error = F.mse_loss(
            future_dino_patches,
            lam_teacher_future_patches,
            reduction="none",
        ).mean(dim=(1, 2))
        quality = torch.exp(-teacher_error / max(self.future_gate_tau, 1e-6)).clamp(0.0, 1.0)
        gate_target = self.future_gate_min + (self.future_gate_max - self.future_gate_min) * quality
        return {
            "gate_target": gate_target.detach(),
            "lam_teacher_error": teacher_error.detach(),
            "lam_teacher_quality": quality.detach(),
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
            proprio=batch.get("proprio") if self.use_proprio else None,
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
                    "lam_teacher_error_mean": gate_targets["lam_teacher_error"].mean(),
                    "lam_teacher_quality_mean": gate_targets["lam_teacher_quality"].mean(),
                }
            )

        return total_loss, loss_one_step, latent_action_tokens, action_info



@dataclass
class FinetuneConfig:
    # fmt: off
    vla_path: str = "qwbu/univla-7b"                                # Local checkpoint path or Hugging Face model ID
    lam_path: str = "latent_action_model/logs/task_centric_lam_stage2/epoch=0-step=200000.ckpt"
    # Directory Paths
    data_root_dir: Path = Path("data/modified_libero_rlds")         # Path to Open-X dataset directory
    dataset_name: str = "libero_10_no_noops"                        # Standard LIBERO Long demonstrations
    run_root_dir: Path = Path("runs")                               # Path to directory to store logs & checkpoints
    adapter_tmp_dir: Path = Path("adapter-tmp")                     # Temporary directory for LoRA weights before fusing
    action_decoder_path: str = ""                                   # Optional low-level policy checkpoint to resume from
    resume_step: int = 0                                             # Global step to continue counting/logging from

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
    use_proprio: bool = True                                        # Condition low-level action decoder on robot state
    proprio_dim: int = 9                                            # EEF xyz/rpy (6) + OXE pad (1) + gripper qpos (2)
    use_future_prompt: bool = True
    future_prompt_num_tokens: Optional[int] = None
    future_prompt_dropout_prob: float = 0.1
    future_prompt_shuffle_prob: float = 0.0
    use_future_gate: bool = True
    future_gate_loss_coef: float = 0.02
    future_gate_min: float = 0.2
    future_gate_max: float = 0.9
    future_gate_tau: float = 0.25
    future_gate_init_bias: float = -1.0

    # LoRA Arguments
    freeze_vla: bool = False
    use_lora: bool = True                                           # Whether to use LoRA fine-tuning
    lora_rank: int = 32                                             # Rank of LoRA weight matrix
    lora_dropout: float = 0.0                                       # Dropout applied to LoRA weights
    use_quantization: bool = False                                  # Whether to 4-bit quantize VLA for LoRA fine-tuning
                                                                    #   => CAUTION: Reduces memory but hurts performance

    # Tracking Parameters
    wandb_project: str = "phi-wam-libero"                           # Name of W&B project
    wandb_entity: Optional[str] = None                               # Defaults to the current W&B account
    wandb_mode: str = "offline"                                      # "offline", "online", or "disabled"
    run_id_note: Optional[str] = None                               # Extra note for logging, Weights & Biases
    run_id_override: Optional[str] = None                           # Optional exact run directory name



@record
@draccus.wrap()
def finetune(cfg: FinetuneConfig) -> None:
    print(f"Fine-tuning Phi-WAM from `{cfg.vla_path}` on `{cfg.dataset_name}`")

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
    if cfg.use_proprio:
        exp_id += f"+proprio{cfg.proprio_dim}"

    exp_id += f'=w-LowLevelDecoder-ws-{cfg.window_size}'
    if cfg.use_future_prompt:
        decoder_arch = DECODER_ARCH_TYPED_DUAL_POOL_GATED if cfg.use_future_gate else DECODER_ARCH_TYPED_DUAL_POOL_NOGATE
        exp_id += f"+{decoder_arch}"
        if cfg.use_future_gate:
            exp_id += "+lam-teacher-gate"
        if cfg.future_prompt_dropout_prob > 0:
            exp_id += f"+fdrop-{cfg.future_prompt_dropout_prob}"
        if cfg.future_prompt_shuffle_prob > 0:
            exp_id += f"+fshuffle-{cfg.future_prompt_shuffle_prob}"
        if cfg.use_future_gate and cfg.future_gate_loss_coef > 0:
            exp_id += f"+fgate-{cfg.future_gate_loss_coef}"
    if cfg.run_id_override is not None:
        exp_id = cfg.run_id_override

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
        use_future_gate=cfg.use_future_gate,
        future_gate_loss_coef=cfg.future_gate_loss_coef,
        future_gate_min=cfg.future_gate_min,
        future_gate_max=cfg.future_gate_max,
        future_gate_tau=cfg.future_gate_tau,
        future_gate_init_bias=cfg.future_gate_init_bias,
        num_cameras=len(camera_names),
        multi_image=cfg.multi_image,
        use_proprio=cfg.use_proprio,
        proprio_dim=cfg.proprio_dim,
        codebook_size=cfg.codebook_size,
    ).to(device_id)

    if cfg.action_decoder_path != "":
        decoder_checkpoint = torch.load(cfg.action_decoder_path, map_location="cpu")
        decoder_state = (
            decoder_checkpoint["action_decoder"]
            if isinstance(decoder_checkpoint, dict) and "action_decoder" in decoder_checkpoint
            else decoder_checkpoint
        )
        checkpoint_use_proprio = bool(
            decoder_checkpoint.get("use_proprio", False)
            if isinstance(decoder_checkpoint, dict)
            else False
        ) or any(key.startswith("proprio_proj.") for key in decoder_state)
        if checkpoint_use_proprio != cfg.use_proprio:
            raise ValueError(
                "Action decoder proprio configuration mismatch: "
                f"checkpoint use_proprio={checkpoint_use_proprio}, requested use_proprio={cfg.use_proprio}. "
                "Use a matching decoder checkpoint, or omit --action_decoder_path to start a new decoder."
            )
        if checkpoint_use_proprio:
            checkpoint_proprio_dim = int(
                decoder_checkpoint.get(
                    "proprio_dim",
                    decoder_state["proprio_proj.0.weight"].shape[1],
                )
            )
            if checkpoint_proprio_dim != cfg.proprio_dim:
                raise ValueError(
                    f"Checkpoint proprio_dim={checkpoint_proprio_dim}, requested proprio_dim={cfg.proprio_dim}."
                )
        wrapped_model.action_decoder.load_state_dict(decoder_state, strict=True)

        if isinstance(decoder_checkpoint, dict):
            if "camera_embedding" in decoder_checkpoint:
                if wrapped_model.camera_embedding is None:
                    raise ValueError("Checkpoint has camera_embedding but current model is not multi-image.")
                wrapped_model.camera_embedding.data.copy_(
                    decoder_checkpoint["camera_embedding"].to(
                        device=wrapped_model.camera_embedding.device,
                        dtype=wrapped_model.camera_embedding.dtype,
                    )
                )
            if cfg.use_future_prompt:
                missing_future_keys = [
                    key
                    for key in ("future_prompt_projector", "future_prompt_norm")
                    if key not in decoder_checkpoint
                ]
                if missing_future_keys:
                    raise ValueError(
                        f"`use_future_prompt=True`, but checkpoint is missing {missing_future_keys}."
                    )
                wrapped_model.future_prompt_projector.load_state_dict(
                    decoder_checkpoint["future_prompt_projector"], strict=True
                )
                wrapped_model.future_prompt_norm.load_state_dict(
                    decoder_checkpoint["future_prompt_norm"], strict=True
                )
        if distributed_state.is_main_process:
            print(f"Loaded action decoder checkpoint from: {cfg.action_decoder_path}")


    trainable_total_params = sum(p.numel() for p in wrapped_model.parameters() if p.requires_grad)
    if distributed_state.is_main_process:
        print('Total Trainable Params: ', trainable_total_params)
    # Wrap VLA in PyTorch DDP Wrapper for Multi-GPU Training
    wrapped_model = DDP(wrapped_model, device_ids=[device_id], find_unused_parameters=True, gradient_as_bucket_view=True)


    # Create Optimizer =>> note that we default to a simple constant learning rate!
    trainable_params = [param for param in wrapped_model.parameters() if param.requires_grad]
    optimizer = AdamW(trainable_params, lr=cfg.learning_rate, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=max(1, int(cfg.max_steps * 0.8)),
        gamma=0.1,
    )
    if cfg.resume_step > 0:
        lr_scale = scheduler.gamma ** (cfg.resume_step // scheduler.step_size)
        for param_group in optimizer.param_groups:
            param_group["lr"] = cfg.learning_rate * lr_scale
        scheduler.last_epoch = cfg.resume_step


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
    latent_action_model.requires_grad_(False)
    wrapped_model.module.attach_frozen_lam(latent_action_model)
    if distributed_state.is_main_process:
        print(
            "Gate supervision: LAM teacher control-future representation; "
            "action future input: VLM-predicted transition decoded by frozen FDM."
        )

    batch_transform = RLDSBatchTransformLIBEROLAMTeacherGate(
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
        use_proprio=cfg.use_proprio,
        proprio_dim=cfg.proprio_dim,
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
        load_proprio=cfg.use_proprio,
    )

    # [Important] Save Dataset Statistics =>> used to de-normalize actions for inference!
    if distributed_state.is_main_process:
        save_dataset_statistics(vla_dataset.dataset_statistics, run_dir)

    # Create Collator and DataLoader
    collator = LAMTeacherGateCollator(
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
    current_step = cfg.resume_step
    micro_batch_count = 0

    # Train!
    with tqdm.tqdm(total=cfg.max_steps, initial=cfg.resume_step, leave=False) as progress:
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
                if "proprio" in batch:
                    batch["proprio"] = batch["proprio"].to(
                        device=torch.device("cuda", device_id),
                        dtype=torch.float32,
                    )
                if "future_dino_patches" in batch:
                    batch["future_dino_patches"] = batch["future_dino_patches"].to(device_id)
                if "lam_current_pixel_values" in batch:
                    batch["lam_current_pixel_values"] = batch["lam_current_pixel_values"].to(device_id)
                if "lam_teacher_future_patches" in batch:
                    batch["lam_teacher_future_patches"] = batch["lam_teacher_future_patches"].to(device_id)

                # Forward pass
                output, act_loss, loss_one_step, latent_action_proj, action_info = wrapped_model(batch)
                loss = act_loss if cfg.freeze_vla else act_loss + output.loss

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
                        "lam_teacher_error_mean",
                        "lam_teacher_quality_mean",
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
                            "decoder_arch": (
                                DECODER_ARCH_TYPED_DUAL_POOL_GATED
                                if cfg.use_future_gate
                                else DECODER_ARCH_TYPED_DUAL_POOL_NOGATE
                            ),
                            "action_decoder": wrapped_model.module.action_decoder.state_dict(),
                            "multi_image": wrapped_model.module.multi_image,
                            "num_cameras": wrapped_model.module.num_cameras,
                            "camera_names": list(camera_names),
                            "lam_camera_name": cfg.lam_camera_name,
                            "use_future_prompt": cfg.use_future_prompt,
                            "use_future_gate": cfg.use_future_gate,
                            "future_gate_supervision": "lam_teacher_control_future",
                            "future_prompt_source_train": "vlm_predicted_transition",
                            "latent_codebook_size": cfg.codebook_size,
                            "use_proprio": cfg.use_proprio,
                            "proprio_dim": cfg.proprio_dim,
                            "proprio_normalization": "bounds_q99",
                            "window_size": cfg.window_size,
                            "future_prompt_dropout_prob": cfg.future_prompt_dropout_prob,
                            "future_prompt_shuffle_prob": cfg.future_prompt_shuffle_prob,
                            "future_gate_loss_coef": cfg.future_gate_loss_coef,
                            "future_gate_min": cfg.future_gate_min,
                            "future_gate_max": cfg.future_gate_max,
                            "future_gate_tau": cfg.future_gate_tau,
                            "future_gate_init_bias": cfg.future_gate_init_bias,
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
