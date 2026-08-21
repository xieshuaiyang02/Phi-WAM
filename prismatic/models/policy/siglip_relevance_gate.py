"""
SigLIP-guided task relevance gate for future DINO patch prompts.
"""

import math
import os
from contextlib import nullcontext
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoProcessor


DEFAULT_SIGLIP_MODEL_NAME = os.environ.get("SIGLIP_MODEL_PATH", "google/siglip-base-patch16-224")


class SigLIPTaskRelevanceGate(nn.Module):
    def __init__(
        self,
        siglip_model_name: str = DEFAULT_SIGLIP_MODEL_NAME,
        freeze_siglip: bool = True,
        alpha_init: float = 0.1,
        relevance_mode: str = "residual",
        relevance_temperature: float = 4.0,
        normalize_relevance_logits: bool = True,
        centered_modulation: bool = True,
        local_files_only: bool = True,
    ) -> None:
        super().__init__()
        if relevance_mode != "residual":
            raise ValueError(f"Unsupported SigLIP relevance mode: {relevance_mode}")
        self.siglip_model_name = siglip_model_name
        self.freeze_siglip = bool(freeze_siglip)
        self.relevance_mode = relevance_mode
        self.relevance_temperature = float(relevance_temperature)
        self.normalize_relevance_logits = bool(normalize_relevance_logits)
        self.centered_modulation = bool(centered_modulation)
        self.processor = AutoProcessor.from_pretrained(siglip_model_name, local_files_only=local_files_only)
        self.siglip_model = AutoModel.from_pretrained(siglip_model_name, local_files_only=local_files_only)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))
        self.last_relevance_stats = None

        if self.freeze_siglip:
            self.siglip_model.requires_grad_(False)
            self.siglip_model.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_siglip:
            self.siglip_model.eval()
        return self

    def trainable_state_dict(self):
        return {"alpha": self.alpha.detach().float().cpu()}

    def load_trainable_state_dict(self, state_dict) -> None:
        if state_dict is None:
            return
        if "alpha" in state_dict:
            self.alpha.data.copy_(torch.as_tensor(state_dict["alpha"], device=self.alpha.device, dtype=self.alpha.dtype))

    def preprocess_image(self, image: Image.Image) -> torch.Tensor:
        if hasattr(self.processor, "image_processor"):
            pixel_values = self.processor.image_processor(images=image.convert("RGB"), return_tensors="pt")["pixel_values"]
        else:
            pixel_values = self.processor(images=image.convert("RGB"), return_tensors="pt")["pixel_values"]
        return pixel_values.squeeze(0)

    @staticmethod
    def _square_hw(num_patches: int, name: str) -> tuple[int, int]:
        side = int(math.sqrt(num_patches))
        if side * side != num_patches:
            raise ValueError(f"`{name}` must be a square patch grid; got {num_patches} patches.")
        return side, side

    @staticmethod
    def _pooler_output(model_output):
        if hasattr(model_output, "pooler_output") and model_output.pooler_output is not None:
            return model_output.pooler_output
        return model_output.last_hidden_state.mean(dim=1)

    def _project_vision_tokens(self, vision_tokens: torch.Tensor) -> torch.Tensor:
        if hasattr(self.siglip_model, "visual_projection"):
            return self.siglip_model.visual_projection(vision_tokens)
        if hasattr(self.siglip_model, "vision_model") and hasattr(self.siglip_model.vision_model, "post_layernorm"):
            return self.siglip_model.vision_model.post_layernorm(vision_tokens)
        return vision_tokens

    def _encode_text(self, instruction: Sequence[str], device: torch.device) -> torch.Tensor:
        if hasattr(self.processor, "tokenizer"):
            text_inputs = self.processor.tokenizer(list(instruction), padding="max_length", return_tensors="pt")
        else:
            text_inputs = self.processor(text=list(instruction), padding="max_length", return_tensors="pt")
        text_inputs = {
            key: value.to(device)
            for key, value in text_inputs.items()
            if key in {"input_ids", "attention_mask", "position_ids"}
        }
        if hasattr(self.siglip_model, "get_text_features"):
            return self.siglip_model.get_text_features(**text_inputs)

        text_outputs = self.siglip_model.text_model(**text_inputs, return_dict=True)
        text_features = self._pooler_output(text_outputs)
        if hasattr(self.siglip_model, "text_projection"):
            text_features = self.siglip_model.text_projection(text_features)
        return text_features

    def _encode_image_patches(self, image: torch.Tensor) -> torch.Tensor:
        vision_outputs = self.siglip_model.vision_model(pixel_values=image, return_dict=True)
        return self._project_vision_tokens(vision_outputs.last_hidden_state)

    def _resize_relevance(self, relevance: torch.Tensor, target_num_patches: int) -> torch.Tensor:
        source_h, source_w = self._square_hw(relevance.shape[1], "siglip_relevance")
        target_h, target_w = self._square_hw(target_num_patches, "future_dino_patches")
        relevance = relevance.reshape(relevance.shape[0], 1, source_h, source_w)
        relevance = F.interpolate(relevance.float(), size=(target_h, target_w), mode="bilinear", align_corners=False)
        return relevance.flatten(2).transpose(1, 2).to(dtype=self.alpha.dtype)

    def forward(
        self,
        image: torch.Tensor,
        instruction: Sequence[str] | str,
        future_dino_patches: torch.Tensor,
        future_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if image is None:
            raise ValueError("`image` is required when use_siglip_relevance_gate=True.")
        if instruction is None:
            raise ValueError("`instruction` is required when use_siglip_relevance_gate=True.")
        if isinstance(instruction, str):
            instruction = [instruction]
        if future_dino_patches.dim() != 3:
            raise ValueError(f"future_dino_patches must be [B, Nd, D], got {tuple(future_dino_patches.shape)}.")
        if future_features.dim() != 3:
            raise ValueError(f"future_features must be [B, Nd, H], got {tuple(future_features.shape)}.")
        if image.dim() != 4:
            raise ValueError(f"image must be [B, 3, H, W], got {tuple(image.shape)}.")
        if image.shape[0] != future_dino_patches.shape[0] or image.shape[0] != len(instruction):
            raise ValueError(
                "Batch mismatch for SigLIP gate: "
                f"image={image.shape[0]}, future={future_dino_patches.shape[0]}, instruction={len(instruction)}."
            )

        siglip_param = next(self.siglip_model.parameters())
        image = image.to(device=siglip_param.device, dtype=siglip_param.dtype)
        context = torch.no_grad() if self.freeze_siglip else nullcontext()
        with context:
            image_tokens = self._encode_image_patches(image)
            text_features = self._encode_text(instruction, device=image.device)

        image_tokens = F.normalize(image_tokens.float(), dim=-1)
        text_features = F.normalize(text_features.float(), dim=-1)
        relevance_logits = (image_tokens * text_features[:, None, :]).sum(dim=-1)
        # Previous weak gate path:
        # relevance = torch.sigmoid(relevance_logits)
        if self.normalize_relevance_logits:
            relevance_logits = relevance_logits - relevance_logits.mean(dim=1, keepdim=True)
            relevance_logits = relevance_logits / relevance_logits.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-6)
        relevance_logits = relevance_logits * self.relevance_temperature
        relevance = torch.sigmoid(relevance_logits)
        relevance = self._resize_relevance(relevance, future_dino_patches.shape[1]).to(
            device=future_features.device,
            dtype=future_features.dtype,
        )

        alpha = self.alpha.to(device=future_features.device, dtype=future_features.dtype)
        # Previous pure-positive residual:
        # future_task = future_features * (1.0 + alpha * relevance)
        modulation = 2.0 * relevance - 1.0 if self.centered_modulation else relevance
        future_task = future_features * (1.0 + alpha * modulation)
        if future_task.shape != future_features.shape:
            raise ValueError(f"future_task shape {tuple(future_task.shape)} != future_features {tuple(future_features.shape)}.")
        if relevance.shape != future_features.shape[:2] + (1,):
            raise ValueError(f"task_relevance shape {tuple(relevance.shape)} is invalid for {tuple(future_features.shape)}.")

        with torch.no_grad():
            relevance_float = relevance.detach().float()
            self.last_relevance_stats = {
                "mean": relevance_float.mean(),
                "min": relevance_float.min(),
                "max": relevance_float.max(),
                "span": relevance_float.max() - relevance_float.min(),
                "alpha": self.alpha.detach().float(),
                "temperature": torch.tensor(self.relevance_temperature),
            }
        return future_task, relevance
