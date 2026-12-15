"""Isolated LIBERO transform for LAM-teacher future-gate training.

This module intentionally does not modify the project's shared LIBERO dataset
transform.  The frozen LAM supplies two teacher signals:

1. task-centric latent transition indices for the VLM token loss; and
2. a control-conditioned future DINO representation decoded from the current
   frame with those teacher indices and the nuisance code fixed to code 0.

The current LAM-view image is also returned so the training model can decode a
student future representation from the VLM's own predicted transition tokens.
"""

from dataclasses import dataclass
from typing import Any, Dict, Sequence, Type

import numpy as np
import random
import torch
from PIL import Image
from transformers import PreTrainedTokenizerBase

from prismatic.models.backbones.llm.prompting import PromptBuilder
from prismatic.models.backbones.vision import ImageTransform


IGNORE_INDEX = -100


@dataclass
class RLDSBatchTransformLIBEROLAMTeacherGate:
    lam: Any
    base_tokenizer: PreTrainedTokenizerBase
    image_transform: ImageTransform
    image_transform_lam: ImageTransform
    prompt_builder_fn: Type[PromptBuilder]
    predict_stop_token: bool = True
    window_size: int = 12
    use_future_prompt: bool = True
    camera_names: Sequence[str] = ("primary",)
    lam_camera_name: str = "primary"
    multi_image: bool = False
    use_proprio: bool = True
    proprio_dim: int = 9

    def __call__(self, rlds_batch: Dict[str, Any]) -> Dict[str, Any]:
        dataset_name = rlds_batch["dataset_name"]
        language = rlds_batch["task"]["language_instruction"].decode().lower()

        camera_names = tuple(self.camera_names)
        if not camera_names:
            raise ValueError("`camera_names` must contain at least one LIBERO camera.")
        if self.lam_camera_name not in camera_names:
            raise ValueError(
                f"LAM camera `{self.lam_camera_name}` must be included in camera_names={camera_names}."
            )

        # Preserve the original LIBERO history sampling convention.  With
        # window_size=12, the selected transition is t -> t+11.
        randomized_overlap = random.randint(0, 1)
        lam_image_key = f"image_{self.lam_camera_name}"

        input_images = [
            Image.fromarray(rlds_batch["observation"][f"image_{camera_name}"][randomized_overlap])
            for camera_name in camera_names
        ]
        if self.multi_image:
            pixel_values = torch.stack([self.image_transform(image) for image in input_images], dim=0)
        else:
            if len(input_images) != 1:
                raise ValueError("`multi_image=False` requires exactly one entry in `camera_names`.")
            pixel_values = self.image_transform(input_images[0])

        current_lam_image = Image.fromarray(
            rlds_batch["observation"][lam_image_key][randomized_overlap]
        )
        future_lam_image = Image.fromarray(
            rlds_batch["observation"][lam_image_key][self.window_size - 1 + randomized_overlap]
        )
        lam_current_pixel_values = self.image_transform_lam(current_lam_image)
        lam_future_pixel_values = self.image_transform_lam(future_lam_image)

        with torch.no_grad():
            video = torch.stack(
                [lam_current_pixel_values, lam_future_pixel_values], dim=0
            ).unsqueeze(0).to(self.lam.device)
            lam_outputs = self.lam.vq_encode(video)
            latent_action_idx = lam_outputs["indices"].squeeze()

            if self.use_future_prompt:
                # This is the LAM teacher target used by the gate.  It is not
                # the raw DINO encoding of the observed future frame.
                lam_teacher_future_patches = self.lam.decode_future_patches_from_current(
                    lam_current_pixel_values.unsqueeze(0),
                    latent_action_idx,
                ).squeeze(0).squeeze(0).float().cpu()

            hist_action_idx = None
            if randomized_overlap > 0:
                history_current = self.image_transform_lam(
                    Image.fromarray(rlds_batch["observation"][lam_image_key][0])
                )
                history_future = self.image_transform_lam(
                    Image.fromarray(rlds_batch["observation"][lam_image_key][self.window_size - 1])
                )
                history_video = torch.stack(
                    [history_current, history_future], dim=0
                ).unsqueeze(0).to(self.lam.device)
                hist_action_idx = self.lam.vq_encode(history_video)["indices"].squeeze()

        action_vocab = [f"<ACT_{index.item()}>" for index in latent_action_idx]
        action_tokens = "".join(action_vocab)
        input_prompt = f"What action should the robot take to {language}?"
        if hist_action_idx is not None:
            history_tokens = "".join(
                f"<ACT_{index.item()}>" for index in hist_action_idx
            )
            input_prompt += " History action " + history_tokens

        prompt_builder = self.prompt_builder_fn("openvla")
        for turn in (
            {"from": "human", "value": input_prompt},
            {"from": "gpt", "value": action_tokens},
        ):
            prompt_builder.add_turn(turn["from"], turn["value"])

        input_ids = self.base_tokenizer(
            prompt_builder.get_prompt(), add_special_tokens=True
        ).input_ids
        labels = list(input_ids)
        input_ids = torch.tensor(input_ids)
        labels = torch.tensor(labels)
        labels[: -(len(action_vocab) + 1)] = IGNORE_INDEX
        if not self.predict_stop_token:
            labels[-1] = IGNORE_INDEX

        output = {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "labels": labels,
            "actions": rlds_batch["action"][
                randomized_overlap : self.window_size + randomized_overlap
            ],
            "latent_action_idx": latent_action_idx.cpu(),
            "dataset_name": dataset_name,
        }
        if self.use_proprio:
            proprio = np.asarray(
                rlds_batch["observation"]["proprio"][randomized_overlap],
                dtype=np.float32,
            ).copy()
            if proprio.shape != (self.proprio_dim,):
                raise ValueError(
                    f"Expected {self.proprio_dim}D LIBERO proprio at the current observation, "
                    f"got shape {proprio.shape}."
                )
            output["proprio"] = proprio

        if self.use_future_prompt:
            output["lam_current_pixel_values"] = lam_current_pixel_values.float().cpu()
            output["lam_teacher_future_patches"] = lam_teacher_future_patches
        return output
