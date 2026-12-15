"""Utils for evaluating the OpenVLA policy."""

import importlib.util
import json
import os
import time

import numpy as np
import tensorflow as tf
import torch
from PIL import Image
from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor

from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor

# Initialize important constants and pretty-printing mode in NumPy.
ACTION_DIM = 7
DATE = time.strftime("%Y_%m_%d")
DATE_TIME = time.strftime("%Y_%m_%d-%H_%M_%S")
DEVICE = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
np.set_printoptions(formatter={"float": lambda x: "{0:0.3f}".format(x)})

# Initialize system prompt for OpenVLA v0.1.
OPENVLA_V01_SYSTEM_PROMPT = (
    "A chat between a curious user and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the user's questions."
)


def get_vla(cfg):
    """Loads and returns a VLA model from checkpoint."""
    # Load VLA checkpoint.
    attn_implementation = "flash_attention_2"
    if importlib.util.find_spec("flash_attn") is None:
        attn_implementation = "sdpa"
        print("[WARN] flash_attn is not installed; falling back to PyTorch SDPA.")
    print("[*] Instantiating Pretrained VLA model")
    print(f"[*] Loading in BF16 with attention implementation: {attn_implementation}")

    # Register OpenVLA model to HF Auto Classes (not needed if the model is on HF Hub)
    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)

    vla = AutoModelForVision2Seq.from_pretrained(
        cfg.pretrained_checkpoint,
        attn_implementation=attn_implementation,
        torch_dtype=torch.bfloat16,
        load_in_8bit=cfg.load_in_8bit,
        load_in_4bit=cfg.load_in_4bit,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )

    # Move model to device.
    # Note: `.to()` is not supported for 8-bit or 4-bit bitsandbytes models, but the model will
    #       already be set to the right devices and casted to the correct dtype upon loading.
    # We handle DDP evaluation in CALVIN with accelerator instead.
    if not cfg.load_in_8bit and not cfg.load_in_4bit and ('libero' in cfg.task_suite_name or 'r2r' in cfg.task_suite_name):
        vla = vla.to(DEVICE)

    # Load dataset stats used during finetuning (for action un-normalization).
    dataset_statistics_path = os.path.join(cfg.pretrained_checkpoint, "dataset_statistics.json")
    if os.path.isfile(dataset_statistics_path):
        with open(dataset_statistics_path, "r") as f:
            norm_stats = json.load(f)
        vla.norm_stats = norm_stats
    else:
        print(
            "WARNING: No local dataset_statistics.json file found for current checkpoint.\n"
            "You can ignore this if you are loading the base VLA (i.e. not fine-tuned) checkpoint."
            "Otherwise, you may run into errors when trying to call `predict_action()` due to an absent `unnorm_key`."
        )

    return vla


def get_processor(cfg):
    """Get VLA model's Hugging Face processor."""
    processor = AutoProcessor.from_pretrained(cfg.pretrained_checkpoint, trust_remote_code=True)
    return processor


def crop_and_resize(image, crop_scale, batch_size):
    """
    Center-crops an image to have area `crop_scale` * (original image area), and then resizes back
    to original size. We use the same logic seen in the `dlimp` RLDS datasets wrapper to avoid
    distribution shift at test time.

    Args:
        image: TF Tensor of shape (batch_size, H, W, C) or (H, W, C) and datatype tf.float32 with
               values between [0,1].
        crop_scale: The area of the center crop with respect to the original image.
        batch_size: Batch size.
    """
    # Convert from 3D Tensor (H, W, C) to 4D Tensor (batch_size, H, W, C)
    assert image.shape.ndims == 3 or image.shape.ndims == 4
    expanded_dims = False
    if image.shape.ndims == 3:
        image = tf.expand_dims(image, axis=0)
        expanded_dims = True

    # Get height and width of crop
    new_heights = tf.reshape(tf.clip_by_value(tf.sqrt(crop_scale), 0, 1), shape=(batch_size,))
    new_widths = tf.reshape(tf.clip_by_value(tf.sqrt(crop_scale), 0, 1), shape=(batch_size,))

    # Get bounding box representing crop
    height_offsets = (1 - new_heights) / 2
    width_offsets = (1 - new_widths) / 2
    bounding_boxes = tf.stack(
        [
            height_offsets,
            width_offsets,
            height_offsets + new_heights,
            width_offsets + new_widths,
        ],
        axis=1,
    )

    # Crop and then resize back up
    image = tf.image.crop_and_resize(image, bounding_boxes, tf.range(batch_size), (224, 224))

    # Convert back to 3D Tensor (H, W, C)
    if expanded_dims:
        image = image[0]

    return image


def _prepare_vla_image(image, center_crop=False):
    image = Image.fromarray(image).convert("RGB")
    if not center_crop:
        return image

    tensor = tf.convert_to_tensor(np.array(image))
    orig_dtype = tensor.dtype
    tensor = tf.image.convert_image_dtype(tensor, tf.float32)
    tensor = crop_and_resize(tensor, crop_scale=0.9, batch_size=1)
    tensor = tf.clip_by_value(tensor, 0, 1)
    tensor = tf.image.convert_image_dtype(tensor, orig_dtype, saturate=True)
    return Image.fromarray(tensor.numpy()).convert("RGB")


def _get_base_vla(vla):
    return vla.get_base_model() if hasattr(vla, "get_base_model") else vla


def _sample_token(logits, temperature=0.75, top_p=0.9):
    logits = logits.float() / max(float(temperature), 1e-6)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        sorted_remove = cumulative_probs > top_p
        sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
        sorted_remove[..., 0] = False
        remove = torch.zeros_like(logits, dtype=torch.bool).scatter(1, sorted_indices, sorted_remove)
        logits = logits.masked_fill(remove, torch.finfo(logits.dtype).min)
    return torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)


def _predict_multi_image_latent_action(
    vla,
    processor,
    prompt,
    images,
    forced_latent_indices=None,
):
    """Generate or teacher-force Phi-WAM latent actions for multi-camera inputs."""
    base_vla = _get_base_vla(vla)
    camera_names = tuple(vla._phiwam_camera_names)
    num_cameras = int(vla._phiwam_num_cameras)
    if len(camera_names) != num_cameras:
        raise ValueError(
            f"Checkpoint expects {num_cameras} cameras but declares camera_names={camera_names}."
        )

    image_tensors = [
        processor.image_processor.apply_transform(images[camera_name])
        for camera_name in camera_names
    ]
    pixel_values = torch.stack(image_tensors, dim=0).unsqueeze(0).to(vla.device, dtype=torch.bfloat16)
    bsz, views, channels, height, width = pixel_values.shape
    patch_features = base_vla.vision_backbone(
        pixel_values.reshape(bsz * views, channels, height, width)
    )
    projected = base_vla.projector(patch_features)
    projected = projected.reshape(bsz, views, projected.shape[1], projected.shape[2])
    camera_embedding = vla._phiwam_camera_embedding.to(
        device=projected.device, dtype=projected.dtype
    )
    projected = (projected + camera_embedding).flatten(1, 2)

    text_inputs = processor.tokenizer(prompt, return_tensors="pt")
    input_ids = text_inputs.input_ids.to(vla.device)
    attention_mask = text_inputs.attention_mask.to(vla.device)
    if not torch.all(input_ids[:, -1] == 29871):
        empty_token = torch.full(
            (input_ids.shape[0], 1), 29871, dtype=input_ids.dtype, device=input_ids.device
        )
        input_ids = torch.cat([input_ids, empty_token], dim=1)
        attention_mask = torch.cat([attention_mask, torch.ones_like(empty_token)], dim=1)

    input_embeddings = base_vla.get_input_embeddings()(input_ids)
    visual_attention_mask = torch.ones(
        projected.shape[:2], dtype=attention_mask.dtype, device=attention_mask.device
    )
    multimodal_embeddings = torch.cat(
        [input_embeddings[:, :1], projected, input_embeddings[:, 1:]], dim=1
    )
    generation_attention_mask = torch.cat(
        [attention_mask[:, :1], visual_attention_mask, attention_mask[:, 1:]], dim=1
    )

    forced_token_ids = None
    if forced_latent_indices is not None:
        forced_latent_indices = torch.as_tensor(
            forced_latent_indices,
            device=vla.device,
            dtype=input_ids.dtype,
        )
        if forced_latent_indices.ndim == 1:
            forced_latent_indices = forced_latent_indices.unsqueeze(0)
        if tuple(forced_latent_indices.shape) != (bsz, 4):
            raise ValueError(
                "Teacher-forced latent specification must have shape "
                f"[B, 4], got {tuple(forced_latent_indices.shape)}."
            )
        if torch.any((forced_latent_indices < 0) | (forced_latent_indices >= 32)):
            raise ValueError("Teacher-forced latent indices must be in [0, 31].")
        forced_token_ids = forced_latent_indices + 32001

    with torch.inference_mode():
        output = base_vla.language_model(
            input_ids=None,
            attention_mask=generation_attention_mask,
            inputs_embeds=multimodal_embeddings,
            use_cache=True,
            output_hidden_states=True,
            return_dict=True,
        )
        visual_token_count = projected.shape[1]
        visual_embed = output.hidden_states[-1][:, 1:1 + visual_token_count]
        next_logits = output.logits[:, -1, :]
        past_key_values = output.past_key_values
        generated_tokens = []
        latent_action_tokens = []

        for token_index in range(4):
            if forced_token_ids is None:
                next_token = _sample_token(next_logits)
            else:
                next_token = forced_token_ids[:, token_index : token_index + 1]
            generated_tokens.append(next_token)
            generation_attention_mask = torch.cat(
                [
                    generation_attention_mask,
                    torch.ones(
                        (generation_attention_mask.shape[0], 1),
                        dtype=generation_attention_mask.dtype,
                        device=generation_attention_mask.device,
                    ),
                ],
                dim=1,
            )
            output = base_vla.language_model(
                input_ids=next_token,
                attention_mask=generation_attention_mask,
                past_key_values=past_key_values,
                use_cache=True,
                output_hidden_states=True,
                return_dict=True,
            )
            latent_action_tokens.append(output.hidden_states[-1][:, -1:, :])
            next_logits = output.logits[:, -1, :]
            past_key_values = output.past_key_values

    return (
        torch.cat(latent_action_tokens, dim=1),
        visual_embed,
        torch.cat(generated_tokens, dim=1),
    )


def get_vla_action(vla, processor, base_vla_name, obs, task_label, unnorm_key, center_crop=False):
    """Generates an action with the VLA policy."""
    image = Image.fromarray(obs["full_image"])
    image = image.convert("RGB")

    # (If trained with image augmentations) Center crop image and then resize back up to original size.
    # IMPORTANT: Let's say crop scale == 0.9. To get the new height and width (post-crop), multiply
    #            the original height and width by sqrt(0.9) -- not 0.9!
    if center_crop:
        batch_size = 1
        crop_scale = 0.9

        # Convert to TF Tensor and record original data type (should be tf.uint8)
        image = tf.convert_to_tensor(np.array(image))
        orig_dtype = image.dtype

        # Convert to data type tf.float32 and values between [0,1]
        image = tf.image.convert_image_dtype(image, tf.float32)

        # Crop and then resize back to original size
        image = crop_and_resize(image, crop_scale, batch_size)

        # Convert back to original data type
        image = tf.clip_by_value(image, 0, 1)
        image = tf.image.convert_image_dtype(image, orig_dtype, saturate=True)

        # Convert back to PIL Image
        image = Image.fromarray(image.numpy())
        image = image.convert("RGB")

    # Build VLA prompt
    if "openvla-v01" in base_vla_name:  # OpenVLA v0.1
        prompt = (
            f"{OPENVLA_V01_SYSTEM_PROMPT} USER: What action should the robot take to {task_label.lower()}? ASSISTANT:"
        )
    else:  # OpenVLA
        prompt = f"In: What action should the robot take to {task_label.lower()}?\nOut:"

    # Process inputs.
    inputs = processor(prompt, image).to(DEVICE, dtype=torch.bfloat16)

    # Get action.
    action = vla.predict_action(**inputs, unnorm_key=unnorm_key, do_sample=True, top_p=0.75)
    return action


def get_vla_latent_action(
    vla,
    processor,
    base_vla_name,
    obs,
    task_label,
    unnorm_key,
    center_crop=False,
    hist_action='',
    forced_latent_indices=None,
):
    """Generates an action with the VLA policy."""
    # Build VLA prompt
    if "openvla-v01" in base_vla_name:  # OpenVLA v0.1
        prompt = (
            f"{OPENVLA_V01_SYSTEM_PROMPT} USER: What action should the robot take to {task_label.lower()}? ASSISTANT:"
        )
    else:  # OpenVLA
        prompt = f"In: What action should the robot take to {task_label.lower()}?\nOut:"
    
    if len(hist_action) > 0:
        prompt = f"In: What action should the robot take to {task_label.lower()}? History action {hist_action}\nOut:"

    if getattr(vla, "_phiwam_multi_image", False):
        if "images" not in obs:
            raise ValueError("Multi-image Phi-WAM checkpoint requires `obs['images']`.")
        images = {
            camera_name: _prepare_vla_image(obs["images"][camera_name], center_crop=center_crop)
            for camera_name in vla._phiwam_camera_names
        }
        return _predict_multi_image_latent_action(
            vla,
            processor,
            prompt,
            images,
            forced_latent_indices=forced_latent_indices,
        )

    if forced_latent_indices is not None:
        raise ValueError(
            "Teacher-forced latent specifications currently require a multi-image Phi-WAM checkpoint."
        )

    # Process inputs.
    image = _prepare_vla_image(obs["full_image"], center_crop=center_crop)
    inputs = processor(prompt, image).to(vla.device, dtype=torch.bfloat16)

    # Get latent action.
    action = vla.predict_latent_action(**inputs, unnorm_key=unnorm_key, do_sample=True, temperature=0.75, top_p = 0.9)

    return action


def get_vla_latent_action_with_future_prompt(*args, **kwargs):
    """Backward-compatible alias for older eval utilities."""
    return get_vla_latent_action(*args, **kwargs)
