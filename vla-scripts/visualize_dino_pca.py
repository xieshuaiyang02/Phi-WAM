#!/usr/bin/env python3
"""Visualize a LAM checkpoint's DINOv2 patch features with three-channel PCA."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps


IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract the final DINOv2 patch tokens of one RGB image from a LAM "
            "checkpoint and project the tokens to an RGB PCA visualization."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--image_path",
        "--image-path",
        "--image",
        dest="image_path",
        type=Path,
        required=True,
        help="Input RGB image.",
    )
    parser.add_argument(
        "--lam_path",
        "--lam-path",
        dest="lam_path",
        type=Path,
        required=True,
        help="LAM checkpoint containing lam.dino_encoder weights.",
    )
    parser.add_argument(
        "--output_path",
        "--output-path",
        dest="output_path",
        type=Path,
        default=None,
        help="Output PNG. Defaults to <image_stem>_dino_pca.png beside the input.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="'auto', 'cpu', or a PyTorch device such as 'cuda:0'.",
    )
    parser.add_argument(
        "--image_size",
        "--image-size",
        dest="image_size",
        type=int,
        default=224,
        help="Square DINO input resolution; it must be divisible by patch size 14.",
    )
    parser.add_argument(
        "--percentile",
        type=float,
        default=1.0,
        help="Per-channel lower/upper percentile clipped when mapping PCA values to RGB.",
    )
    parser.add_argument(
        "--dino_repo",
        "--dino-repo",
        dest="dino_repo",
        default="facebookresearch/dinov2",
        help="torch.hub repository name or a local DINOv2 repository directory.",
    )
    parser.add_argument(
        "--dino_model",
        "--dino-model",
        dest="dino_model",
        default="dinov2_vitb14_reg",
        help="torch.hub model entry point used by the LAM checkpoint.",
    )
    return parser.parse_args()


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA was requested but is unavailable: {device}")
    return device


def checkpoint_state_dict(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise TypeError(f"Unsupported checkpoint payload: {type(payload)!r}")
    state_dict = payload.get("state_dict", payload)
    if not isinstance(state_dict, dict):
        raise TypeError(f"Checkpoint state_dict is not a mapping: {type(state_dict)!r}")
    return state_dict


def extract_dino_state_dict(lam_path: Path) -> dict[str, torch.Tensor]:
    """Extract only the DINO encoder tensors from a Lightning or raw LAM checkpoint."""
    if not lam_path.is_file():
        raise FileNotFoundError(f"LAM checkpoint does not exist: {lam_path}")

    # UniVLA's Lightning checkpoint stores more than a plain tensor dictionary,
    # so it needs the legacy full-checkpoint loader. Only load trusted artifacts.
    try:
        payload = torch.load(lam_path, map_location="cpu", weights_only=False)
    except TypeError:
        # PyTorch < 2.0 does not expose the weights_only argument.
        payload = torch.load(lam_path, map_location="cpu")

    state_dict = checkpoint_state_dict(payload)
    marker = "dino_encoder."
    dino_state: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        marker_index = key.find(marker)
        if marker_index < 0:
            continue
        dino_key = key[marker_index + len(marker) :]
        if dino_key in dino_state:
            raise KeyError(f"Duplicate DINO checkpoint key after prefix removal: {dino_key}")
        dino_state[dino_key] = value

    if not dino_state:
        examples = list(state_dict)[:5]
        raise KeyError(
            "No 'dino_encoder.*' tensors were found in the LAM checkpoint. "
            f"Example checkpoint keys: {examples}"
        )
    return dino_state


def load_dino_encoder(
    lam_path: Path,
    dino_repo: str,
    dino_model: str,
    device: torch.device,
) -> torch.nn.Module:
    dino_state = extract_dino_state_dict(lam_path)
    local_repo = Path(dino_repo).expanduser()
    source = "local" if local_repo.is_dir() else "github"
    repo_or_dir = str(local_repo.resolve()) if source == "local" else dino_repo

    # The checkpoint supplies all weights, so pretrained=False avoids downloading
    # a second copy of the DINOv2 parameters.
    encoder = torch.hub.load(
        repo_or_dir,
        dino_model,
        source=source,
        pretrained=False,
    )
    encoder.load_state_dict(dino_state, strict=True)
    del dino_state
    return encoder.to(device).eval()


def load_and_preprocess_image(
    image_path: Path,
    image_size: int,
    device: torch.device,
) -> tuple[Image.Image, torch.Tensor]:
    if not image_path.is_file():
        raise FileNotFoundError(f"Input image does not exist: {image_path}")

    with Image.open(image_path) as image_file:
        original = ImageOps.exif_transpose(image_file).convert("RGB")
    resized = original.resize((image_size, image_size), Image.Resampling.BICUBIC)

    array = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).contiguous()
    mean = torch.tensor(IMAGENET_DEFAULT_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_DEFAULT_STD).view(1, 3, 1, 1)
    tensor = (tensor - mean) / std
    return original, tensor.to(device)


def extract_patch_features(encoder: torch.nn.Module, image: torch.Tensor) -> torch.Tensor:
    with torch.inference_mode():
        outputs = encoder.forward_features(image)
    if not isinstance(outputs, dict) or "x_norm_patchtokens" not in outputs:
        raise KeyError("DINO forward_features() did not return 'x_norm_patchtokens'.")

    patches = outputs["x_norm_patchtokens"]
    if patches.ndim != 3 or patches.shape[0] != 1:
        raise ValueError(f"Expected DINO patches shaped [1, N, D], got {tuple(patches.shape)}")
    return patches[0].detach().float().cpu()


def pca_rgb(
    patches: torch.Tensor,
    grid_size: tuple[int, int],
    output_size: tuple[int, int],
    percentile: float,
) -> Image.Image:
    """Map [N, D] patch tokens to RGB using the first three principal components."""
    if patches.ndim != 2:
        raise ValueError(f"Expected patch features shaped [N, D], got {tuple(patches.shape)}")

    grid_height, grid_width = grid_size
    if patches.shape[0] != grid_height * grid_width:
        raise ValueError(
            f"DINO returned {patches.shape[0]} patches, but the expected grid is "
            f"{grid_height}x{grid_width}."
        )

    features = patches.numpy()
    features = features - features.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(features, full_matrices=False)
    projected = features @ vh[: min(3, vh.shape[0])].T
    if projected.shape[1] < 3:
        projected = np.pad(projected, ((0, 0), (0, 3 - projected.shape[1])))

    channels = []
    for channel_index in range(3):
        channel = projected[:, channel_index]
        low, high = np.percentile(channel, [percentile, 100.0 - percentile])
        if high - low < 1e-6:
            channel = np.zeros_like(channel)
        else:
            channel = np.clip((channel - low) / (high - low), 0.0, 1.0)
        channels.append(channel)

    rgb = np.stack(channels, axis=-1).reshape(grid_height, grid_width, 3)
    rgb = (rgb * 255.0).round().astype(np.uint8)
    return Image.fromarray(rgb).resize(output_size, Image.Resampling.BICUBIC)


def main() -> None:
    args = parse_args()
    patch_size = 14
    if args.image_size <= 0 or args.image_size % patch_size != 0:
        raise ValueError("--image_size must be a positive multiple of 14.")
    if not 0.0 <= args.percentile < 50.0:
        raise ValueError("--percentile must be in [0, 50).")

    output_path = args.output_path
    if output_path is None:
        output_path = args.image_path.with_name(f"{args.image_path.stem}_dino_pca.png")
    elif output_path.suffix == "":
        output_path = output_path.with_suffix(".png")
    if output_path.resolve() == args.image_path.resolve():
        raise ValueError("--output_path must not overwrite --image_path.")

    device = resolve_device(args.device)
    original, image_tensor = load_and_preprocess_image(
        args.image_path,
        args.image_size,
        device,
    )
    encoder = load_dino_encoder(
        args.lam_path,
        args.dino_repo,
        args.dino_model,
        device,
    )
    patches = extract_patch_features(encoder, image_tensor)

    grid_side = args.image_size // patch_size
    if patches.shape[0] != grid_side * grid_side:
        raise ValueError(
            f"Unexpected number of DINO patches: got {patches.shape[0]}, "
            f"expected {grid_side * grid_side} for {args.image_size}x{args.image_size} input."
        )
    visualization = pca_rgb(
        patches,
        grid_size=(grid_side, grid_side),
        output_size=original.size,
        percentile=args.percentile,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    visualization.save(output_path)
    print(f"DINO patch features: {tuple(patches.shape)}")
    print(f"PCA visualization: {output_path.resolve()}")


if __name__ == "__main__":
    main()
