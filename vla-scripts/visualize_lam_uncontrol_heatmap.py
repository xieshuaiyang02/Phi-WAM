#!/usr/bin/env python3
"""Render a video of UniVLA LAM predictions and action-related feature maps.

At every configurable sampling interval, the script pairs the sampled current
frame with the frame one interval later. The resulting three-panel
visualization is held until the next sampling point: the current observation,
the predicted future DINO features projected to RGB with PCA, and the
controllable-latent sensitivity overlaid on the observation.
This is an offline visualization and never produces robot commands.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

if TYPE_CHECKING:
    from latent_action_model.genie.modules.lam import ControllableDINOLatentActionModel

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MAGMA_STOPS = np.asarray(
    [
        [18, 8, 55],
        [92, 23, 107],
        [180, 54, 104],
        [245, 135, 48],
        [252, 253, 191],
    ],
    dtype=np.float32,
) / 255.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert an input video to a three-panel LAM visualization video: "
            "current observation, predicted feature PCA, and action-related map."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--lam-path", type=Path, required=True, help="LAM stage-2 checkpoint.")
    parser.add_argument("--input-video", type=Path, required=True, help="Input video.")
    parser.add_argument("--output-video", type=Path, required=True, help="Output visualization video.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--overlay-alpha", type=float, default=0.55)
    parser.add_argument(
        "--future-offset",
        type=int,
        default=25,
        help=(
            "Predict from frames t and t+offset, then hold the complete visualization "
            "for this many output frames before refreshing."
        ),
    )
    parser.add_argument(
        "--output-fps",
        type=float,
        default=None,
        help="Output FPS. By default the input video's FPS is preserved.",
    )
    parser.add_argument(
        "--codec",
        default="mp4v",
        help="FourCC output codec. Common alternatives include avc1 and XVID.",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=10,
        help="Print progress after this many predictions; 0 disables progress logs.",
    )
    parser.add_argument(
        "--control-reference-code",
        type=int,
        default=0,
        help="Control code used as the neutral/reference intervention.",
    )
    # These defaults must match finetune_libero.py and the released stage-2 LAM.
    parser.add_argument("--codebook-size", type=int, default=16)
    parser.add_argument("--lam-model-dim", type=int, default=768)
    parser.add_argument("--lam-latent-dim", type=int, default=128)
    parser.add_argument("--lam-patch-size", type=int, default=14)
    parser.add_argument("--lam-enc-blocks", type=int, default=12)
    parser.add_argument("--lam-dec-blocks", type=int, default=12)
    parser.add_argument("--lam-num-heads", type=int, default=12)
    return parser.parse_args()


def frame_to_rgb_and_tensor(
    bgr_frame: np.ndarray,
    image_size: int,
    display_size: tuple[int, int],
) -> tuple[Image.Image, torch.Tensor]:
    """Convert one OpenCV BGR frame to a display image and square model tensor."""
    rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb_frame).convert("RGB")
    display_image = image.resize(display_size, Image.Resampling.BILINEAR)
    model_image = image.resize(
        (image_size, image_size),
        Image.Resampling.BILINEAR,
    )
    array = np.asarray(model_image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
    return display_image, tensor


def strip_checkpoint_prefixes(state_dict: dict[str, Any]) -> dict[str, Any]:
    normalized = {}
    for original_key, value in state_dict.items():
        key = original_key
        changed = True
        while changed:
            changed = False
            for prefix in ("module.", "_orig_mod.", "lam."):
                if key.startswith(prefix):
                    key = key[len(prefix) :]
                    changed = True
        normalized[key] = value
    return normalized


def load_lam(args: argparse.Namespace, device: torch.device) -> ControllableDINOLatentActionModel:
    # Keep the heavyweight model import out of argument parsing so --help remains
    # usable when the LAM training dependencies are not loaded in the environment.
    from latent_action_model.genie.modules.lam import ControllableDINOLatentActionModel

    model = ControllableDINOLatentActionModel(
        in_dim=3,
        model_dim=args.lam_model_dim,
        latent_dim=args.lam_latent_dim,
        num_latents=args.codebook_size,
        patch_size=args.lam_patch_size,
        enc_blocks=args.lam_enc_blocks,
        dec_blocks=args.lam_dec_blocks,
        num_heads=args.lam_num_heads,
        dropout=0.0,
    )
    try:
        payload = torch.load(args.lam_path, map_location="cpu", weights_only=False)
    except TypeError:
        # PyTorch versions before 2.0 do not expose weights_only.
        payload = torch.load(args.lam_path, map_location="cpu")
    state_dict = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
    if not isinstance(state_dict, dict):
        raise TypeError(f"Unsupported LAM checkpoint payload: {type(state_dict)!r}")
    model.load_state_dict(strip_checkpoint_prefixes(state_dict), strict=True)
    return model.to(device).eval()


def patch_scores(feature_delta: torch.Tensor) -> np.ndarray:
    """Convert [B, T, N, D] feature deltas to one non-negative N-patch score map."""
    if feature_delta.ndim != 4:
        raise ValueError(f"Expected [B, T, N, D], got {tuple(feature_delta.shape)}")
    scores = torch.linalg.vector_norm(feature_delta[0, 0].float(), dim=-1)
    num_patches = scores.numel()
    side = int(math.sqrt(num_patches))
    if side * side != num_patches:
        raise ValueError(f"DINO patch count {num_patches} is not a square grid.")
    return scores.reshape(side, side).detach().cpu().numpy()


def shared_color_limits(*maps: np.ndarray) -> tuple[float, float]:
    values = np.concatenate([array.reshape(-1) for array in maps])
    low = 0.0
    high = float(np.quantile(values, 0.99))
    if high <= low + 1e-12:
        high = low + 1.0
    return low, high


def heatmap_rgb(scores: np.ndarray, output_size: tuple[int, int], low: float, high: float) -> Image.Image:
    normalized = np.clip((scores - low) / (high - low), 0.0, 1.0)
    scaled = normalized * (len(MAGMA_STOPS) - 1)
    lower = np.floor(scaled).astype(np.int32)
    upper = np.clip(lower + 1, 0, len(MAGMA_STOPS) - 1)
    alpha = (scaled - lower)[..., None]
    rgb = MAGMA_STOPS[lower] * (1.0 - alpha) + MAGMA_STOPS[upper] * alpha
    rgb = (rgb * 255.0).round().astype(np.uint8)
    return Image.fromarray(rgb).resize(output_size, Image.Resampling.BICUBIC)


def dino_patches_to_pca_image(
    future_dino_patches: torch.Tensor,
    output_size: tuple[int, int],
) -> Image.Image:
    """Project one predicted DINO patch grid to a three-channel PCA visualization."""
    patches = future_dino_patches.detach().float().cpu()
    if patches.ndim == 4:
        patches = patches[0, 0]
    elif patches.ndim == 3:
        patches = patches[0]
    if patches.ndim != 2:
        raise ValueError(
            "Expected future DINO patches with shape [B, T, N, D], [B, N, D], or [N, D], "
            f"got {tuple(future_dino_patches.shape)}."
        )

    num_patches = patches.shape[0]
    side = int(math.sqrt(num_patches))
    if side * side != num_patches:
        raise ValueError(f"DINO patch count {num_patches} is not a square grid.")

    features = patches.numpy()
    features = features - features.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(features, full_matrices=False)
    pca = features @ vh[: min(3, vh.shape[0])].T
    if pca.shape[1] < 3:
        pca = np.pad(pca, ((0, 0), (0, 3 - pca.shape[1])))

    channels = []
    for channel_index in range(3):
        channel = pca[:, channel_index]
        low, high = np.percentile(channel, [1, 99])
        if high - low < 1e-6:
            channel = np.zeros_like(channel)
        else:
            channel = np.clip((channel - low) / (high - low), 0.0, 1.0)
        channels.append(channel)

    rgb = np.stack(channels, axis=-1).reshape(side, side, 3)
    rgb = (rgb * 255.0).round().astype(np.uint8)
    return Image.fromarray(rgb).resize(output_size, Image.Resampling.BICUBIC)


def overlay_heatmap(base: Image.Image, heatmap: Image.Image, alpha: float) -> Image.Image:
    return Image.blend(base.convert("RGB"), heatmap.convert("RGB"), alpha)


def labeled_panel(image: Image.Image, label: str) -> Image.Image:
    header_height = 24
    panel = Image.new("RGB", (image.width, image.height + header_height), "black")
    panel.paste(image, (0, header_height))
    ImageDraw.Draw(panel).text((6, 6), label, fill="white")
    return panel


def horizontal_contact_sheet(panels: list[Image.Image]) -> Image.Image:
    width = sum(panel.width for panel in panels)
    height = max(panel.height for panel in panels)
    canvas = Image.new("RGB", (width, height), "black")
    x = 0
    for panel in panels:
        canvas.paste(panel, (x, 0))
        x += panel.width
    return canvas


def render_frame_pair(
    lam: ControllableDINOLatentActionModel,
    current_frame: np.ndarray,
    future_frame: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
    display_size: tuple[int, int],
) -> Image.Image:
    """Run LAM on a current/future frame pair and return one three-panel frame."""
    current_image, current_tensor = frame_to_rgb_and_tensor(
        current_frame,
        args.image_size,
        display_size,
    )
    _, future_tensor = frame_to_rgb_and_tensor(
        future_frame,
        args.image_size,
        display_size,
    )
    video = torch.stack([current_tensor, future_tensor], dim=0).unsqueeze(0).to(device)

    with torch.inference_mode():
        outputs = lam.vq_encode(video)
        control_indices = outputs["indices"]
        uncontrol_indices = outputs["indices_uncontrol"]
        predicted_future = lam.decode_future_patches(
            outputs=outputs,
            latent_action_indices=control_indices,
            latent_action_indices_uncontrol=uncontrol_indices,
        )
        without_control = lam.decode_future_patches(
            outputs=outputs,
            latent_action_indices=torch.full_like(
                control_indices,
                args.control_reference_code,
            ),
            latent_action_indices_uncontrol=uncontrol_indices,
        )

    control_scores = patch_scores(predicted_future - without_control)
    color_low, color_high = shared_color_limits(control_scores)
    control_heatmap = heatmap_rgb(
        control_scores,
        display_size,
        color_low,
        color_high,
    )
    action_map = overlay_heatmap(current_image, control_heatmap, args.overlay_alpha)
    predicted_pca = dino_patches_to_pca_image(predicted_future, display_size)

    return horizontal_contact_sheet(
        [
            labeled_panel(current_image, "current observation"),
            labeled_panel(
                predicted_pca,
                f"predicted feature t+{args.future_offset} (PCA)",
            ),
            labeled_panel(
                action_map,
                f"action-related map (t -> t+{args.future_offset})",
            ),
        ]
    )


def main() -> None:
    args = parse_args()
    if args.image_size <= 0:
        raise ValueError("--image-size must be positive.")
    if args.image_size % args.lam_patch_size != 0:
        raise ValueError("--image-size must be divisible by --lam-patch-size.")
    if not 0.0 <= args.overlay_alpha <= 1.0:
        raise ValueError("--overlay-alpha must be in [0, 1].")
    if args.future_offset <= 0:
        raise ValueError("--future-offset must be positive.")
    if not 0 <= args.control_reference_code < args.codebook_size:
        raise ValueError("--control-reference-code is outside the controllable codebook.")
    if args.output_fps is not None and args.output_fps <= 0:
        raise ValueError("--output-fps must be positive.")
    if len(args.codec) != 4:
        raise ValueError("--codec must contain exactly four characters.")
    if args.log_every < 0:
        raise ValueError("--log-every must be non-negative.")
    if not args.lam_path.is_file():
        raise FileNotFoundError(f"LAM checkpoint does not exist: {args.lam_path}")
    if not args.input_video.is_file():
        raise FileNotFoundError(f"Input video does not exist: {args.input_video}")
    if args.input_video.resolve() == args.output_video.resolve():
        raise ValueError("--output-video must not overwrite --input-video.")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {device}")

    lam = load_lam(args, device)
    capture = cv2.VideoCapture(str(args.input_video))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open input video: {args.input_video}")

    writer: cv2.VideoWriter | None = None
    output_frames = 0
    prediction_count = 0
    try:
        ok, current_frame = capture.read()
        if not ok:
            raise RuntimeError(f"Input video contains no readable frames: {args.input_video}")

        source_height, source_width = current_frame.shape[:2]
        # Widely supported video codecs expect even frame dimensions.
        display_size = (
            source_width + source_width % 2,
            source_height + source_height % 2,
        )
        input_fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(input_fps) or input_fps <= 0:
            if args.output_fps is None:
                raise RuntimeError(
                    "The input video does not report a valid FPS; pass --output-fps explicitly."
                )
            input_fps = args.output_fps
        output_fps = args.output_fps if args.output_fps is not None else input_fps

        panel_width = display_size[0] * 3
        panel_height = display_size[1] + 24
        args.output_video.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(args.output_video),
            cv2.VideoWriter_fourcc(*args.codec),
            output_fps,
            (panel_width, panel_height),
        )
        if not writer.isOpened():
            raise RuntimeError(
                f"Could not open output video writer for {args.output_video} "
                f"with codec {args.codec!r}."
            )

        while True:
            future_frame = None
            for _ in range(args.future_offset):
                ok, next_frame = capture.read()
                if not ok:
                    break
                future_frame = next_frame
            if not ok or future_frame is None:
                break

            visualization = render_frame_pair(
                lam,
                current_frame,
                future_frame,
                args,
                device,
                display_size,
            )
            output_bgr = cv2.cvtColor(np.asarray(visualization), cv2.COLOR_RGB2BGR)
            for _ in range(args.future_offset):
                writer.write(output_bgr)
            output_frames += args.future_offset
            prediction_count += 1
            if args.log_every and prediction_count % args.log_every == 0:
                print(
                    f"Processed {prediction_count} predictions "
                    f"({output_frames} output frames)...",
                    flush=True,
                )
            current_frame = future_frame
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    if output_frames == 0:
        args.output_video.unlink(missing_ok=True)
        raise RuntimeError(
            f"At least {args.future_offset + 1} readable input frames are required "
            f"for --future-offset {args.future_offset}."
        )

    print(
        f"Wrote {output_frames} frames from {prediction_count} predictions "
        f"at {output_fps:.3f} FPS to: {args.output_video.resolve()}"
    )


if __name__ == "__main__":
    main()
