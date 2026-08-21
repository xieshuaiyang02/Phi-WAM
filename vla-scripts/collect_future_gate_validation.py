#!/usr/bin/env python3
"""Collect held-out future predictions, targets, and gate values into one NPZ.

This collector intentionally uses the same Wrapped_Model, RLDS transform, and
checkpoint metadata as ``finetune_libero.py``.  It runs with ``model.eval()``
and ``train=False`` so future dropout/shuffling and training augmentations are
disabled.  With ``--include-visual-evidence`` it additionally exports the
aligned current/chunk-end RGB frames and an action-conditioned effect map for
the qualitative supplementary figure.
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a trained future-gated UniVLA model over the held-out RLDS split "
            "and export pred_future, target_future, and gate arrays."
        )
    )
    parser.add_argument(
        "--vla-path",
        "--vla_path",
        dest="vla_path",
        type=Path,
        required=True,
        help="Merged/saved VLA model directory.",
    )
    parser.add_argument(
        "--repo-root",
        "--repo_root",
        dest="repo_root",
        type=Path,
        default=None,
        help=(
            "UniVLA repository root. Required when this collector is copied "
            "outside the repository."
        ),
    )
    parser.add_argument(
        "--action-decoder-path",
        "--action_decoder_path",
        dest="action_decoder_path",
        type=Path,
        required=True,
        help="Structured action_decoder-<step>.pt checkpoint produced by finetune_libero.py.",
    )
    parser.add_argument(
        "--lam-path",
        "--lam_path",
        dest="lam_path",
        type=Path,
        required=True,
        help="Stage-2 controllable LAM checkpoint.",
    )
    parser.add_argument(
        "--data-root-dir",
        "--data_root_dir",
        dest="data_root_dir",
        type=Path,
        required=True,
        help="Root containing the RLDS dataset.",
    )
    parser.add_argument(
        "--dataset-name",
        "--dataset_name",
        dest="dataset_name",
        required=True,
        help="RLDS dataset or registered mixture name.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/future_gate_val.npz"),
        help="Destination NPZ (default: artifacts/future_gate_val.npz).",
    )
    parser.add_argument("--max-samples", type=int, default=512, help="Maximum held-out samples to export.")
    parser.add_argument("--batch-size", type=int, default=2, help="Inference batch size.")
    parser.add_argument("--device", default="cuda:0", help="PyTorch CUDA device.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--domain",
        default=None,
        help="Constant label such as ID, Light, Background, Layout, or Noise.",
    )
    parser.add_argument(
        "--storage-dtype",
        choices=("float16", "float32"),
        default="float16",
        help="Dtype for exported DINO features; gate is always float32.",
    )
    parser.add_argument("--load-in-4bit", action="store_true", help="Load the VLA backbone in 4-bit mode.")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output file.")
    parser.add_argument(
        "--include-visual-evidence",
        action="store_true",
        help=(
            "Also export aligned RGB frames and the LAM control-sensitivity map "
            "required by Figure S2."
        ),
    )
    parser.add_argument(
        "--visual-image-size",
        type=int,
        default=224,
        help="Square RGB export size used when --include-visual-evidence is set.",
    )
    parser.add_argument(
        "--control-reference-code",
        type=int,
        default=0,
        help=(
            "Controllable LAM code used as the reference intervention for the "
            "action-conditioned effect map."
        ),
    )

    # Fallbacks for old decoder checkpoints without metadata.
    parser.add_argument("--window-size", type=int, default=12)
    parser.add_argument(
        "--camera-names",
        default=None,
        help="Comma-separated camera names; normally read from checkpoint metadata.",
    )
    parser.add_argument(
        "--lam-camera-name",
        default=None,
        help="LAM camera; normally read from checkpoint metadata.",
    )

    # LAM architecture defaults match finetune_libero.py.
    parser.add_argument("--codebook-size", type=int, default=16)
    parser.add_argument("--lam-model-dim", type=int, default=768)
    parser.add_argument("--lam-latent-dim", type=int, default=128)
    parser.add_argument("--lam-patch-size", type=int, default=14)
    parser.add_argument("--lam-enc-blocks", type=int, default=12)
    parser.add_argument("--lam-dec-blocks", type=int, default=12)
    parser.add_argument("--lam-num-heads", type=int, default=12)
    return parser.parse_args()


def resolve_repo_root(explicit_repo_root: Optional[Path]) -> Path:
    candidates = (
        (explicit_repo_root,) if explicit_repo_root is not None else (REPO_ROOT, Path.cwd())
    )
    for candidate in candidates:
        resolved = candidate.expanduser().resolve()
        if (resolved / "vla-scripts" / "finetune_libero.py").is_file():
            return resolved
    raise FileNotFoundError(
        "Could not locate the Φ-WAM repository. Pass `--repo-root <PHI_WAM_ROOT>`."
    )


def load_finetune_module(repo_root: Path) -> Any:
    finetune_script = repo_root / "vla-scripts" / "finetune_libero.py"
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    spec = importlib.util.spec_from_file_location("univla_finetune_libero", finetune_script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load training definitions from {finetune_script}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def parse_camera_names(value: Optional[str]) -> tuple[str, ...]:
    if value is None:
        return ()
    names = tuple(name.strip() for name in value.split(",") if name.strip())
    if not names:
        raise ValueError("`--camera-names` must contain at least one camera name.")
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate camera names are not allowed: {names}.")
    return names


def checkpoint_metadata(
    checkpoint: Mapping[str, Any],
    *,
    fallback_window_size: int,
    fallback_camera_names: Sequence[str],
    fallback_lam_camera_name: Optional[str],
) -> dict[str, Any]:
    if "action_decoder" not in checkpoint:
        raise ValueError(
            "The collector requires a structured checkpoint containing `action_decoder`, "
            "`future_prompt_projector`, and `future_prompt_norm`."
        )
    if "future_prompt_projector" not in checkpoint or "future_prompt_norm" not in checkpoint:
        raise ValueError("Checkpoint does not contain trained future-prompt modules.")
    if not bool(checkpoint.get("use_future_prompt", True)):
        raise ValueError("Checkpoint metadata says `use_future_prompt=False`.")
    if not bool(checkpoint.get("use_future_gate", True)):
        raise ValueError("Checkpoint metadata says `use_future_gate=False`.")

    multi_image = bool(checkpoint.get("multi_image", False))
    checkpoint_cameras = tuple(checkpoint.get("camera_names", ()))
    camera_names = checkpoint_cameras or tuple(fallback_camera_names)
    if not camera_names:
        camera_names = ("primary", "wrist") if multi_image else ("primary",)
    expected_cameras = int(checkpoint.get("num_cameras", len(camera_names)))
    if multi_image and len(camera_names) != expected_cameras:
        raise ValueError(
            f"Checkpoint expects {expected_cameras} cameras but camera_names={camera_names}."
        )
    if not multi_image and len(camera_names) != 1:
        raise ValueError("A single-image checkpoint must use exactly one camera.")

    lam_camera_name = (
        str(checkpoint["lam_camera_name"])
        if "lam_camera_name" in checkpoint
        else fallback_lam_camera_name or camera_names[0]
    )
    if lam_camera_name not in camera_names:
        raise ValueError(f"LAM camera `{lam_camera_name}` is not in camera_names={camera_names}.")

    decoder_arch = str(checkpoint.get("decoder_arch", ""))
    if decoder_arch and decoder_arch != "typed_dual_pool_gated_v1":
        raise ValueError(
            f"Expected decoder_arch=typed_dual_pool_gated_v1, got `{decoder_arch}`."
        )
    decoder_state = checkpoint["action_decoder"]
    if not any("future_gate." in key for key in decoder_state):
        raise ValueError("Action decoder state has no future_gate parameters.")

    projector_state = checkpoint["future_prompt_projector"]
    linear_weights = [
        value
        for key, value in projector_state.items()
        if key.endswith(".weight") and getattr(value, "ndim", 0) == 2
    ]
    if not linear_weights:
        raise ValueError("Could not infer future DINO dimension from future_prompt_projector.")
    future_dino_dim = int(linear_weights[0].shape[1])

    return {
        "window_size": int(checkpoint.get("window_size", fallback_window_size)),
        "multi_image": multi_image,
        "camera_names": camera_names,
        "lam_camera_name": lam_camera_name,
        "future_dino_dim": future_dino_dim,
        "future_prompt_num_tokens": checkpoint.get("future_prompt_num_tokens"),
        "future_gate_min": float(checkpoint.get("future_gate_min", 0.2)),
        "future_gate_max": float(checkpoint.get("future_gate_max", 0.9)),
        "future_gate_tau": float(checkpoint.get("future_gate_tau", 0.25)),
        "future_gate_init_bias": float(checkpoint.get("future_gate_init_bias", -1.0)),
    }


def register_openvla_classes(finetune: Any) -> None:
    # A fresh collector process normally has no registrations. exist_ok keeps
    # notebook/re-entrant execution harmless on recent Transformers versions.
    registrations = (
        (finetune.AutoConfig, ("openvla", finetune.OpenVLAConfig)),
        (finetune.AutoImageProcessor, (finetune.OpenVLAConfig, finetune.PrismaticImageProcessor)),
        (finetune.AutoProcessor, (finetune.OpenVLAConfig, finetune.PrismaticProcessor)),
        (finetune.AutoModelForVision2Seq, (finetune.OpenVLAConfig, finetune.OpenVLAForActionPrediction)),
    )
    for registry, registration_args in registrations:
        try:
            registry.register(*registration_args, exist_ok=True)
        except TypeError:
            try:
                registry.register(*registration_args)
            except ValueError:
                pass


def load_vla_and_processor(
    finetune: Any,
    vla_path: Path,
    device: Any,
    load_in_4bit: bool,
) -> tuple[Any, Any]:
    register_openvla_classes(finetune)
    processor = finetune.AutoProcessor.from_pretrained(vla_path, trust_remote_code=True)
    quantization_config = None
    model_kwargs: dict[str, Any] = {}
    if load_in_4bit:
        quantization_config = finetune.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=finetune.torch.bfloat16,
            bnb_4bit_quant_type="nf4",
        )
        model_kwargs["device_map"] = {"": str(device)}
    vla = finetune.AutoModelForVision2Seq.from_pretrained(
        vla_path,
        torch_dtype=finetune.torch.bfloat16,
        quantization_config=quantization_config,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        **model_kwargs,
    )
    if not load_in_4bit:
        vla = vla.to(device)
    return vla.eval(), processor


def load_wrapped_model(
    finetune: Any,
    vla: Any,
    checkpoint: Mapping[str, Any],
    metadata: Mapping[str, Any],
    device: Any,
) -> Any:
    requested_kwargs = {
        "vla": vla,
        "freeze_vla": True,
        "window_size": metadata["window_size"],
        "use_future_prompt": True,
        "future_prompt_num_tokens": metadata["future_prompt_num_tokens"],
        "future_dino_dim": metadata["future_dino_dim"],
        "future_prompt_dropout_prob": 0.0,
        "future_prompt_shuffle_prob": 0.0,
        "use_future_gate": True,
        "future_gate_loss_coef": 0.0,
        "future_gate_min": metadata["future_gate_min"],
        "future_gate_max": metadata["future_gate_max"],
        "future_gate_tau": metadata["future_gate_tau"],
        "future_gate_init_bias": metadata["future_gate_init_bias"],
        "num_cameras": len(metadata["camera_names"]),
        "multi_image": metadata["multi_image"],
    }
    signature = inspect.signature(finetune.Wrapped_Model.__init__)
    accepts_var_kwargs = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    constructor_kwargs = (
        requested_kwargs
        if accepts_var_kwargs
        else {
            key: value
            for key, value in requested_kwargs.items()
            if key in signature.parameters
        }
    )
    ignored = sorted(set(requested_kwargs) - set(constructor_kwargs))
    if ignored:
        print(
            "Wrapped_Model compatibility mode: constructor does not accept "
            f"{ignored}; checkpoint weights will still be loaded strictly."
        )
    model = finetune.Wrapped_Model(**constructor_kwargs)
    if getattr(vla, "is_loaded_in_4bit", False):
        # bitsandbytes models reject a recursive `.to(...)`; move only the new
        # policy modules, while the quantized VLA already follows device_map.
        model.action_decoder.to(device)
        model.future_prompt_projector.to(device)
        model.future_prompt_norm.to(device)
        if model.camera_embedding is not None:
            model.camera_embedding.data = model.camera_embedding.data.to(device)
    else:
        model.to(device)
    model.action_decoder.load_state_dict(checkpoint["action_decoder"], strict=True)
    model.future_prompt_projector.load_state_dict(checkpoint["future_prompt_projector"], strict=True)
    model.future_prompt_norm.load_state_dict(checkpoint["future_prompt_norm"], strict=True)

    if model.camera_embedding is not None:
        if "camera_embedding" not in checkpoint:
            raise ValueError("Multi-image checkpoint is missing `camera_embedding`.")
        camera_embedding = checkpoint["camera_embedding"]
        if tuple(camera_embedding.shape) != tuple(model.camera_embedding.shape):
            raise ValueError(
                f"camera_embedding shape {tuple(camera_embedding.shape)} does not match "
                f"{tuple(model.camera_embedding.shape)}."
            )
        model.camera_embedding.data.copy_(
            camera_embedding.to(
                device=model.camera_embedding.device,
                dtype=model.camera_embedding.dtype,
            )
        )
    return model.eval()


class FutureGateCapture:
    """Capture the exact gate even when an older wrapper does not return it."""

    def __init__(self, torch_module: Any, action_decoder: Any):
        self.torch = torch_module
        self.value = None
        gate_module = getattr(action_decoder, "future_gate", None)
        if gate_module is None and hasattr(action_decoder, "net"):
            gate_module = getattr(action_decoder.net, "future_gate", None)
        if gate_module is None:
            raise ValueError("Loaded action decoder does not expose a `future_gate` module.")
        leaf_modules = [module for module in gate_module.modules() if module is not gate_module]
        self.output_is_probability = bool(
            leaf_modules and isinstance(leaf_modules[-1], torch_module.nn.Sigmoid)
        )
        self.handle = gate_module.register_forward_hook(self._hook)

    def _hook(self, _module: Any, _inputs: Any, output: Any) -> None:
        value = output if self.output_is_probability else self.torch.sigmoid(output)
        self.value = value.detach()

    def reset(self) -> None:
        self.value = None

    def pop(self) -> Any:
        if self.value is None:
            raise RuntimeError("The future_gate module was not called during model forward.")
        value = self.value
        self.value = None
        return value

    def close(self) -> None:
        self.handle.remove()


class VisualEvidenceTransform:
    """Add Figure-S2 evidence without changing the training transform contract.

    The wrapped LIBERO transform samples ``randomized_overlap`` with the first
    Python-random draw in ``__call__``.  We replay that draw from the saved RNG
    state, then restore the post-transform state, so the exported RGB frames
    exactly match the future prediction and target while preserving the normal
    validation stream.
    """

    def __init__(
        self,
        base_transform: Any,
        *,
        torch_module: Any,
        image_size: int,
        control_reference_code: int,
    ):
        self.base_transform = base_transform
        self.torch = torch_module
        self.image_size = image_size
        self.control_reference_code = control_reference_code

    @staticmethod
    def _decode_text(value: Any) -> str:
        if isinstance(value, bytes):
            return value.decode("utf-8")
        if isinstance(value, np.ndarray) and value.ndim == 0:
            return VisualEvidenceTransform._decode_text(value.item())
        return str(value)

    def _display_rgb(self, image: Image.Image) -> Any:
        resized = image.convert("RGB").resize(
            (self.image_size, self.image_size),
            Image.Resampling.BILINEAR,
        )
        array = np.asarray(resized, dtype=np.uint8).copy()
        return self.torch.from_numpy(array)

    def __call__(self, rlds_batch: Mapping[str, Any]) -> dict[str, Any]:
        random_state_before = random.getstate()
        output = self.base_transform(rlds_batch)
        random_state_after = random.getstate()
        try:
            random.setstate(random_state_before)
            randomized_overlap = random.randint(0, 1)
        finally:
            random.setstate(random_state_after)

        lam_camera_name = self.base_transform.lam_camera_name
        image_sequence = rlds_batch["observation"][f"image_{lam_camera_name}"]
        current_index = randomized_overlap
        target_index = self.base_transform.window_size - 1 + randomized_overlap
        current_image = Image.fromarray(np.asarray(image_sequence[current_index])).convert("RGB")
        target_image = Image.fromarray(np.asarray(image_sequence[target_index])).convert("RGB")

        # Match visualize_lam_uncontrol_heatmap.py: relevance is the per-patch
        # feature change caused by replacing the selected controllable code
        # with one fixed reference code.  It is not the decoder's global gate.
        current_tensor = self.base_transform.image_transform_lam(current_image)
        latent_action_idx = output["latent_action_idx"]
        reference_indices = self.torch.full_like(
            latent_action_idx,
            self.control_reference_code,
        )
        with self.torch.no_grad():
            reference_future = self.base_transform.action_tokenizer.decode_future_patches_from_current(
                current_tensor.unsqueeze(0),
                reference_indices,
            ).squeeze(0).squeeze(0).float().cpu()
        predicted_future = output["future_dino_patches"].float().cpu()
        if predicted_future.shape != reference_future.shape:
            raise ValueError(
                "Predicted and reference future features must align, got "
                f"{tuple(predicted_future.shape)} and {tuple(reference_future.shape)}."
            )
        action_relevance = self.torch.linalg.vector_norm(
            predicted_future - reference_future,
            dim=-1,
        )

        output["current_rgb"] = self._display_rgb(current_image)
        output["target_rgb"] = self._display_rgb(target_image)
        output["action_relevance"] = action_relevance
        output["frame_indices"] = self.torch.tensor(
            [current_index, target_index],
            dtype=self.torch.int16,
        )
        output["language_instruction"] = self._decode_text(
            rlds_batch["task"]["language_instruction"]
        )
        return output


class VisualEvidenceCollator:
    """Preserve optional visualization fields through the training collator."""

    TENSOR_KEYS = (
        "current_rgb",
        "target_rgb",
        "action_relevance",
        "frame_indices",
    )

    def __init__(self, base_collator: Any, torch_module: Any):
        self.base_collator = base_collator
        self.torch = torch_module

    def __call__(self, instances: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        batch = self.base_collator(instances)
        for key in self.TENSOR_KEYS:
            if any(key not in instance for instance in instances):
                raise ValueError(f"Visual-evidence instance is missing `{key}`.")
            batch[key] = self.torch.stack([instance[key] for instance in instances], dim=0)
        batch["language_instructions"] = [
            str(instance["language_instruction"]) for instance in instances
        ]
        return batch


def load_lam(finetune: Any, args: argparse.Namespace, device: Any) -> Any:
    from latent_action_model.genie.modules.lam import ControllableDINOLatentActionModel

    lam = ControllableDINOLatentActionModel(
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
    checkpoint = finetune.torch.load(args.lam_path, map_location="cpu")
    state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
    normalized_state = {
        key.replace("lam.", "", 1) if key.startswith("lam.") else key: value
        for key, value in state_dict.items()
    }
    lam.load_state_dict(normalized_state, strict=True)
    return lam.to(device).eval()


def build_validation_loader(
    finetune: Any,
    args: argparse.Namespace,
    processor: Any,
    lam: Any,
    model: Any,
    metadata: Mapping[str, Any],
) -> Any:
    batch_transform = finetune.RLDSBatchTransformLIBERO_withHis(
        lam,
        processor.tokenizer,
        image_transform=processor.image_processor.apply_transform,
        image_transform_lam=finetune.transforms.ToTensor(),
        prompt_builder_fn=(
            finetune.PurePromptBuilder
            if "v01" not in str(args.vla_path)
            else finetune.VicunaV15ChatPromptBuilder
        ),
        window_size=metadata["window_size"],
        use_future_prompt=True,
        camera_names=metadata["camera_names"],
        lam_camera_name=metadata["lam_camera_name"],
        multi_image=metadata["multi_image"],
    )
    if args.include_visual_evidence:
        batch_transform = VisualEvidenceTransform(
            batch_transform,
            torch_module=finetune.torch,
            image_size=args.visual_image_size,
            control_reference_code=args.control_reference_code,
        )
    dataset = finetune.RLDSDataset(
        args.data_root_dir,
        args.dataset_name,
        batch_transform,
        resize_resolution=tuple(model.vla.config.image_sizes),
        # In this RLDS implementation, validation applies
        # `dataset.take(shuffle_buffer_size).cache()`.  Therefore this must
        # match the requested collection size rather than 1.
        shuffle_buffer_size=args.max_samples,
        window_size=metadata["window_size"] + 1,
        train=False,
        image_aug=False,
        training_phase="post-training",
        load_camera_views=metadata["camera_names"],
    )
    collator = finetune.PaddedCollatorForActionPrediction_LIBERO(
        processor.tokenizer.model_max_length,
        processor.tokenizer.pad_token_id,
        padding_side="right",
    )
    if args.include_visual_evidence:
        collator = VisualEvidenceCollator(collator, finetune.torch)
    loader = finetune.DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=None,
        collate_fn=collator,
        num_workers=0,
    )
    return loader, len(dataset)


def move_batch_to_device(batch: dict[str, Any], torch_module: Any, device: Any) -> None:
    for key in ("input_ids", "attention_mask", "labels", "actions", "latent_action_idx"):
        batch[key] = batch[key].to(device)
    batch["pixel_values"] = batch["pixel_values"].to(device=device, dtype=torch_module.bfloat16)
    for key in ("future_dino_patches", "future_dino_targets"):
        if key not in batch:
            raise ValueError(f"Validation batch is missing `{key}`.")
        batch[key] = batch[key].to(device)


def normalized_domain_labels(
    batch: Mapping[str, Any],
    *,
    constant_domain: Optional[str],
    count: int,
) -> list[str]:
    if constant_domain is not None:
        return [constant_domain] * count
    names = batch.get("dataset_names")
    if names is None:
        return ["unknown"] * count
    labels: list[str] = []
    for value in names[:count]:
        if isinstance(value, bytes):
            labels.append(value.decode("utf-8"))
        else:
            labels.append(str(value))
    return labels


def save_records_atomic(
    output: Path,
    *,
    pred_batches: Sequence[np.ndarray],
    target_batches: Sequence[np.ndarray],
    gate_batches: Sequence[np.ndarray],
    domains: Sequence[str],
    sample_ids: Sequence[str],
    metadata: Mapping[str, Any],
    overwrite: bool,
    extra_batches: Optional[Mapping[str, Sequence[np.ndarray]]] = None,
    extra_records: Optional[Mapping[str, Any]] = None,
) -> None:
    if output.exists() and not overwrite:
        raise FileExistsError(f"{output} already exists; pass --overwrite to replace it.")
    if not pred_batches:
        raise RuntimeError("The held-out loader yielded no samples.")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp.npz")
    arrays = {
        "pred_future": np.concatenate(pred_batches, axis=0),
        "target_future": np.concatenate(target_batches, axis=0),
        "gate": np.concatenate(gate_batches, axis=0),
        "domain": np.asarray(domains),
        "sample_id": np.asarray(sample_ids),
        "metadata_json": np.asarray(json.dumps(dict(metadata), ensure_ascii=False)),
    }
    reserved_keys = set(arrays)
    for key, batches in (extra_batches or {}).items():
        if key in reserved_keys:
            raise ValueError(f"Extra batch key `{key}` would overwrite a required array.")
        if not batches:
            raise ValueError(f"Extra batch collection `{key}` is empty.")
        arrays[key] = np.concatenate(batches, axis=0)
    for key, value in (extra_records or {}).items():
        if key in arrays:
            raise ValueError(f"Extra record key `{key}` would overwrite another array.")
        arrays[key] = np.asarray(value)

    expected_samples = arrays["pred_future"].shape[0]
    for key, value in arrays.items():
        if key == "metadata_json":
            continue
        if np.asarray(value).ndim == 0:
            raise RuntimeError(f"Export array `{key}` must have a sample dimension.")
        if arrays[key].shape[0] != expected_samples:
            raise RuntimeError(f"Export array `{key}` has a mismatched sample count.")
    try:
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, output)
    except BaseException:
        if temporary.exists():
            temporary.unlink()
        raise


def main() -> None:
    args = parse_args()
    if args.max_samples <= 0:
        raise ValueError("`--max-samples` must be positive.")
    if args.batch_size <= 0:
        raise ValueError("`--batch-size` must be positive.")
    if args.visual_image_size <= 0:
        raise ValueError("`--visual-image-size` must be positive.")
    if not 0 <= args.control_reference_code < args.codebook_size:
        raise ValueError(
            "`--control-reference-code` must be in "
            f"[0, {args.codebook_size}), got {args.control_reference_code}."
        )
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"{args.output} already exists; pass --overwrite to replace it.")

    repo_root = resolve_repo_root(args.repo_root)
    finetune = load_finetune_module(repo_root)
    torch = finetune.torch
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("This collector requires a CUDA device for the VLA and LAM.")
    torch.cuda.set_device(device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    try:
        import tensorflow as tf

        tf.random.set_seed(args.seed)
    except ImportError:
        pass

    checkpoint = torch.load(args.action_decoder_path, map_location="cpu")
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Action decoder checkpoint must be a dictionary.")
    fallback_cameras = parse_camera_names(args.camera_names)
    metadata = checkpoint_metadata(
        checkpoint,
        fallback_window_size=args.window_size,
        fallback_camera_names=fallback_cameras,
        fallback_lam_camera_name=args.lam_camera_name,
    )
    print(
        "Checkpoint configuration: "
        f"window={metadata['window_size']}, cameras={metadata['camera_names']}, "
        f"multi_image={metadata['multi_image']}, future_tokens={metadata['future_prompt_num_tokens']}"
    )

    vla, processor = load_vla_and_processor(finetune, args.vla_path, device, args.load_in_4bit)
    model = load_wrapped_model(finetune, vla, checkpoint, metadata, device)
    lam = load_lam(finetune, args, device)
    loader, dataset_length = build_validation_loader(
        finetune,
        args,
        processor,
        lam,
        model,
        metadata,
    )

    storage_dtype = np.float16 if args.storage_dtype == "float16" else np.float32
    pred_batches: list[np.ndarray] = []
    target_batches: list[np.ndarray] = []
    gate_batches: list[np.ndarray] = []
    domain_names: list[str] = []
    sample_ids: list[str] = []
    visual_batches: dict[str, list[np.ndarray]] = {
        "current_rgb": [],
        "target_rgb": [],
        "action_relevance": [],
        "frame_indices": [],
    }
    language_instructions: list[str] = []
    collected = 0
    total_batches = min(math.ceil(dataset_length / args.batch_size), math.ceil(args.max_samples / args.batch_size))
    gate_capture = FutureGateCapture(torch, model.action_decoder)

    progress = finetune.tqdm.tqdm(loader, total=total_batches, desc="Collecting held-out gate records")
    try:
        with torch.inference_mode():
            for batch in progress:
                move_batch_to_device(batch, torch, device)
                gate_capture.reset()
                _, _, _, _, action_info = model(batch)
                future_gate = action_info.get("future_gate_values")
                if future_gate is None:
                    future_gate = gate_capture.pop()

                remaining = args.max_samples - collected
                take = min(remaining, int(batch["future_dino_patches"].shape[0]))
                pred_batches.append(
                    batch["future_dino_patches"][:take].detach().float().cpu().numpy().astype(storage_dtype)
                )
                target_batches.append(
                    batch["future_dino_targets"][:take].detach().float().cpu().numpy().astype(storage_dtype)
                )
                gate_batches.append(
                    future_gate[:take].detach().float().cpu().numpy().astype(np.float32)
                )
                domain_names.extend(
                    normalized_domain_labels(batch, constant_domain=args.domain, count=take)
                )
                sample_ids.extend(
                    f"{args.domain or args.dataset_name}-{index:06d}"
                    for index in range(collected, collected + take)
                )
                if args.include_visual_evidence:
                    for key in visual_batches:
                        value = batch[key][:take]
                        if hasattr(value, "detach"):
                            value = value.detach().cpu().numpy()
                        visual_batches[key].append(np.asarray(value))
                    language_instructions.extend(
                        str(value) for value in batch["language_instructions"][:take]
                    )
                collected += take
                progress.set_postfix(samples=collected)
                if collected >= args.max_samples:
                    break
    finally:
        gate_capture.close()

    export_metadata = {
        "vla_path": str(args.vla_path.resolve()),
        "repo_root": str(repo_root),
        "action_decoder_path": str(args.action_decoder_path.resolve()),
        "lam_path": str(args.lam_path.resolve()),
        "data_root_dir": str(args.data_root_dir.resolve()),
        "dataset_name": args.dataset_name,
        "split": "validation",
        "seed": args.seed,
        "storage_dtype": args.storage_dtype,
        "num_samples": collected,
        "num_future_patches": int(pred_batches[0].shape[1]),
        "prediction_source": (
            "rlds_chunk_pair_tokenizer_transition_spec"
        ),
        "include_visual_evidence": args.include_visual_evidence,
        "visual_image_size": args.visual_image_size if args.include_visual_evidence else None,
        "spatial_evidence": (
            "lam_control_intervention_l2"
            if args.include_visual_evidence
            else None
        ),
        "control_reference_code": (
            args.control_reference_code
            if args.include_visual_evidence
            else None
        ),
        **metadata,
    }
    # Tuples are valid JSON but normalize them to lists for an explicit schema.
    export_metadata["camera_names"] = list(export_metadata["camera_names"])
    save_records_atomic(
        args.output,
        pred_batches=pred_batches,
        target_batches=target_batches,
        gate_batches=gate_batches,
        domains=domain_names,
        sample_ids=sample_ids,
        metadata=export_metadata,
        overwrite=args.overwrite,
        extra_batches=visual_batches if args.include_visual_evidence else None,
        extra_records=(
            {"language_instruction": np.asarray(language_instructions)}
            if args.include_visual_evidence
            else None
        ),
    )
    pred_shape = (collected, *pred_batches[0].shape[1:])
    target_shape = (collected, *target_batches[0].shape[1:])
    gate_shape = (collected, *gate_batches[0].shape[1:])
    print(f"Saved {collected} held-out samples to: {args.output.resolve()}")
    print(f"Shapes: pred={pred_shape}, target={target_shape}, gate={gate_shape}")
    if args.include_visual_evidence:
        print(
            "Visual evidence: "
            f"current_rgb={np.concatenate(visual_batches['current_rgb']).shape}, "
            f"target_rgb={np.concatenate(visual_batches['target_rgb']).shape}, "
            f"action_relevance={np.concatenate(visual_batches['action_relevance']).shape}"
        )


if __name__ == "__main__":
    main()
