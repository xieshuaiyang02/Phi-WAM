#!/usr/bin/env python3
"""Render the three-row qualitative reliability figure (Figure S2).

The input is the NPZ produced by ``collect_future_gate_validation.py`` with
``--include-visual-evidence``.  Predicted and target DINO features share one
PCA basis and one RGB scaling, patch errors share one color scale, and the
decoder's vector-valued gate is reported only as a sample-level mean.

The current decoder gate is computed after spatial pooling and must not be
reshaped into a patch map.  For that checkpoint, the final image column shows
the LAM controllable-code intervention effect exported as ``action_relevance``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = REPO_ROOT / "prismatic" / "training" / "future_gate_metrics.py"
METRICS_SPEC = importlib.util.spec_from_file_location(
    "future_gate_metrics_for_qualitative",
    METRICS_PATH,
)
if METRICS_SPEC is None or METRICS_SPEC.loader is None:
    raise RuntimeError(f"Could not load metrics module from {METRICS_PATH}.")
future_gate_metrics = importlib.util.module_from_spec(METRICS_SPEC)
sys.modules[METRICS_SPEC.name] = future_gate_metrics
METRICS_SPEC.loader.exec_module(future_gate_metrics)

prepare_inputs = future_gate_metrics.prepare_inputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create the publication-ready low/medium/high future-prediction "
            "quality figure from an evidence-augmented validation NPZ."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", type=Path, required=True, help="Evidence-augmented validation NPZ.")
    parser.add_argument("--output", type=Path, required=True, help="Output .png, .pdf, or .svg figure.")
    parser.add_argument(
        "--selection-output",
        type=Path,
        default=None,
        help="JSON sidecar recording selected samples and visualization scales.",
    )
    parser.add_argument(
        "--error-metric",
        choices=("cosine", "mse"),
        default="cosine",
        help="Patch-error definition; use cosine to match Figure S1.",
    )
    parser.add_argument(
        "--gate-level",
        choices=("auto", "sample", "patch"),
        default="sample",
        help="Current typed dual-pool checkpoints use sample-level channel gates.",
    )
    parser.add_argument(
        "--num-bins",
        type=int,
        default=10,
        help="Equal-frequency bins used for deterministic representative selection.",
    )
    parser.add_argument(
        "--bin-indices",
        default=None,
        help=(
            "Three comma-separated calibration-bin indices. By default uses "
            "the first, middle, and last bins (0,5,9 for ten bins)."
        ),
    )
    selection_group = parser.add_mutually_exclusive_group()
    selection_group.add_argument(
        "--sample-ids",
        default=None,
        help="Override automatic selection with exactly three comma-separated sample IDs.",
    )
    selection_group.add_argument(
        "--sample-indices",
        default=None,
        help="Override automatic selection with exactly three comma-separated zero-based indices.",
    )
    parser.add_argument(
        "--spatial-map",
        choices=("auto", "action-relevance", "gate"),
        default="auto",
        help=(
            "Spatial evidence in the last column. Auto uses a true patch gate "
            "when available, otherwise the exported action-conditioned effect."
        ),
    )
    parser.add_argument(
        "--pca-percentile",
        type=float,
        default=1.0,
        help="Shared lower/upper percentile clipping for each PCA RGB channel.",
    )
    parser.add_argument(
        "--error-percentile",
        type=float,
        default=99.0,
        help="Dataset-wide percentile used as the shared patch-error maximum.",
    )
    parser.add_argument(
        "--spatial-percentile",
        type=float,
        default=99.0,
        help="Dataset-wide percentile used for action-effect map scaling.",
    )
    parser.add_argument(
        "--overlay-alpha",
        type=float,
        default=0.72,
        help="Maximum opacity of the spatial map over the current RGB frame.",
    )
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--figure-width", type=float, default=13.2, help="Figure width in inches.")
    parser.add_argument("--figure-height", type=float, default=6.8, help="Figure height in inches.")
    return parser.parse_args()


def _parse_csv(value: Optional[str], *, name: str) -> Optional[list[str]]:
    if value is None:
        return None
    items = [item.strip() for item in value.split(",") if item.strip()]
    if len(items) != 3:
        raise ValueError(f"`{name}` must contain exactly three comma-separated values.")
    if len(set(items)) != len(items):
        raise ValueError(f"`{name}` must contain three distinct values.")
    return items


def _parse_three_ints(value: Optional[str], *, name: str) -> Optional[list[int]]:
    items = _parse_csv(value, name=name)
    if items is None:
        return None
    try:
        return [int(item) for item in items]
    except ValueError as error:
        raise ValueError(f"`{name}` must contain integers.") from error


def load_records(path: Path) -> dict[str, np.ndarray]:
    if path.suffix.lower() != ".npz":
        raise ValueError(f"Expected an .npz input, got `{path}`.")
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as archive:
        records = {key: archive[key] for key in archive.files}
    required = {
        "pred_future",
        "target_future",
        "gate",
        "current_rgb",
        "target_rgb",
    }
    missing = required - records.keys()
    if missing:
        extra_hint = ""
        if {"current_rgb", "target_rgb"} & missing:
            extra_hint = " Re-run the collector with `--include-visual-evidence`."
        raise ValueError(f"Input is missing required arrays {sorted(missing)}.{extra_hint}")
    return records


def _metadata(records: Mapping[str, np.ndarray]) -> dict[str, Any]:
    if "metadata_json" not in records:
        return {}
    raw = np.asarray(records["metadata_json"])
    if raw.ndim != 0:
        raise ValueError("`metadata_json` must be a scalar JSON string.")
    try:
        payload = json.loads(str(raw.item()))
    except json.JSONDecodeError as error:
        raise ValueError("`metadata_json` is not valid JSON.") from error
    return payload if isinstance(payload, dict) else {}


def _finite_array(value: Any, name: str, *, dtype: Any = np.float64) -> np.ndarray:
    array = np.asarray(value, dtype=dtype)
    if array.size == 0:
        raise ValueError(f"`{name}` must not be empty.")
    if not np.isfinite(array).all():
        raise ValueError(f"`{name}` contains NaN or infinite values.")
    return array


def _rgb_image(value: Any, name: str) -> np.ndarray:
    image = np.asarray(value)
    if image.ndim != 3 or image.shape[-1] not in (3, 4):
        raise ValueError(f"`{name}` must have shape [H, W, 3/4], got {image.shape}.")
    image = image[..., :3]
    if np.issubdtype(image.dtype, np.integer):
        return np.clip(image, 0, 255).astype(np.uint8)
    image = _finite_array(image, name)
    if float(image.max()) <= 1.0:
        image = image * 255.0
    return np.clip(image, 0.0, 255.0).astype(np.uint8)


def _square_side(num_patches: int) -> int:
    side = int(math.isqrt(num_patches))
    if side * side != num_patches:
        raise ValueError(f"Patch count {num_patches} is not a square grid.")
    return side


def sample_vectors(inputs: Any) -> tuple[np.ndarray, np.ndarray]:
    sample_error = np.asarray(inputs.patch_error, dtype=np.float64).mean(axis=1)
    if inputs.level == "patch":
        sample_gate = np.asarray(inputs.gate_score, dtype=np.float64).mean(axis=1)
    else:
        sample_gate = np.asarray(inputs.gate_score, dtype=np.float64)
    return sample_error, sample_gate


def _equal_frequency_chunks(values: np.ndarray, num_bins: int) -> list[np.ndarray]:
    if num_bins < 3:
        raise ValueError("`--num-bins` must be at least 3.")
    if values.size < num_bins:
        raise ValueError(
            f"Cannot form {num_bins} non-empty bins from only {values.size} samples."
        )
    order = np.argsort(values, kind="mergesort")
    return [chunk for chunk in np.array_split(order, num_bins) if chunk.size]


def calibration_medoid_selection(
    sample_error: np.ndarray,
    sample_gate: np.ndarray,
    *,
    num_bins: int,
    bin_indices: Sequence[int],
) -> tuple[list[int], list[dict[str, Any]]]:
    """Select the transition nearest each chosen bin's (error, gate) centroid."""

    chunks = _equal_frequency_chunks(sample_error, num_bins)
    if len(bin_indices) != 3 or len(set(bin_indices)) != 3:
        raise ValueError("Exactly three distinct calibration bins are required.")
    if any(index < 0 or index >= len(chunks) for index in bin_indices):
        raise ValueError(
            f"Bin indices must be in [0, {len(chunks)}), got {list(bin_indices)}."
        )
    if list(bin_indices) != sorted(bin_indices):
        raise ValueError("Bin indices must be ordered from low to high error.")

    global_error_scale = max(float(sample_error.std()), np.finfo(np.float64).eps)
    global_gate_scale = max(float(sample_gate.std()), np.finfo(np.float64).eps)
    selected: list[int] = []
    details: list[dict[str, Any]] = []
    for bin_index in bin_indices:
        candidates = chunks[bin_index]
        mean_error = float(sample_error[candidates].mean())
        mean_gate = float(sample_gate[candidates].mean())
        # Global scales prevent a very narrow within-bin range from making the
        # medoid unstable while treating error and gate as comparable axes.
        distance = np.square(
            (sample_error[candidates] - mean_error) / global_error_scale
        ) + np.square(
            (sample_gate[candidates] - mean_gate) / global_gate_scale
        )
        sample_index = int(candidates[int(np.argmin(distance))])
        selected.append(sample_index)
        details.append(
            {
                "selection_rule": "equal_frequency_bin_medoid",
                "bin": int(bin_index),
                "bin_count": int(candidates.size),
                "bin_mean_error": mean_error,
                "bin_mean_gate": mean_gate,
            }
        )
    return selected, details


def explicit_selection(
    *,
    sample_ids: np.ndarray,
    requested_ids: Optional[Sequence[str]],
    requested_indices: Optional[Sequence[int]],
    num_samples: int,
) -> tuple[list[int], list[dict[str, Any]]]:
    if requested_ids is not None:
        id_to_index: dict[str, int] = {}
        for index, sample_id in enumerate(sample_ids.astype(str).tolist()):
            if sample_id in id_to_index:
                raise ValueError(f"`sample_id` is not unique: {sample_id!r}.")
            id_to_index[sample_id] = index
        unknown = [sample_id for sample_id in requested_ids if sample_id not in id_to_index]
        if unknown:
            raise ValueError(f"Unknown sample IDs: {unknown}.")
        indices = [id_to_index[sample_id] for sample_id in requested_ids]
        return indices, [{"selection_rule": "explicit_sample_id"} for _ in indices]

    if requested_indices is None:
        raise ValueError("No explicit selection was provided.")
    if any(index < 0 or index >= num_samples for index in requested_indices):
        raise ValueError(
            f"Sample indices must be in [0, {num_samples}), got {list(requested_indices)}."
        )
    return list(requested_indices), [
        {"selection_rule": "explicit_sample_index"} for _ in requested_indices
    ]


def fit_shared_pca(
    pred_future: np.ndarray,
    target_future: np.ndarray,
    selected_indices: Sequence[int],
    *,
    percentile: float,
) -> tuple[dict[tuple[str, int], np.ndarray], dict[str, Any]]:
    """Fit one PCA/color transform to every predicted and target panel."""

    if not 0.0 <= percentile < 50.0:
        raise ValueError("`--pca-percentile` must be in [0, 50).")
    panels: list[tuple[str, int, np.ndarray]] = []
    for sample_index in selected_indices:
        panels.append(("pred", sample_index, pred_future[sample_index]))
        panels.append(("target", sample_index, target_future[sample_index]))
    matrix = np.concatenate(
        [np.asarray(panel, dtype=np.float32) for _, _, panel in panels],
        axis=0,
    )
    center = matrix.mean(axis=0, keepdims=True)
    centered = matrix - center
    _, singular_values, vh = np.linalg.svd(centered, full_matrices=False)
    component_count = min(3, vh.shape[0])
    components = vh[:component_count].T
    for component_index in range(component_count):
        loading = components[:, component_index]
        pivot = int(np.argmax(np.abs(loading)))
        if loading[pivot] < 0:
            components[:, component_index] *= -1.0
    if component_count < 3:
        components = np.pad(components, ((0, 0), (0, 3 - component_count)))

    all_projected = centered @ components
    channel_limits: list[tuple[float, float]] = []
    for channel_index in range(3):
        low, high = np.percentile(
            all_projected[:, channel_index],
            [percentile, 100.0 - percentile],
        )
        if high - low <= 1e-12:
            high = low + 1.0
        channel_limits.append((float(low), float(high)))

    rgb_panels: dict[tuple[str, int], np.ndarray] = {}
    for kind, sample_index, panel in panels:
        projected = (np.asarray(panel, dtype=np.float32) - center) @ components
        rgb = np.zeros((projected.shape[0], 3), dtype=np.float32)
        for channel_index, (low, high) in enumerate(channel_limits):
            rgb[:, channel_index] = np.clip(
                (projected[:, channel_index] - low) / (high - low),
                0.0,
                1.0,
            )
        side = _square_side(rgb.shape[0])
        rgb_panels[(kind, sample_index)] = rgb.reshape(side, side, 3)

    squared = np.square(singular_values.astype(np.float64))
    denominator = float(squared.sum())
    explained = (
        (squared[:component_count] / denominator).tolist()
        if denominator > np.finfo(np.float64).eps
        else [0.0] * component_count
    )
    while len(explained) < 3:
        explained.append(0.0)
    return rgb_panels, {
        "scope": "six_selected_pred_and_target_feature_grids",
        "percentile": float(percentile),
        "channel_limits": [[low, high] for low, high in channel_limits],
        "explained_variance_ratio": explained,
    }


def spatial_evidence(
    records: Mapping[str, np.ndarray],
    inputs: Any,
    requested: str,
) -> tuple[np.ndarray, str, str]:
    if requested == "gate" or (requested == "auto" and inputs.level == "patch"):
        if inputs.level != "patch":
            raise ValueError(
                "The loaded gate is sample/channel-level and cannot be rendered as a patch map. "
                "Use `--spatial-map action-relevance` with an evidence-augmented NPZ."
            )
        return (
            _finite_array(inputs.gate_score, "patch gate"),
            "Patch gate",
            "decoder_patch_gate",
        )

    if "action_relevance" not in records:
        raise ValueError(
            "No spatial `action_relevance` array is present. Re-run the collector "
            "with `--include-visual-evidence`; do not reshape the global channel gate."
        )
    relevance = _finite_array(records["action_relevance"], "action_relevance")
    if relevance.ndim == 3 and relevance.shape[-1] == 1:
        relevance = relevance[..., 0]
    if relevance.ndim != 2:
        raise ValueError(
            "`action_relevance` must have shape [S, N] or [S, N, 1], "
            f"got {relevance.shape}."
        )
    if relevance.shape != inputs.patch_error.shape:
        raise ValueError(
            "`action_relevance` must align with the future patch grid, got "
            f"{relevance.shape} versus {inputs.patch_error.shape}."
        )
    return (
        relevance,
        "Action-conditioned\neffect",
        "lam_controllable_code_effect_vs_reference_code",
    )


def _robust_upper(values: np.ndarray, percentile: float, name: str) -> float:
    if not 50.0 < percentile <= 100.0:
        raise ValueError(f"`{name}` must be in (50, 100].")
    upper = float(np.percentile(values, percentile))
    if upper <= np.finfo(np.float64).eps:
        upper = float(values.max(initial=0.0))
    if upper <= np.finfo(np.float64).eps:
        upper = 1.0
    return upper


def render_figure(
    *,
    output: Path,
    records: Mapping[str, np.ndarray],
    inputs: Any,
    selected_indices: Sequence[int],
    sample_error: np.ndarray,
    sample_gate: np.ndarray,
    pca_panels: Mapping[tuple[str, int], np.ndarray],
    spatial_maps: np.ndarray,
    spatial_title: str,
    error_metric: str,
    error_vmax: float,
    spatial_vmin: float,
    spatial_vmax: float,
    overlay_alpha: float,
    figure_width: float,
    figure_height: float,
    dpi: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    if not 0.0 <= overlay_alpha <= 1.0:
        raise ValueError("`--overlay-alpha` must be in [0, 1].")
    if dpi <= 0:
        raise ValueError("`--dpi` must be positive.")
    if figure_width <= 0 or figure_height <= 0:
        raise ValueError("Figure dimensions must be positive.")

    row_labels = ("Low error", "Medium error", "High error")
    error_title = "Patch cosine\nerror" if error_metric == "cosine" else "Patch MSE"
    column_titles = (
        "Current\nobservation",
        "GT chunk-end\nobservation",
        "Predicted consequence\n(shared PCA)",
        "GT chunk-end features\n(shared PCA)",
        error_title,
        spatial_title,
    )

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 9.0,
            "axes.titlesize": 9.5,
        }
    )
    figure = plt.figure(figsize=(figure_width, figure_height), facecolor="white")
    grid = figure.add_gridspec(
        4,
        7,
        height_ratios=(1.0, 1.0, 1.0, 0.075),
        width_ratios=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.85),
        hspace=0.10,
        wspace=0.075,
    )
    axes = [
        [figure.add_subplot(grid[row, column]) for column in range(6)]
        for row in range(3)
    ]
    metric_axes = [figure.add_subplot(grid[row, 6]) for row in range(3)]

    error_image = None
    spatial_image = None
    for row, sample_index in enumerate(selected_indices):
        current_rgb = _rgb_image(records["current_rgb"][sample_index], "current_rgb")
        target_rgb = _rgb_image(records["target_rgb"][sample_index], "target_rgb")
        error_map = np.asarray(inputs.patch_error[sample_index], dtype=np.float64)
        relevance_map = np.asarray(spatial_maps[sample_index], dtype=np.float64)
        side = _square_side(error_map.size)
        if relevance_map.size != error_map.size:
            raise ValueError("Spatial evidence and patch error must have the same patch count.")

        axes[row][0].imshow(current_rgb)
        axes[row][1].imshow(target_rgb)
        axes[row][2].imshow(
            pca_panels[("pred", sample_index)],
            interpolation="nearest",
        )
        axes[row][3].imshow(
            pca_panels[("target", sample_index)],
            interpolation="nearest",
        )
        error_image = axes[row][4].imshow(
            error_map.reshape(side, side),
            cmap="magma",
            vmin=0.0,
            vmax=error_vmax,
            interpolation="nearest",
        )

        axes[row][5].imshow(current_rgb)
        spatial_grid = relevance_map.reshape(side, side)
        normalized_spatial = np.clip(
            (spatial_grid - spatial_vmin) / max(spatial_vmax - spatial_vmin, 1e-12),
            0.0,
            1.0,
        )
        spatial_alpha = overlay_alpha * np.power(normalized_spatial, 0.65)
        spatial_image = axes[row][5].imshow(
            spatial_grid,
            cmap="viridis",
            vmin=spatial_vmin,
            vmax=spatial_vmax,
            interpolation="bilinear",
            alpha=spatial_alpha,
            extent=(-0.5, current_rgb.shape[1] - 0.5, current_rgb.shape[0] - 0.5, -0.5),
        )

        for column, axis in enumerate(axes[row]):
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
            if row == 0:
                axis.set_title(column_titles[column], fontweight="semibold", pad=6)
        axes[row][0].set_ylabel(
            row_labels[row],
            rotation=0,
            ha="right",
            va="center",
            labelpad=28,
            fontweight="semibold",
        )

        metric_axis = metric_axes[row]
        metric_axis.set_axis_off()
        if row == 0:
            metric_axis.set_title("Sample metrics", fontweight="semibold", pad=6)
        error_label = "Cosine error" if error_metric == "cosine" else "MSE"
        metric_axis.text(
            0.04,
            0.52,
            f"{error_label}: {sample_error[sample_index]:.3f}\n"
            f"Mean gate: {sample_gate[sample_index]:.3f}",
            transform=metric_axis.transAxes,
            ha="left",
            va="center",
            linespacing=1.6,
            fontsize=9.2,
        )

    if error_image is None or spatial_image is None:
        raise RuntimeError("No qualitative rows were rendered.")
    error_color_axis = figure.add_subplot(grid[3, 4])
    error_colorbar = figure.colorbar(
        ScalarMappable(norm=Normalize(0.0, error_vmax), cmap="magma"),
        cax=error_color_axis,
        orientation="horizontal",
        extend="max",
    )
    error_colorbar.ax.tick_params(labelsize=7, length=2)

    spatial_color_axis = figure.add_subplot(grid[3, 5])
    spatial_colorbar = figure.colorbar(
        ScalarMappable(
            norm=Normalize(spatial_vmin, spatial_vmax),
            cmap="viridis",
        ),
        cax=spatial_color_axis,
        orientation="horizontal",
        extend="max" if spatial_vmax < float(spatial_maps.max()) else "neither",
    )
    spatial_colorbar.ax.tick_params(labelsize=7, length=2)

    figure.subplots_adjust(
        left=0.075,
        right=0.995,
        top=0.94,
        bottom=0.075,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output,
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=0.04,
    )
    plt.close(figure)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def main() -> None:
    args = parse_args()
    if args.output.suffix.lower() not in {".png", ".pdf", ".svg"}:
        raise ValueError("`--output` must end in .png, .pdf, or .svg.")

    records = load_records(args.input)
    inputs = prepare_inputs(
        records["pred_future"],
        records["target_future"],
        records["gate"],
        error_metric=args.error_metric,
        gate_level=args.gate_level,
        domains=records.get("domain"),
        sample_ids=records.get("sample_id"),
    )
    sample_error, sample_gate = sample_vectors(inputs)
    num_samples, num_patches = inputs.patch_error.shape
    _square_side(num_patches)

    for image_key in ("current_rgb", "target_rgb"):
        if np.asarray(records[image_key]).shape[0] != num_samples:
            raise ValueError(f"`{image_key}` has a mismatched sample count.")

    sample_ids = (
        np.asarray(records["sample_id"]).astype(str)
        if "sample_id" in records
        else np.arange(num_samples).astype(str)
    )
    requested_ids = _parse_csv(args.sample_ids, name="--sample-ids")
    requested_indices = _parse_three_ints(args.sample_indices, name="--sample-indices")
    if requested_ids is not None or requested_indices is not None:
        selected_indices, selection_details = explicit_selection(
            sample_ids=sample_ids,
            requested_ids=requested_ids,
            requested_indices=requested_indices,
            num_samples=num_samples,
        )
        ordering = np.argsort(sample_error[selected_indices], kind="mergesort")
        selected_indices = [selected_indices[int(position)] for position in ordering]
        selection_details = [selection_details[int(position)] for position in ordering]
    else:
        bin_indices = _parse_three_ints(args.bin_indices, name="--bin-indices")
        if bin_indices is None:
            bin_indices = [0, args.num_bins // 2, args.num_bins - 1]
        selected_indices, selection_details = calibration_medoid_selection(
            sample_error,
            sample_gate,
            num_bins=args.num_bins,
            bin_indices=bin_indices,
        )

    pred_future = _finite_array(records["pred_future"], "pred_future", dtype=np.float32)
    target_future = _finite_array(records["target_future"], "target_future", dtype=np.float32)
    pca_panels, pca_info = fit_shared_pca(
        pred_future,
        target_future,
        selected_indices,
        percentile=args.pca_percentile,
    )
    spatial_maps, spatial_title, spatial_definition = spatial_evidence(
        records,
        inputs,
        args.spatial_map,
    )
    error_vmax = _robust_upper(
        np.asarray(inputs.patch_error, dtype=np.float64),
        args.error_percentile,
        "--error-percentile",
    )
    if spatial_definition == "decoder_patch_gate":
        spatial_vmin, spatial_vmax = 0.0, 1.0
    else:
        spatial_vmin = 0.0
        spatial_vmax = _robust_upper(
            spatial_maps,
            args.spatial_percentile,
            "--spatial-percentile",
        )

    render_figure(
        output=args.output,
        records=records,
        inputs=inputs,
        selected_indices=selected_indices,
        sample_error=sample_error,
        sample_gate=sample_gate,
        pca_panels=pca_panels,
        spatial_maps=spatial_maps,
        spatial_title=spatial_title,
        error_metric=args.error_metric,
        error_vmax=error_vmax,
        spatial_vmin=spatial_vmin,
        spatial_vmax=spatial_vmax,
        overlay_alpha=args.overlay_alpha,
        figure_width=args.figure_width,
        figure_height=args.figure_height,
        dpi=args.dpi,
    )

    metadata = _metadata(records)
    sidecar_path = args.selection_output
    if sidecar_path is None:
        sidecar_path = args.output.with_name(f"{args.output.stem}_selection.json")
    row_labels = ("low", "medium", "high")
    selection_rows: list[dict[str, Any]] = []
    for row_label, sample_index, detail in zip(
        row_labels,
        selected_indices,
        selection_details,
    ):
        row = {
            "row": row_label,
            "sample_index": int(sample_index),
            "sample_id": str(sample_ids[sample_index]),
            "domain": str(inputs.domains[sample_index]),
            "prediction_error": float(sample_error[sample_index]),
            "mean_gate": float(sample_gate[sample_index]),
            **detail,
        }
        if "language_instruction" in records:
            row["language_instruction"] = str(
                np.asarray(records["language_instruction"])[sample_index]
            )
        if "frame_indices" in records:
            row["frame_indices"] = (
                np.asarray(records["frame_indices"])[sample_index].astype(int).tolist()
            )
        selection_rows.append(row)

    sidecar = {
        "figure": "Figure S2 qualitative prediction reliability",
        "input": str(args.input.resolve()),
        "output": str(args.output.resolve()),
        "num_samples": int(num_samples),
        "feature_grid": [_square_side(num_patches), _square_side(num_patches)],
        "error_metric": args.error_metric,
        "gate_level": inputs.level,
        "gate_statistic": "mean_over_gate_dimensions",
        "spatial_map": spatial_definition,
        "spatial_map_is_reliability_gate": spatial_definition == "decoder_patch_gate",
        "error_scale": {"vmin": 0.0, "vmax": error_vmax, "percentile": args.error_percentile},
        "spatial_scale": {
            "vmin": spatial_vmin,
            "vmax": spatial_vmax,
            "percentile": (
                None
                if spatial_definition == "decoder_patch_gate"
                else args.spatial_percentile
            ),
        },
        "pca": pca_info,
        "collector_metadata": metadata,
        "rows": selection_rows,
    }
    sidecar_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar_path.write_text(
        json.dumps(_json_safe(sidecar), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"Figure S2: {args.output.resolve()}")
    print(f"Selection record: {sidecar_path.resolve()}")
    for row in selection_rows:
        print(
            f"{row['row']:>6}: sample={row['sample_id']} "
            f"error={row['prediction_error']:.6f} gate={row['mean_gate']:.6f}"
        )
    if spatial_definition != "decoder_patch_gate":
        print(
            "NOTE: the spatial panel is a controllable-code intervention effect; "
            "the reliability gate is reported only by its sample-level mean."
        )


if __name__ == "__main__":
    main()
