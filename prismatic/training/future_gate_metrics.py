"""Metrics and plotting utilities for future-feature gate diagnostics.

The current UniVLA typed dual-pool decoder produces a channel gate with shape
``[batch, hidden_dim]`` after spatial pooling.  This module deliberately keeps
global/channel gates separate from true spatial gates so that a global gate is
never presented as patch-level evidence.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

import numpy as np


Array = np.ndarray


@dataclass(frozen=True)
class GateAnalysisInputs:
    """Normalized inputs used by :func:`analyze_gate_arrays`."""

    patch_error: Array
    gate_score: Array
    level: str
    domains: Array
    sample_ids: Array


def _as_finite_float_array(value: Any, name: str) -> Array:
    array = np.asarray(value, dtype=np.float64)
    if array.size == 0:
        raise ValueError(f"`{name}` must not be empty.")
    if not np.isfinite(array).all():
        raise ValueError(f"`{name}` contains NaN or infinite values.")
    return array


def future_patch_error(pred_future: Any, target_future: Any, metric: str = "cosine") -> Array:
    """Return patch errors with shape ``[num_samples, num_patches]``."""

    pred = _as_finite_float_array(pred_future, "pred_future")
    target = _as_finite_float_array(target_future, "target_future")
    if pred.shape != target.shape:
        raise ValueError(
            f"`pred_future` and `target_future` must have the same shape, got "
            f"{pred.shape} and {target.shape}."
        )
    if pred.ndim != 3:
        raise ValueError(
            "Future features must have shape [num_samples, num_patches, feature_dim], "
            f"got {pred.shape}."
        )

    if metric == "cosine":
        eps = np.finfo(np.float64).eps
        pred_norm = np.linalg.norm(pred, axis=-1)
        target_norm = np.linalg.norm(target, axis=-1)
        cosine = np.sum(pred * target, axis=-1) / np.maximum(pred_norm * target_norm, eps)
        return 1.0 - np.clip(cosine, -1.0, 1.0)
    if metric == "mse":
        return np.mean(np.square(pred - target), axis=-1)
    raise ValueError(f"Unsupported error metric `{metric}`. Use `cosine` or `mse`.")


def normalize_gate(
    gate: Any,
    num_samples: int,
    num_patches: int,
    gate_level: str = "auto",
) -> tuple[Array, str]:
    """Reduce a gate to a scalar score at its honest analysis granularity.

    Returns:
        ``(score, "patch")`` for spatial gates, where score has shape ``[S, N]``.
        ``(score, "sample")`` for global/channel gates, where score has shape ``[S]``.
    """

    gate_array = _as_finite_float_array(gate, "gate")
    if gate_array.shape[0] != num_samples:
        raise ValueError(
            f"Gate batch dimension {gate_array.shape[0]} does not match {num_samples} samples."
        )
    if gate_level not in {"auto", "sample", "patch"}:
        raise ValueError("`gate_level` must be `auto`, `sample`, or `patch`.")
    if gate_level == "sample":
        if gate_array.ndim < 1 or gate_array.ndim > 3:
            raise ValueError(f"A sample gate must have 1 to 3 dimensions, got {gate_array.shape}.")
        return gate_array.reshape(num_samples, -1).mean(axis=-1), "sample"
    if gate_level == "patch":
        if gate_array.ndim == 2 and gate_array.shape[1] == num_patches:
            return gate_array, "patch"
        if gate_array.ndim == 3 and gate_array.shape[1] == num_patches:
            return gate_array.mean(axis=-1), "patch"
        raise ValueError(
            f"A patch gate must have shape [S, N] or [S, N, D], got {gate_array.shape} "
            f"with expected N={num_patches}."
        )
    if gate_array.ndim == 1:
        return gate_array, "sample"
    if gate_array.ndim == 2:
        if gate_array.shape[1] == num_patches:
            return gate_array, "patch"
        return gate_array.mean(axis=-1), "sample"
    if gate_array.ndim == 3:
        if gate_array.shape[1] == num_patches:
            return gate_array.mean(axis=-1), "patch"
        if gate_array.shape[1] == 1:
            return gate_array.mean(axis=(1, 2)), "sample"
    raise ValueError(
        "Gate must have shape [S], [S, D], [S, N], [S, 1, D], or [S, N, D]. "
        f"Received {gate_array.shape}, while the future feature grid has N={num_patches}."
    )


def prepare_inputs(
    pred_future: Any,
    target_future: Any,
    gate: Any,
    *,
    error_metric: str = "cosine",
    gate_level: str = "auto",
    domains: Optional[Any] = None,
    sample_ids: Optional[Any] = None,
) -> GateAnalysisInputs:
    patch_error = future_patch_error(pred_future, target_future, metric=error_metric)
    num_samples, num_patches = patch_error.shape
    gate_score, level = normalize_gate(
        gate,
        num_samples,
        num_patches,
        gate_level=gate_level,
    )

    if domains is None:
        normalized_domains = np.full(num_samples, "all", dtype=object)
    else:
        normalized_domains = np.asarray(domains).astype(str)
        if normalized_domains.shape != (num_samples,):
            raise ValueError(
                f"`domain` must have shape [{num_samples}], got {normalized_domains.shape}."
            )

    if sample_ids is None:
        normalized_sample_ids = np.arange(num_samples).astype(str)
    else:
        normalized_sample_ids = np.asarray(sample_ids).astype(str)
        if normalized_sample_ids.shape != (num_samples,):
            raise ValueError(
                f"`sample_id` must have shape [{num_samples}], got {normalized_sample_ids.shape}."
            )

    return GateAnalysisInputs(
        patch_error=patch_error,
        gate_score=gate_score,
        level=level,
        domains=normalized_domains,
        sample_ids=normalized_sample_ids,
    )


def _average_ranks(values: Array) -> Array:
    """Equivalent to rankdata(method="average") without a SciPy dependency."""

    values = np.asarray(values, dtype=np.float64).reshape(-1)
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(values.size, dtype=np.float64)
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1) + 1.0
        start = end
    return ranks


def spearman_correlation(x: Any, y: Any) -> float:
    x_array = _as_finite_float_array(x, "x").reshape(-1)
    y_array = _as_finite_float_array(y, "y").reshape(-1)
    if x_array.shape != y_array.shape:
        raise ValueError(f"Spearman inputs must have the same shape, got {x_array.shape} and {y_array.shape}.")
    if x_array.size < 2:
        return float("nan")

    x_rank = _average_ranks(x_array)
    y_rank = _average_ranks(y_array)
    x_centered = x_rank - x_rank.mean()
    y_centered = y_rank - y_rank.mean()
    denominator = np.linalg.norm(x_centered) * np.linalg.norm(y_centered)
    if denominator <= np.finfo(np.float64).eps:
        return float("nan")
    return float(np.dot(x_centered, y_centered) / denominator)


def binary_auroc(labels: Any, scores: Any) -> float:
    """Compute AUROC using average ranks, including correct handling of ties."""

    labels_array = np.asarray(labels, dtype=np.int64).reshape(-1)
    scores_array = _as_finite_float_array(scores, "scores").reshape(-1)
    if labels_array.shape != scores_array.shape:
        raise ValueError("AUROC labels and scores must have the same shape.")
    positive = labels_array == 1
    num_positive = int(positive.sum())
    num_negative = int(labels_array.size - num_positive)
    if num_positive == 0 or num_negative == 0:
        return float("nan")
    rank_sum = _average_ranks(scores_array)[positive].sum()
    return float(
        (rank_sum - num_positive * (num_positive + 1) / 2.0)
        / (num_positive * num_negative)
    )


def binary_average_precision(labels: Any, scores: Any) -> float:
    """Compute threshold-based average precision without scikit-learn."""

    labels_array = np.asarray(labels, dtype=np.int64).reshape(-1)
    scores_array = _as_finite_float_array(scores, "scores").reshape(-1)
    if labels_array.shape != scores_array.shape:
        raise ValueError("AUPRC labels and scores must have the same shape.")
    num_positive = int((labels_array == 1).sum())
    if num_positive == 0:
        return float("nan")

    order = np.argsort(-scores_array, kind="mergesort")
    labels_sorted = labels_array[order]
    scores_sorted = scores_array[order]
    distinct_end = np.r_[scores_sorted[1:] != scores_sorted[:-1], True]
    true_positive = np.cumsum(labels_sorted == 1)[distinct_end]
    false_positive = np.cumsum(labels_sorted == 0)[distinct_end]
    precision = true_positive / np.maximum(true_positive + false_positive, 1)
    recall = true_positive / num_positive
    recall_previous = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - recall_previous) * precision))


def equal_frequency_calibration(error: Any, gate: Any, num_bins: int = 10) -> list[dict[str, float]]:
    error_array = _as_finite_float_array(error, "error").reshape(-1)
    gate_array = _as_finite_float_array(gate, "gate").reshape(-1)
    if error_array.shape != gate_array.shape:
        raise ValueError("Calibration error and gate arrays must have the same shape.")
    if num_bins < 2:
        raise ValueError("`num_bins` must be at least 2.")

    order = np.argsort(error_array, kind="mergesort")
    chunks = np.array_split(order, min(num_bins, error_array.size))
    rows: list[dict[str, float]] = []
    for bin_index, indices in enumerate(chunks):
        if indices.size == 0:
            continue
        bin_gate = gate_array[indices]
        standard_error = (
            float(bin_gate.std(ddof=1) / math.sqrt(indices.size))
            if indices.size > 1
            else 0.0
        )
        rows.append(
            {
                "bin": int(bin_index),
                "count": int(indices.size),
                "mean_error": float(error_array[indices].mean()),
                "mean_gate": float(bin_gate.mean()),
                "gate_se": standard_error,
                "gate_ci95_low": float(bin_gate.mean() - 1.96 * standard_error),
                "gate_ci95_high": float(bin_gate.mean() + 1.96 * standard_error),
            }
        )
    return rows


def _metrics_for_flat_arrays(
    error: Array,
    gate: Array,
    *,
    bad_quantile: float,
    num_bins: int,
) -> tuple[dict[str, float], list[dict[str, float]]]:
    error = np.asarray(error, dtype=np.float64).reshape(-1)
    gate = np.asarray(gate, dtype=np.float64).reshape(-1)
    if error.size != gate.size:
        raise ValueError("Error and gate arrays must contain the same number of observations.")
    threshold = float(np.quantile(error, bad_quantile))
    bad = error >= threshold
    metrics = {
        "count": int(error.size),
        "mean_error": float(error.mean()),
        "mean_gate": float(gate.mean()),
        "spearman_error_gate": spearman_correlation(error, gate),
        "bad_threshold": threshold,
        "bad_rate": float(bad.mean()),
        "bad_detection_auroc": binary_auroc(bad, 1.0 - gate),
        "bad_detection_auprc": binary_average_precision(bad, 1.0 - gate),
    }
    return metrics, equal_frequency_calibration(error, gate, num_bins=num_bins)


def analyze_gate_arrays(
    pred_future: Any,
    target_future: Any,
    gate: Any,
    *,
    error_metric: str = "cosine",
    gate_level: str = "auto",
    domains: Optional[Any] = None,
    sample_ids: Optional[Any] = None,
    bad_quantile: float = 0.8,
    num_bins: int = 10,
) -> dict[str, Any]:
    """Compute aggregate and per-domain reliability metrics."""

    if not 0.0 < bad_quantile < 1.0:
        raise ValueError("`bad_quantile` must lie strictly between 0 and 1.")
    inputs = prepare_inputs(
        pred_future,
        target_future,
        gate,
        error_metric=error_metric,
        gate_level=gate_level,
        domains=domains,
        sample_ids=sample_ids,
    )
    if inputs.level == "patch":
        analysis_error = inputs.patch_error
        analysis_gate = inputs.gate_score
    else:
        analysis_error = inputs.patch_error.mean(axis=1)
        analysis_gate = inputs.gate_score

    overall, overall_calibration = _metrics_for_flat_arrays(
        analysis_error,
        analysis_gate,
        bad_quantile=bad_quantile,
        num_bins=num_bins,
    )
    domain_results: dict[str, Any] = {}
    for domain in sorted(set(inputs.domains.tolist())):
        sample_mask = inputs.domains == domain
        domain_error = analysis_error[sample_mask]
        domain_gate = analysis_gate[sample_mask]
        metrics, calibration = _metrics_for_flat_arrays(
            domain_error,
            domain_gate,
            bad_quantile=bad_quantile,
            num_bins=num_bins,
        )
        domain_results[str(domain)] = {
            "metrics": metrics,
            "calibration": calibration,
        }

    return {
        "analysis_level": inputs.level,
        "error_metric": error_metric,
        "bad_quantile": float(bad_quantile),
        "num_samples": int(inputs.patch_error.shape[0]),
        "num_patches": int(inputs.patch_error.shape[1]),
        "overall": overall,
        "calibration": overall_calibration,
        "domains": domain_results,
    }


def corruption_summary(records: Mapping[str, Any]) -> Optional[list[dict[str, float]]]:
    """Summarize a corruption sweep if the optional arrays are present."""

    if "sigma" not in records:
        return None
    sigma = _as_finite_float_array(records["sigma"], "sigma").reshape(-1)
    num_samples = sigma.size
    optional_keys = (
        "action_error_gated",
        "action_error_ungated",
        "success_gated",
        "success_ungated",
    )
    present = [key for key in optional_keys if key in records]
    has_gate = "mean_gate" in records or "gate" in records
    if not present and not has_gate:
        return None
    arrays: dict[str, Array] = {}
    if "mean_gate" in records:
        arrays["mean_gate"] = _as_finite_float_array(records["mean_gate"], "mean_gate").reshape(-1)
    elif "gate" in records:
        gate = _as_finite_float_array(records["gate"], "gate")
        if gate.shape[0] != num_samples:
            raise ValueError("`gate` must have the same number of rows as `sigma`.")
        arrays["mean_gate"] = gate.reshape(num_samples, -1).mean(axis=-1)
    for key in present:
        arrays[key] = _as_finite_float_array(records[key], key).reshape(-1)
        if arrays[key].size != num_samples:
            raise ValueError(f"`{key}` must have the same number of rows as `sigma`.")

    rows: list[dict[str, float]] = []
    for level in sorted(set(sigma.tolist())):
        mask = sigma == level
        row: dict[str, float] = {
            "sigma": float(level),
            "count": int(mask.sum()),
        }
        for key, array in arrays.items():
            row[f"mean_{key}"] = float(array[mask].mean())
            row[f"se_{key}"] = (
                float(array[mask].std(ddof=1) / math.sqrt(mask.sum()))
                if mask.sum() > 1
                else 0.0
            )
        rows.append(row)
    return rows


def _json_number(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_number(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_number(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_number(dict(payload)), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def flatten_metric_rows(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = [{"domain": "ALL", "analysis_level": result["analysis_level"], **result["overall"]}]
    for domain, domain_result in result["domains"].items():
        rows.append(
            {
                "domain": domain,
                "analysis_level": result["analysis_level"],
                **domain_result["metrics"],
            }
        )
    return rows


def flatten_calibration_rows(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = [{"domain": "ALL", **row} for row in result["calibration"]]
    for domain, domain_result in result["domains"].items():
        rows.extend({"domain": domain, **row} for row in domain_result["calibration"])
    return rows


def analysis_vectors(inputs: GateAnalysisInputs) -> tuple[Array, Array]:
    if inputs.level == "patch":
        return inputs.patch_error.reshape(-1), inputs.gate_score.reshape(-1)
    return inputs.patch_error.mean(axis=1), inputs.gate_score


def stratified_scatter_indices(
    error: Array,
    *,
    max_points: int,
    seed: int,
) -> Array:
    """Subsample across the full error range instead of hiding rare hard cases."""

    error = np.asarray(error).reshape(-1)
    if error.size <= max_points:
        return np.arange(error.size)
    rng = np.random.default_rng(seed)
    order = np.argsort(error, kind="mergesort")
    chunks = np.array_split(order, min(20, max_points))
    per_chunk = max(1, max_points // len(chunks))
    selected = [
        rng.choice(chunk, size=min(per_chunk, chunk.size), replace=False)
        for chunk in chunks
        if chunk.size
    ]
    indices = np.concatenate(selected)
    if indices.size < max_points:
        remaining = np.setdiff1d(np.arange(error.size), indices, assume_unique=False)
        extra = rng.choice(remaining, size=min(max_points - indices.size, remaining.size), replace=False)
        indices = np.concatenate([indices, extra])
    return np.sort(indices[:max_points])


def _normalize_image(image: Array) -> Array:
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[-1] not in (1, 3, 4):
        raise ValueError(f"RGB images must have shape [H, W, 3/4], got {image.shape}.")
    if np.issubdtype(image.dtype, np.integer):
        return np.clip(image[..., :3], 0, 255).astype(np.uint8)
    image = image[..., :3].astype(np.float64)
    if image.max(initial=0.0) <= 1.0:
        image = image * 255.0
    return np.clip(image, 0, 255).astype(np.uint8)


def pca_rgb(features: Any) -> Array:
    patches = _as_finite_float_array(features, "features")
    if patches.ndim != 2:
        raise ValueError(f"PCA features must have shape [N, D], got {patches.shape}.")
    side = int(math.isqrt(patches.shape[0]))
    if side * side != patches.shape[0]:
        raise ValueError(f"Patch count {patches.shape[0]} is not a square grid.")
    centered = patches - patches.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    projected = centered @ vh[: min(3, vh.shape[0])].T
    if projected.shape[1] < 3:
        projected = np.pad(projected, ((0, 0), (0, 3 - projected.shape[1])))
    output = np.zeros_like(projected)
    for channel in range(3):
        low, high = np.percentile(projected[:, channel], [1, 99])
        if high - low > 1e-12:
            output[:, channel] = np.clip(
                (projected[:, channel] - low) / (high - low),
                0.0,
                1.0,
            )
    return output.reshape(side, side, 3)


def select_case_indices(inputs: GateAnalysisInputs, max_cases: int = 6) -> list[tuple[str, int]]:
    """Choose representative successes and failures without using outcome labels."""

    sample_error = inputs.patch_error.mean(axis=1)
    sample_gate = (
        inputs.gate_score.mean(axis=1)
        if inputs.level == "patch"
        else inputs.gate_score
    )
    error_low, error_high = np.quantile(sample_error, [0.25, 0.75])
    gate_low, gate_high = np.quantile(sample_gate, [0.25, 0.75])
    categories = [
        ("accurate_high_gate", (sample_error <= error_low) & (sample_gate >= gate_high)),
        ("error_suppressed", (sample_error >= error_high) & (sample_gate <= gate_low)),
        ("gate_failure", (sample_error >= error_high) & (sample_gate >= gate_high)),
    ]
    selected: list[tuple[str, int]] = []
    per_category = max(1, max_cases // len(categories))
    for name, mask in categories:
        candidates = np.flatnonzero(mask)
        if candidates.size == 0:
            continue
        if name == "accurate_high_gate":
            score = -sample_error[candidates] + sample_gate[candidates]
        elif name == "error_suppressed":
            score = sample_error[candidates] - sample_gate[candidates]
        else:
            score = sample_error[candidates] + sample_gate[candidates]
        for index in candidates[np.argsort(-score, kind="mergesort")[:per_category]]:
            selected.append((name, int(index)))
    return selected[:max_cases]


def generate_plots(
    output_dir: Path,
    records: Mapping[str, Any],
    inputs: GateAnalysisInputs,
    result: Mapping[str, Any],
    *,
    max_scatter_points: int = 50_000,
    max_cases: int = 6,
    seed: int = 0,
) -> None:
    """Generate scatter, calibration, and optional spatial case figures."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    error, gate = analysis_vectors(inputs)
    indices = stratified_scatter_indices(error, max_points=max_scatter_points, seed=seed)

    figure, axis = plt.subplots(figsize=(6.4, 4.8))
    axis.scatter(error[indices], gate[indices], s=5, alpha=0.15, linewidths=0)
    if error.size >= 2:
        order = np.argsort(error, kind="mergesort")
        smooth_chunks = np.array_split(order, min(50, error.size))
        smooth_error = [error[chunk].mean() for chunk in smooth_chunks if chunk.size]
        smooth_gate = [gate[chunk].mean() for chunk in smooth_chunks if chunk.size]
        axis.plot(smooth_error, smooth_gate, color="black", linewidth=2, label="equal-frequency mean")
        axis.legend(frameon=False)
    axis.set_xlabel(f"Future prediction error ({result['error_metric']})")
    axis.set_ylabel("Gate weight")
    rho = result["overall"]["spearman_error_gate"]
    axis.set_title(f"{inputs.level}-level gate calibration | Spearman ρ={rho:.3f}")
    figure.tight_layout()
    figure.savefig(output_dir / "error_gate_scatter.png", dpi=180)
    plt.close(figure)

    calibration = result["calibration"]
    bin_error = np.asarray([row["mean_error"] for row in calibration])
    bin_gate = np.asarray([row["mean_gate"] for row in calibration])
    ci_low = np.asarray([row["gate_ci95_low"] for row in calibration])
    ci_high = np.asarray([row["gate_ci95_high"] for row in calibration])
    figure, axis = plt.subplots(figsize=(6.4, 4.8))
    axis.plot(bin_error, bin_gate, marker="o", linewidth=2)
    axis.fill_between(bin_error, ci_low, ci_high, alpha=0.2)
    axis.set_xlabel(f"Mean future prediction error ({result['error_metric']})")
    axis.set_ylabel("Mean gate weight")
    axis.set_title(f"{inputs.level}-level equal-frequency calibration")
    figure.tight_layout()
    figure.savefig(output_dir / "calibration_curve.png", dpi=180)
    plt.close(figure)

    if inputs.level != "patch":
        return
    if "pred_future" not in records:
        return
    pred_future = np.asarray(records["pred_future"])
    current_rgb = np.asarray(records["current_rgb"]) if "current_rgb" in records else None
    for category, sample_index in select_case_indices(inputs, max_cases=max_cases):
        error_map = inputs.patch_error[sample_index]
        gate_map = inputs.gate_score[sample_index]
        side = int(math.isqrt(error_map.size))
        if side * side != error_map.size:
            continue
        figure, axes = plt.subplots(1, 4, figsize=(15, 3.8))
        if current_rgb is None:
            axes[0].text(0.5, 0.5, "current_rgb\nnot exported", ha="center", va="center")
            axes[0].set_facecolor("0.9")
        else:
            axes[0].imshow(_normalize_image(current_rgb[sample_index]))
        axes[0].set_title("Current observation")
        axes[1].imshow(pca_rgb(pred_future[sample_index]), interpolation="bicubic")
        axes[1].set_title("Predicted future (PCA)")
        error_image = axes[2].imshow(error_map.reshape(side, side), cmap="magma", interpolation="bicubic")
        axes[2].set_title("Future error")
        figure.colorbar(error_image, ax=axes[2], fraction=0.046, pad=0.04)
        gate_image = axes[3].imshow(
            gate_map.reshape(side, side),
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
            interpolation="bicubic",
        )
        axes[3].set_title("Patch gate")
        figure.colorbar(gate_image, ax=axes[3], fraction=0.046, pad=0.04)
        for axis in axes:
            axis.axis("off")
        sample_id = inputs.sample_ids[sample_index]
        figure.suptitle(
            f"{category} | sample={sample_id} | domain={inputs.domains[sample_index]} | "
            f"error={error_map.mean():.4f}, gate={gate_map.mean():.4f}"
        )
        figure.tight_layout()
        safe_id = "".join(character if character.isalnum() or character in "-_" else "_" for character in sample_id)
        figure.savefig(output_dir / f"case_{category}_{safe_id}.png", dpi=180)
        plt.close(figure)


def run_corruption_sweep(
    decoder: Any,
    latent_action_tokens: Any,
    current_visual_embed: Any,
    future_visual_embed: Any,
    *,
    sigmas: Iterable[float],
    action_target: Optional[Any] = None,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Re-run a compatible decoder after corrupting its future embedding.

    The decoder must accept ``return_info=True`` and return
    ``(pred_action, {"future_gate": gate})``, as the training-time UniVLA
    ``ActionDecoder`` does. Noise is scaled by each sample's feature standard
    deviation, making sigma comparable across checkpoints.
    """

    import torch
    import torch.nn.functional as torch_functional

    generator = torch.Generator(device=future_visual_embed.device)
    generator.manual_seed(seed)
    feature_scale = future_visual_embed.float().std(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    rows: list[dict[str, Any]] = []
    was_training = decoder.training
    decoder.eval()
    try:
        with torch.no_grad():
            for sigma in sigmas:
                noise = torch.randn(
                    future_visual_embed.shape,
                    device=future_visual_embed.device,
                    dtype=torch.float32,
                    generator=generator,
                )
                corrupted = future_visual_embed + (
                    float(sigma) * feature_scale * noise
                ).to(future_visual_embed.dtype)
                prediction, info = decoder(
                    latent_action_tokens,
                    current_visual_embed,
                    corrupted,
                    return_info=True,
                )
                gate = info.get("future_gate")
                row: dict[str, Any] = {
                    "sigma": float(sigma),
                    "prediction": prediction.detach().float().cpu().numpy(),
                    "mean_gate": (
                        float(gate.detach().float().mean().cpu().item())
                        if gate is not None
                        else float("nan")
                    ),
                }
                if action_target is not None:
                    target = action_target.to(device=prediction.device, dtype=prediction.dtype)
                    row["action_l1"] = float(
                        torch_functional.l1_loss(prediction, target).detach().float().cpu().item()
                    )
                rows.append(row)
    finally:
        decoder.train(was_training)
    return rows
