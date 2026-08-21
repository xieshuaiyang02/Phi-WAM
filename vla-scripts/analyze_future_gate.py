#!/usr/bin/env python3
"""Analyze whether a future-feature gate tracks future prediction error.

Example:
    python vla-scripts/analyze_future_gate.py \
        --input artifacts/future_gate_val.npz \
        --output-dir artifacts/future_gate_report
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = REPO_ROOT / "prismatic" / "training" / "future_gate_metrics.py"
METRICS_SPEC = importlib.util.spec_from_file_location("future_gate_metrics", METRICS_PATH)
if METRICS_SPEC is None or METRICS_SPEC.loader is None:
    raise RuntimeError(f"Could not load metrics module from {METRICS_PATH}.")
future_gate_metrics = importlib.util.module_from_spec(METRICS_SPEC)
sys.modules[METRICS_SPEC.name] = future_gate_metrics
METRICS_SPEC.loader.exec_module(future_gate_metrics)

analyze_gate_arrays = future_gate_metrics.analyze_gate_arrays
corruption_summary = future_gate_metrics.corruption_summary
flatten_calibration_rows = future_gate_metrics.flatten_calibration_rows
flatten_metric_rows = future_gate_metrics.flatten_metric_rows
generate_plots = future_gate_metrics.generate_plots
prepare_inputs = future_gate_metrics.prepare_inputs
write_csv = future_gate_metrics.write_csv
write_json = future_gate_metrics.write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute error-gate Spearman correlation, equal-frequency calibration, "
            "and bad-region detection metrics from exported validation arrays."
        )
    )
    parser.add_argument("--input", type=Path, required=True, help="Input .npz file.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for reports and figures.")
    parser.add_argument(
        "--error-metric",
        choices=("cosine", "mse"),
        default="cosine",
        help="Patch-level future prediction error (default: cosine).",
    )
    parser.add_argument(
        "--gate-level",
        choices=("auto", "sample", "patch"),
        default="auto",
        help=(
            "Gate granularity. Set this explicitly when channel count equals patch count; "
            "the current typed dual-pool decoder uses `sample`."
        ),
    )
    parser.add_argument(
        "--bad-quantile",
        type=float,
        default=0.8,
        help="Error quantile used to define an unreliable item (default: 0.8).",
    )
    parser.add_argument("--num-bins", type=int, default=10, help="Number of equal-frequency calibration bins.")
    parser.add_argument(
        "--max-scatter-points",
        type=int,
        default=50_000,
        help="Maximum plotted points; metrics always use all observations.",
    )
    parser.add_argument("--max-cases", type=int, default=6, help="Maximum spatial case panels.")
    parser.add_argument("--seed", type=int, default=0, help="Seed used only for plot subsampling.")
    parser.add_argument("--no-plots", action="store_true", help="Write tables without importing matplotlib.")
    return parser.parse_args()


def load_records(path: Path) -> dict[str, np.ndarray]:
    if path.suffix.lower() != ".npz":
        raise ValueError(f"Expected an .npz input file, got `{path}`.")
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as archive:
        records = {key: archive[key] for key in archive.files}
    missing = {"pred_future", "target_future", "gate"} - records.keys()
    if missing:
        raise ValueError(
            f"Input is missing required arrays {sorted(missing)}. "
            "Required: pred_future, target_future, gate."
        )
    return records


def main() -> None:
    args = parse_args()
    records = load_records(args.input)
    domains = records.get("domain")
    sample_ids = records.get("sample_id")
    result = analyze_gate_arrays(
        records["pred_future"],
        records["target_future"],
        records["gate"],
        error_metric=args.error_metric,
        gate_level=args.gate_level,
        domains=domains,
        sample_ids=sample_ids,
        bad_quantile=args.bad_quantile,
        num_bins=args.num_bins,
    )
    corruption = corruption_summary(records)
    if corruption is not None:
        result["corruption_sweep"] = corruption

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "metrics.json", result)
    write_csv(args.output_dir / "metrics.csv", flatten_metric_rows(result))
    write_csv(args.output_dir / "calibration.csv", flatten_calibration_rows(result))
    if corruption is not None:
        write_csv(args.output_dir / "corruption_sweep.csv", corruption)

    if not args.no_plots:
        inputs = prepare_inputs(
            records["pred_future"],
            records["target_future"],
            records["gate"],
            error_metric=args.error_metric,
            gate_level=args.gate_level,
            domains=domains,
            sample_ids=sample_ids,
        )
        generate_plots(
            args.output_dir,
            records,
            inputs,
            result,
            max_scatter_points=args.max_scatter_points,
            max_cases=args.max_cases,
            seed=args.seed,
        )

    overall = result["overall"]
    print(f"Analysis level: {result['analysis_level']}")
    print(f"Observations: {overall['count']}")
    print(f"Spearman(error, gate): {overall['spearman_error_gate']:.6f}")
    print(f"Bad-item AUROC using 1-gate: {overall['bad_detection_auroc']:.6f}")
    print(f"Bad-item AUPRC using 1-gate: {overall['bad_detection_auprc']:.6f}")
    print(f"Report: {args.output_dir.resolve()}")
    if result["analysis_level"] == "sample":
        print(
            "NOTE: the exported gate is global/channel-wise, so these are sample-level metrics. "
            "No patch-level gate claim is made."
        )


if __name__ == "__main__":
    main()
