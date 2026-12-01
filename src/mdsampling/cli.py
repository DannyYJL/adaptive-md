"""Command-line tools for sampling a user-provided plain XYZ trajectory."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

from .io import read_xyz, write_xyz
from .sampling import adaptive_sample, uniform_sample
from .metrics import reconstruct_linear, reconstruction_metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description="Adaptive temporal sampling for MD visualization")
    sub = parser.add_subparsers(dest="command", required=True)
    compare = sub.add_parser("compare", help="Sample XYZ and compare an exactly equal-size uniform baseline")
    compare.add_argument("input", type=Path)
    compare.add_argument("--rms-threshold", type=float, required=True, help="RMS Euclidean displacement in input coordinate units")
    compare.add_argument("--max-threshold", type=float, default=None, help="Optional maximum atom displacement trigger")
    compare.add_argument("--max-gap", type=int, default=None, help="Optional maximum number of input-frame intervals")
    compare.add_argument("--dt", type=float, default=1.0, help="Frame time interval when XYZ comments omit all timestamps")
    compare.add_argument("--output", type=Path, default=Path("demo-output"))
    compare.add_argument("--animate", action="store_true", help="Also save a synchronized comparison GIF")
    args = parser.parse_args(argv)
    try:
        trajectory = read_xyz(args.input, dt=args.dt)
        start = perf_counter()
        adaptive = adaptive_sample(trajectory.positions, args.rms_threshold, args.max_threshold, args.max_gap)
        elapsed = (perf_counter() - start) * 1000
        uniform = uniform_sample(len(trajectory.times), len(adaptive))
        args.output.mkdir(parents=True, exist_ok=True)
        output_names = ["adaptive.xyz", "uniform.xyz", "comparison.json", "comparison.png"]
        if args.animate:
            output_names.append("comparison.gif")
        if any((args.output / name).resolve() == args.input.resolve() for name in output_names):
            raise ValueError("Output would overwrite the input trajectory; choose a different output directory")
        summary = {"input": str(args.input), "frames": len(trajectory.times), "retained": len(adaptive),
            "frame_reduction": 1 - len(adaptive) / len(trajectory.times), "coordinate_units": trajectory.units,
            "thresholds": {"rms": args.rms_threshold, "maximum": args.max_threshold, "max_gap": args.max_gap},
            "adaptive_selection_ms_single_run": elapsed,
            "note": "Errors use all original frames, equal budgets, original timestamps, and no alignment."}
        for name, indices in (("adaptive", adaptive), ("uniform", uniform)):
            reconstructed = reconstruct_linear(trajectory.positions, indices, trajectory.times)
            summary[name] = {**reconstruction_metrics(trajectory.positions, reconstructed),
                "indices": indices.tolist(), "times": trajectory.times[indices].tolist()}
            write_xyz(args.output / f"{name}.xyz", trajectory, indices)
        (args.output / "comparison.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        from .visualization import comparison_plot, comparison_animation
        comparison_plot(trajectory, adaptive, uniform, args.output / "comparison.png", title=args.input.stem)
        if args.animate:
            comparison_animation(trajectory, adaptive, uniform, args.output / "comparison.gif")
        print(f"Retained {len(adaptive)}/{len(trajectory.times)} frames ({summary['frame_reduction']:.1%} reduction).")
        print(f"Adaptive RMSE: {summary['adaptive']['rmse']:.6g}; uniform RMSE: {summary['uniform']['rmse']:.6g}.")
        print(f"Results: {args.output.resolve()}")
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
