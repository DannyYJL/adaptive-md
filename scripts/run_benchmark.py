"""Run the full threshold sweep; export raw measurements and equal-budget samples."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path
from time import perf_counter
import numpy as np

from mdsampling.io import read_xyz, write_xyz
from mdsampling.sampling import adaptive_sample, uniform_sample
from mdsampling.metrics import reconstruct_linear, reconstruction_metrics

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("intermittent", "steady", "drift", "lj_pulse")


def timed(function, repeats):
    """One warm-up, then median and interquartile range of wall-clock milliseconds."""
    result = function()
    values = []
    for _ in range(repeats):
        start = perf_counter()
        result = function()
        values.append((perf_counter() - start) * 1000)
    return result, float(np.median(values)), float(np.percentile(values, 75) - np.percentile(values, 25))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/benchmark.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    out = ROOT / "results"
    (out / "selected").mkdir(parents=True, exist_ok=True)
    records, representatives, io_times = [], {}, {}
    for dataset in DATASETS:
        source = ROOT / "data" / f"{dataset}.xyz"
        start = perf_counter()
        trajectory = read_xyz(source)
        io_times[dataset] = (perf_counter() - start) * 1000
        pos, times = trajectory.positions, trajectory.times
        choices = []
        for threshold in config["rms_thresholds"]:
            adaptive, a_ms, a_iqr = timed(lambda: adaptive_sample(pos, threshold,
                threshold * config["max_threshold_multiplier"], config["max_gap"]), config["timing_repeats"])
            uniform, u_ms, u_iqr = timed(lambda: uniform_sample(len(times), len(adaptive)), config["timing_repeats"])
            pair = []
            for method, selected, selection_ms, selection_iqr in (("adaptive", adaptive, a_ms, a_iqr),
                    ("uniform", uniform, u_ms, u_iqr)):
                reconstructed, rec_ms, rec_iqr = timed(lambda: reconstruct_linear(pos, selected, times), config["timing_repeats"])
                metrics = reconstruction_metrics(pos, reconstructed)
                record = {"dataset": dataset, "method": method, "rms_threshold": threshold,
                    "max_threshold": threshold * config["max_threshold_multiplier"], "max_gap": config["max_gap"],
                    "input_frames": len(times), "atoms": len(trajectory.symbols), "retained_frames": len(selected),
                    "retention": len(selected) / len(times), "frame_reduction": 1 - len(selected) / len(times),
                    **metrics, "selection_ms_median": selection_ms, "selection_ms_iqr": selection_iqr,
                    "reconstruction_ms_median": rec_ms, "reconstruction_ms_iqr": rec_iqr}
                records.append(record)
                pair.append(record)
            assert len(adaptive) == len(uniform)
            choices.append((abs(len(adaptive) / len(times) - config["representative_retention_target"]),
                threshold, adaptive, uniform, pair))
        # Selection is declared in the configuration, independent of error or which method wins.
        _, threshold, adaptive, uniform, pair = min(choices, key=lambda x: (x[0], x[1]))
        export = {"rms_threshold": threshold, "max_threshold": threshold * config["max_threshold_multiplier"],
            "max_gap": config["max_gap"], "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "source_bytes": source.stat().st_size, "adaptive": pair[0], "uniform": pair[1]}
        for method, selected in (("adaptive", adaptive), ("uniform", uniform)):
            path = out / "selected" / f"{dataset}_{method}.xyz"
            write_xyz(path, trajectory, selected)
            export[method]["xyz_bytes"] = path.stat().st_size
            export[method]["byte_reduction"] = 1 - path.stat().st_size / source.stat().st_size
            export[method]["indices"] = selected.tolist()
            export[method]["times"] = times[selected].tolist()
        representatives[dataset] = export
        print(f"{dataset}: representative {len(adaptive)}/{len(times)}; adaptive RMSE={pair[0]['rmse']:.5g}, uniform={pair[1]['rmse']:.5g}")
    # Per-sweep CSV is intentionally flat; selected-index arrays live in a separate JSON.
    fields = [k for k in records[0] if k not in {"xyz_bytes", "byte_reduction", "indices", "times"}]
    with (out / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    (out / "representatives.json").write_text(json.dumps(representatives, indent=2, allow_nan=False) + "\n")
    metadata = {"python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
        "processor": platform.processor(), "numpy": np.__version__, "config": config,
        "input_sha256": {d: representatives[d]["input_sha256"] for d in DATASETS},
        "xyz_read_ms_single_run": io_times,
        "timing_protocol": f"perf_counter; one warm-up and {config['timing_repeats']} timed calls; medians and IQRs; single process",
        "timing_scope": "Selection includes validation; excludes XYZ I/O, reconstruction, error calculation, plotting, and threshold-sweep tuning. Reconstruction timed separately. Read times are single observations.",
        "interpretation": "Microbenchmark of small resident arrays, not viewer FPS or production MD throughput. Timings vary by machine and load."}
    (out / "environment.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    lines = ["# Measured results", "", "Generated by `python scripts/run_benchmark.py` from the committed trajectories.", "",
        "Representative thresholds minimize distance to 15% retention in the declared sweep, without examining reconstruction error.", "",
        "| Dataset | Kept / input | Frame reduction | Adaptive RMSE | Uniform RMSE | Adaptive selection (ms) | Uniform selection (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for d, pair in representatives.items():
        a, u = pair["adaptive"], pair["uniform"]
        lines.append(f"| {d} | {a['retained_frames']} / {a['input_frames']} | {a['frame_reduction']:.1%} | {a['rmse']:.6g} | {u['rmse']:.6g} | {a['selection_ms_median']:.3f} | {u['selection_ms_median']:.3f} |")
    lines.extend(["", "RMSE is Euclidean positional error per atom, averaged over all original frame-atom pairs before taking the square root. Units are arbitrary length units for analytic controls and reduced LJ length (sigma) for lj_pulse. The controls are analytic, not simulated molecules.", "",
        "Both methods retain exactly the same number of frames within each comparison. Uniform spacing is by frame index; these benchmark inputs have constant time intervals. Full sweep: [metrics.csv](metrics.csv). Full settings, machine, and timing scope: [environment.json](environment.json).", "",
        "The displacement thresholds are selection heuristics, not interpolation-error bounds. Small differences near floating-point precision on the drift control are effectively zero. Storage reduction does not establish a viewer speedup.", ""])
    (out / "summary.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
