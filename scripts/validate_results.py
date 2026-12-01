"""Verify input provenance, matched budgets, recomputed errors, and saved artifacts."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image

from mdsampling.io import read_xyz
from mdsampling.sampling import adaptive_sample, uniform_sample
from mdsampling.metrics import reconstruct_linear, reconstruction_metrics

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    config = json.loads((ROOT / "configs/benchmark.json").read_text())
    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    reps = json.loads((ROOT / "results/representatives.json").read_text())
    environment = json.loads((ROOT / "results/environment.json").read_text())
    require(environment["config"] == config, "Results were generated with a different configuration")
    with (ROOT / "results/metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == len(manifest["datasets"]) * len(config["rms_thresholds"]) * 2,
        "Incomplete or duplicated threshold sweep")
    for dataset, info in manifest["datasets"].items():
        path = ROOT / "data" / f"{dataset}.xyz"
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        require(sha == info["sha256"] == reps[dataset]["input_sha256"] == environment["input_sha256"][dataset],
            f"Input hash mismatch: {dataset}")
        trajectory = read_xyz(path)
        require(trajectory.n_frames == info["frames"] and trajectory.n_atoms == info["atoms"]
            and trajectory.units == info["units"], f"Manifest mismatch: {dataset}")
        choices = []
        for threshold in config["rms_thresholds"]:
            adaptive = adaptive_sample(trajectory.positions, threshold,
                threshold * config["max_threshold_multiplier"], config["max_gap"])
            uniform = uniform_sample(trajectory.n_frames, len(adaptive))
            choices.append((abs(len(adaptive) / trajectory.n_frames - config["representative_retention_target"]), threshold))
            for method, indices in (("adaptive", adaptive), ("uniform", uniform)):
                matches = [r for r in rows if r["dataset"] == dataset and r["method"] == method
                    and float(r["rms_threshold"]) == threshold]
                require(len(matches) == 1, f"Missing/duplicated sweep row: {dataset}, {threshold}, {method}")
                row = matches[0]
                require(float(row["max_threshold"]) == threshold * config["max_threshold_multiplier"]
                    and int(row["max_gap"]) == config["max_gap"], "Sweep trigger settings differ")
                require(int(row["input_frames"]) == trajectory.n_frames and int(row["atoms"]) == trajectory.n_atoms,
                    "Sweep trajectory dimensions differ")
                require(int(row["retained_frames"]) == len(indices), "Retained count mismatch")
                require(np.isclose(float(row["retention"]), len(indices) / trajectory.n_frames)
                    and np.isclose(float(row["frame_reduction"]), 1 - len(indices) / trajectory.n_frames), "Sweep retention ratio differs")
                expected = reconstruction_metrics(trajectory.positions,
                    reconstruct_linear(trajectory.positions, indices, trajectory.times))
                for name, value in expected.items():
                    require(np.isclose(float(row[name]), value, rtol=1e-10, atol=1e-14), f"Metric mismatch: {dataset}/{method}/{name}")
                for key in ("selection_ms_median", "selection_ms_iqr", "reconstruction_ms_median", "reconstruction_ms_iqr"):
                    require(np.isfinite(float(row[key])) and float(row[key]) >= 0, f"Invalid timing: {key}")
        chosen = min(choices)[1]
        require(reps[dataset]["rms_threshold"] == chosen, f"Representative rule mismatch: {dataset}")
        require(reps[dataset]["max_threshold"] == chosen * config["max_threshold_multiplier"]
            and reps[dataset]["max_gap"] == config["max_gap"], "Representative trigger settings differ")
        expected_adaptive = adaptive_sample(trajectory.positions, chosen,
            chosen * config["max_threshold_multiplier"], config["max_gap"])
        expected_uniform = uniform_sample(trajectory.n_frames, len(expected_adaptive))
        require(reps[dataset]["source_bytes"] == path.stat().st_size, "Stale source byte count")
        require(reps[dataset]["adaptive"]["retained_frames"] == reps[dataset]["uniform"]["retained_frames"], "Unmatched representative budget")
        for method in ("adaptive", "uniform"):
            entry = reps[dataset][method]
            indices = np.array(entry["indices"])
            expected_indices = expected_adaptive if method == "adaptive" else expected_uniform
            require(np.array_equal(indices, expected_indices), "Representative indices do not match configured method")
            require(np.array_equal(entry["times"], trajectory.times[indices]), "Representative JSON times differ")
            expected_metrics = reconstruction_metrics(trajectory.positions,
                reconstruct_linear(trajectory.positions, indices, trajectory.times))
            for name, value in expected_metrics.items():
                require(np.isclose(entry[name], value, rtol=1e-10, atol=1e-14), "Stale representative error metric")
            require(entry["retained_frames"] == len(indices) and entry["input_frames"] == trajectory.n_frames
                and entry["atoms"] == trajectory.n_atoms, "Representative dimensions differ")
            require(np.isclose(entry["retention"], len(indices) / trajectory.n_frames)
                and np.isclose(entry["frame_reduction"], 1 - len(indices) / trajectory.n_frames), "Stale representative frame ratio")
            exported_path = ROOT / "results/selected" / f"{dataset}_{method}.xyz"
            exported = read_xyz(exported_path)
            require(entry["xyz_bytes"] == exported_path.stat().st_size, "Stale exported byte count")
            require(np.isclose(entry["byte_reduction"], 1 - exported_path.stat().st_size / path.stat().st_size),
                "Stale byte reduction")
            require(np.allclose(exported.positions, trajectory.positions[indices], rtol=0, atol=1e-10), "Exported positions differ")
            require(np.array_equal(exported.times, trajectory.times[indices]), "Exported timestamps differ")
            require(exported.symbols == trajectory.symbols, "Atom identity order differs")
            require(exported.units == trajectory.units, "Exported coordinate units differ")
    for name in ("workflow", "accuracy_tradeoff", "cost_and_storage", "lj_diagnostics", "lj_structure",
            "intermittent_comparison", "lj_pulse_comparison"):
        with Image.open(ROOT / "results/figures" / f"{name}.png") as img:
            require(min(img.size) >= 400, f"Undersized figure: {name}")
            img.verify()
    # GIFs are optional when the reproduction command uses --skip-animation.
    for path in (ROOT / "results/figures").glob("*.gif"):
        with Image.open(path) as img:
            require(img.n_frames > 1, f"Animation is static: {path.name}")
    print(f"Validated {len(rows)} metric rows, four input hashes, eight sample exports, and all figures.")


if __name__ == "__main__":
    main()
