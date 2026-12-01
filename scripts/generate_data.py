"""Regenerate all original example trajectories and simulation diagnostics."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from mdsampling.generators import synthetic_trajectory, lennard_jones_trajectory, velocity_verlet_nve_check
from mdsampling.io import write_xyz

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/benchmark.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    directory = ROOT / "data"
    directory.mkdir(exist_ok=True)
    manifest = {"seed": config["seed"], "datasets": {}}
    for kind in ("intermittent", "steady", "drift"):
        trajectory = synthetic_trajectory(kind, config["n_frames"], config["synthetic_atoms"], config["seed"])
        path = directory / f"{kind}.xyz"
        write_xyz(path, trajectory)
        manifest["datasets"][kind] = {"kind": "analytic_control", "frames": len(trajectory.times),
            "atoms": len(trajectory.symbols), "units": trajectory.units,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    trajectory, diagnostics = lennard_jones_trajectory(n_frames=config["n_frames"], n_atoms=config["lj_atoms"],
        seed=config["seed"], dt=config["lj_dt"], stride=config["lj_stride"])
    path = directory / "lj_pulse.xyz"
    write_xyz(path, trajectory)
    (directory / "lj_diagnostics.json").write_text(json.dumps(diagnostics, indent=2, allow_nan=False) + "\n")
    manifest["datasets"]["lj_pulse"] = {"kind": "simulated_lennard_jones", "frames": len(trajectory.times),
        "atoms": len(trajectory.symbols), "units": trajectory.units,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    manifest["nve_integrator_check"] = velocity_verlet_nve_check()
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(f"Wrote four trajectories and diagnostics to {directory}")


if __name__ == "__main__":
    main()
