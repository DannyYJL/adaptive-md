"""Deterministic controls and a small, physically integrated Lennard-Jones example.

All coordinates are unwrapped. The molecular-dynamics model uses reduced
Lennard-Jones units: particle mass, sigma, epsilon, and Boltzmann's constant are 1.
The analytic controls are deliberately constructed examples, not MD simulations.
"""

from __future__ import annotations

import math

import numpy as np

from .io import Trajectory


def _validate_size(n_frames: int, n_atoms: int) -> None:
    if isinstance(n_frames, bool) or not isinstance(n_frames, (int, np.integer)) or n_frames < 2:
        raise ValueError("n_frames must be an integer of at least 2")
    if isinstance(n_atoms, bool) or not isinstance(n_atoms, (int, np.integer)) or n_atoms < 1:
        raise ValueError("n_atoms must be a positive integer")


def _lattice(n_atoms: int, spacing: float = 1.4) -> np.ndarray:
    side = int(math.ceil(n_atoms ** (1.0 / 3.0)))
    points = np.stack(np.meshgrid(np.arange(side), np.arange(side), np.arange(side), indexing="ij"), axis=-1)
    positions = spacing * points.reshape(-1, 3)[:n_atoms].astype(float)
    return positions - positions.mean(axis=0)


def synthetic_trajectory(
    kind: str = "intermittent", n_frames: int = 601, n_atoms: int = 24, seed: int = 7
) -> Trajectory:
    """Create an analytic motion control with fixed atom identities.

    ``intermittent`` concentrates smooth oscillatory motion in two short windows;
    ``steady`` oscillates continuously; ``drift`` translates at constant velocity.
    The latter is exactly reconstructed by linear interpolation at any valid
    sampling count and is a useful counterexample to universal adaptive benefits.
    """
    _validate_size(n_frames, n_atoms)
    if kind not in {"intermittent", "steady", "drift"}:
        raise ValueError("kind must be intermittent, steady, or drift")
    rng = np.random.default_rng(seed)
    times = np.linspace(0.0, 12.0, n_frames)
    base = _lattice(n_atoms)
    if kind == "drift":
        positions = base[None, :, :] + times[:, None, None] * np.array([0.035, -0.02, 0.01])
    else:
        if kind == "intermittent":
            # A changing phase speed creates motion bursts without discontinuities.
            first = 1.0 / (1.0 + np.exp(-(times - 3.5) / 0.18))
            second = 1.0 / (1.0 + np.exp(-(times - 8.5) / 0.22))
            phase = 0.005 * times + 4.0 * np.pi * first + 3.0 * np.pi * second
        else:
            phase = 2.0 * np.pi * times / 3.0
        amplitudes = rng.uniform(0.15, 0.45, size=(n_atoms, 3))
        offsets = rng.uniform(0.0, 2.0 * np.pi, size=(n_atoms, 3))
        frequencies = np.array([1.0, 1.3, 0.7])
        displacements = amplitudes[None, :, :] * np.sin(
            phase[:, None, None] * frequencies + offsets[None, :, :]
        )
        positions = base[None, :, :] + displacements
    return Trajectory(
        symbols=tuple("Ar" for _ in range(n_atoms)), positions=positions, times=times,
        units="arbitrary",
    )


def _lj_force_energy(
    positions: np.ndarray, box: float, cutoff: float
) -> tuple[np.ndarray, float, float]:
    """Return force, force-shifted pair potential, and minimum pair distance.

    Each unordered pair is evaluated once. With r = x_i - x_j, the pair force
    is (F_LJ(|r|) - F_LJ(cutoff)) * r / |r| inside the cutoff. The matching
    potential is U_LJ(r) - U_LJ(rc) + (r - rc) * F_LJ(rc). Both vanish at rc.
    """
    if not np.isfinite(positions).all():
        raise FloatingPointError("Nonfinite positions: reduce the integration timestep")
    i, j = np.triu_indices(len(positions), 1)
    separation = positions[i] - positions[j]
    separation -= box * np.rint(separation / box)
    distance2 = np.einsum("ij,ij->i", separation, separation)
    minimum2 = float(distance2.min())
    if minimum2 < 1e-12:
        raise FloatingPointError("Particles overlap: reduce the integration timestep")
    inside = distance2 < cutoff * cutoff
    distance = np.sqrt(distance2[inside])
    inv2 = 1.0 / distance2[inside]
    inv6 = inv2**3
    inv12 = inv6**2
    cutoff_inv6 = cutoff**-6
    cutoff_potential = 4.0 * (cutoff_inv6**2 - cutoff_inv6)
    cutoff_force = 24.0 * (2.0 * cutoff_inv6**2 - cutoff_inv6) / cutoff
    pair_potential = 4.0 * (inv12 - inv6) - cutoff_potential + (distance - cutoff) * cutoff_force
    coefficient = 24.0 * (2.0 * inv12 - inv6) * inv2 - cutoff_force / distance
    pair_force = coefficient[:, None] * separation[inside]
    force = np.zeros_like(positions)
    np.add.at(force, i[inside], pair_force)
    np.add.at(force, j[inside], -pair_force)
    return force, float(pair_potential.sum()), math.sqrt(minimum2)


def _initial_state(
    n_atoms: int, seed: int, temperature: float
) -> tuple[np.ndarray, np.ndarray, float, float, np.random.Generator]:
    side = round(n_atoms ** (1.0 / 3.0))
    if n_atoms < 8 or side**3 != n_atoms:
        raise ValueError("Lennard-Jones n_atoms must be a perfect cube of at least 8")
    density = 0.55
    box = (n_atoms / density) ** (1.0 / 3.0)
    positions = _lattice(n_atoms, box / side) + box / 2.0
    rng = np.random.default_rng(seed)
    velocities = rng.normal(size=(n_atoms, 3))
    velocities -= velocities.mean(axis=0)
    degrees_of_freedom = 3 * n_atoms - 3
    velocities *= math.sqrt(degrees_of_freedom * temperature / np.sum(velocities**2))
    return positions, velocities, box, min(2.5, 0.49 * box), rng


def lennard_jones_trajectory(
    n_frames: int = 601,
    n_atoms: int = 27,
    seed: int = 7,
    dt: float = 0.002,
    stride: int = 5,
) -> tuple[Trajectory, dict]:
    """Integrate a periodic LJ toy system with two Langevin heating pulses.

    BAOAB splitting applies half a kick, half a drift, an exact Ornstein-Uhlenbeck
    thermostat update, half a drift, and half a kick. The thermostat noise is
    projected onto zero-center-of-mass momentum, so kinetic temperature uses
    3*N-3 degrees of freedom. Output positions remain unwrapped across the box.

    This small driven, nonequilibrium model is a reproducible visualization case,
    not an equilibrated material model or a production MD performance benchmark.
    """
    _validate_size(n_frames, n_atoms)
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    if isinstance(stride, bool) or not isinstance(stride, (int, np.integer)) or stride < 1:
        raise ValueError("stride must be a positive integer")
    low_temperature, high_temperature, friction = 0.04, 0.7, 5.0
    positions, velocities, box, cutoff, rng = _initial_state(n_atoms, seed, low_temperature)
    force, potential, minimum = _lj_force_energy(positions, box, cutoff)
    times = np.arange(n_frames, dtype=float) * dt * stride
    trajectory = np.empty((n_frames, n_atoms, 3))
    total_steps = (n_frames - 1) * stride
    decay = math.exp(-friction * dt)
    dof = 3 * n_atoms - 3
    diagnostics = {
        key: []
        for key in (
            "time", "target_temperature", "kinetic_temperature", "kinetic_energy",
            "potential_energy", "total_energy", "minimum_pair_distance",
        )
    }

    def record(frame: int, target: float) -> None:
        trajectory[frame] = positions
        kinetic = 0.5 * float(np.sum(velocities**2))
        values = (times[frame], target, 2.0 * kinetic / dof, kinetic, potential, kinetic + potential, minimum)
        for key, value in zip(diagnostics, values):
            diagnostics[key].append(float(value))

    record(0, low_temperature)
    for step in range(1, total_steps + 1):
        fraction = (step - 0.5) / total_steps
        target = high_temperature if (0.28 <= fraction < 0.42 or 0.66 <= fraction < 0.80) else low_temperature
        velocities += 0.5 * dt * force
        positions += 0.5 * dt * velocities
        noise = rng.normal(size=velocities.shape)
        noise -= noise.mean(axis=0)
        velocities = decay * velocities + math.sqrt((1.0 - decay * decay) * target) * noise
        positions += 0.5 * dt * velocities
        force, potential, minimum = _lj_force_energy(positions, box, cutoff)
        velocities += 0.5 * dt * force
        if step % stride == 0:
            record(step // stride, target)
    metadata = {
        "generator": "force-shifted Lennard-Jones with BAOAB Langevin thermostat",
        "settings": {
            "n_frames": n_frames, "n_atoms": n_atoms, "seed": seed,
            "integration_timestep": dt, "output_stride": stride, "density": 0.55,
            "box_length": box, "cutoff": cutoff, "friction": friction,
            "low_temperature": low_temperature, "high_temperature": high_temperature,
            "heating_windows_fraction": [[0.28, 0.42], [0.66, 0.80]],
            "periodic_boundary_conditions": True, "coordinates": "unwrapped",
            "center_of_mass_momentum": "constrained to zero", "temperature_degrees_of_freedom": dof,
        },
        "units": {"length": "sigma", "time": "tau", "energy": "epsilon", "temperature": "epsilon/k_B"},
        "diagnostics": diagnostics,
        "notes": [
            "All particle masses, sigma, epsilon, and Boltzmann's constant equal one.",
            "Ar is an XYZ display label; this is a reduced-unit model, not a calibrated argon simulation.",
            "A simple cubic initial lattice is not equilibrated; its initial relaxation is included.",
            "Heating and cooling exchange energy with a thermostat; total energy is not conserved here.",
            "This small nonequilibrium toy system is not a production MD performance benchmark.",
        ],
    }
    return Trajectory(
        symbols=tuple("Ar" for _ in range(n_atoms)), positions=trajectory,
        times=times, units="reduced_LJ",
    ), metadata


def velocity_verlet_nve_check(n_steps: int = 500, dt: float = 0.001, seed: int = 7) -> dict:
    """Measure energy drift for the same force in an unthermostatted 27-atom run.

    This independent integration mode checks the conservative force/energy pair;
    it does not imply energy conservation in the thermostatted demonstration.
    """
    if isinstance(n_steps, bool) or not isinstance(n_steps, (int, np.integer)) or n_steps < 1:
        raise ValueError("n_steps must be a positive integer")
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    positions, velocities, box, cutoff, _ = _initial_state(27, seed, 0.15)
    force, potential, _ = _lj_force_energy(positions, box, cutoff)
    initial = 0.5 * float(np.sum(velocities**2)) + potential
    energies = [initial]
    for _ in range(n_steps):
        velocities += 0.5 * dt * force
        positions += dt * velocities
        force, potential, _ = _lj_force_energy(positions, box, cutoff)
        velocities += 0.5 * dt * force
        energies.append(0.5 * float(np.sum(velocities**2)) + potential)
    scale = max(abs(initial), np.finfo(float).eps)
    return {
        "method": "velocity Verlet, no thermostat", "n_atoms": 27,
        "n_steps": n_steps, "integration_timestep": dt, "seed": seed,
        "initial_total_energy": initial, "final_total_energy": energies[-1],
        "max_relative_energy_drift": float(np.max(np.abs(np.asarray(energies) - initial)) / scale),
        "final_relative_energy_drift": float(abs(energies[-1] - initial) / scale),
    }
