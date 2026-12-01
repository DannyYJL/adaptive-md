"""Small physics checks and deterministic-control tests for bundled examples."""

import unittest

import numpy as np

from mdsampling.generators import (
    _lj_force_energy,
    lennard_jones_trajectory,
    synthetic_trajectory,
    velocity_verlet_nve_check,
)
from mdsampling.metrics import reconstruct_linear


class AnalyticControlTests(unittest.TestCase):
    def test_controls_are_finite_and_reproducible(self):
        for kind in ["intermittent", "steady", "drift"]:
            with self.subTest(kind=kind):
                first = synthetic_trajectory(kind, n_frames=31, n_atoms=5, seed=19)
                second = synthetic_trajectory(kind, n_frames=31, n_atoms=5, seed=19)
                self.assertEqual(first.positions.shape, (31, 5, 3))
                self.assertTrue(np.isfinite(first.positions).all())
                self.assertTrue(np.all(np.diff(first.times) > 0))
                np.testing.assert_array_equal(first.positions, second.positions)
                np.testing.assert_array_equal(first.times, second.times)

    def test_randomized_oscillatory_controls_respond_to_seed(self):
        first = synthetic_trajectory("steady", n_frames=11, n_atoms=5, seed=1)
        second = synthetic_trajectory("steady", n_frames=11, n_atoms=5, seed=2)
        self.assertFalse(np.array_equal(first.positions, second.positions))

    def test_drift_is_exactly_linear_and_reconstructs_from_endpoints(self):
        trajectory = synthetic_trajectory("drift", n_frames=37, n_atoms=5)
        differences = np.diff(trajectory.positions, axis=0)
        np.testing.assert_allclose(differences, np.broadcast_to(differences[0], differences.shape),
                                   rtol=0.0, atol=1e-14)
        reconstructed = reconstruct_linear(trajectory.positions, [0, 36], trajectory.times)
        np.testing.assert_allclose(reconstructed, trajectory.positions, rtol=0.0, atol=1e-14)


class LennardJonesTests(unittest.TestCase):
    def test_force_matches_negative_potential_gradient(self):
        positions = np.array([[0.0, 0.0, 0.0], [1.37, 0.12, -0.09],
                              [0.4, 1.55, 0.3]])
        force, _, _ = _lj_force_energy(positions, box=20.0, cutoff=2.5)
        numerical_force = np.empty_like(force)
        step = 1e-6
        for atom in range(len(positions)):
            for coordinate in range(3):
                plus, minus = positions.copy(), positions.copy()
                plus[atom, coordinate] += step
                minus[atom, coordinate] -= step
                plus_energy = _lj_force_energy(plus, 20.0, 2.5)[1]
                minus_energy = _lj_force_energy(minus, 20.0, 2.5)[1]
                numerical_force[atom, coordinate] = -(plus_energy - minus_energy) / (2.0 * step)
        np.testing.assert_allclose(force, numerical_force, rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(force.sum(axis=0), 0.0, atol=1e-14)

    def test_force_and_potential_vanish_at_cutoff(self):
        cutoff = 2.5
        for distance in [cutoff, cutoff + 1e-5]:
            force, energy, _ = _lj_force_energy(
                np.array([[0.0, 0.0, 0.0], [distance, 0.0, 0.0]]), 20.0, cutoff
            )
            np.testing.assert_array_equal(force, 0.0)
            self.assertEqual(energy, 0.0)
        near_force, near_energy, _ = _lj_force_energy(
            np.array([[0.0, 0.0, 0.0], [cutoff - 1e-5, 0.0, 0.0]]), 20.0, cutoff
        )
        self.assertLess(np.max(np.abs(near_force)), 2e-6)
        self.assertLess(abs(near_energy), 1e-10)

    def test_simulation_is_finite_reproducible_and_has_sane_pair_distances(self):
        first, metadata = lennard_jones_trajectory(n_frames=31, n_atoms=27, seed=3,
                                                   dt=0.002, stride=2)
        second, _ = lennard_jones_trajectory(n_frames=31, n_atoms=27, seed=3,
                                            dt=0.002, stride=2)
        self.assertEqual(first.positions.shape, (31, 27, 3))
        self.assertTrue(np.isfinite(first.positions).all())
        np.testing.assert_array_equal(first.positions, second.positions)
        np.testing.assert_allclose(first.times, np.arange(31) * 0.004)
        diagnostics = metadata["diagnostics"]
        for values in diagnostics.values():
            self.assertEqual(len(values), 31)
            self.assertTrue(np.isfinite(values).all())
        self.assertGreater(min(diagnostics["minimum_pair_distance"]), 0.7)
        self.assertGreater(min(diagnostics["kinetic_temperature"]), 0.0)
        # The thermostat removes center-of-mass momentum; unwrapped COM stays fixed.
        centers = first.positions.mean(axis=1)
        np.testing.assert_allclose(centers, np.broadcast_to(centers[0], centers.shape),
                                   rtol=0.0, atol=1e-12)

    def test_nve_energy_error_decreases_with_timestep_at_fixed_duration(self):
        coarse = velocity_verlet_nve_check(n_steps=100, dt=0.002, seed=7)
        fine = velocity_verlet_nve_check(n_steps=200, dt=0.001, seed=7)
        coarse_error = coarse["max_relative_energy_drift"]
        fine_error = fine["max_relative_energy_drift"]
        self.assertLess(coarse_error, 1e-3)
        self.assertLess(fine_error, coarse_error * 0.4)


if __name__ == "__main__":
    unittest.main()
