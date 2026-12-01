"""Tests for reconstruction on actual timestamps and interpretable errors."""

import unittest

import numpy as np

from mdsampling.metrics import reconstruct_linear, reconstruction_metrics


class ReconstructionTests(unittest.TestCase):
    def test_exact_linear_path_on_irregular_timestamps(self):
        times = np.array([0.0, 0.1, 0.4, 2.0, 3.0])
        positions = np.empty((len(times), 2, 3))
        velocities = np.array([[2.0, -3.0, 0.5], [-1.0, 0.0, 1.0]])
        offsets = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        positions[:] = offsets + times[:, None, None] * velocities
        reconstructed = reconstruct_linear(positions, [0, 4], times=times)
        np.testing.assert_allclose(reconstructed, positions, atol=1e-14)

    def test_each_selected_frame_is_preserved(self):
        rng = np.random.default_rng(9)
        positions = rng.normal(size=(9, 3, 3))
        indices = np.array([0, 2, 5, 8])
        reconstructed = reconstruct_linear(positions, indices)
        np.testing.assert_array_equal(reconstructed[indices], positions[indices])

    def test_full_retention_has_zero_error(self):
        positions = np.arange(42, dtype=float).reshape(7, 2, 3)
        result = reconstruction_metrics(
            positions, reconstruct_linear(positions, np.arange(7))
        )
        for key in ["rmse", "max_error", "p95_error"]:
            self.assertEqual(result[key], 0.0)

    def test_singleton_reconstruction(self):
        positions = np.array([[[1.0, 2.0, 3.0]]])
        np.testing.assert_array_equal(reconstruct_linear(positions, [0]), positions)

    def test_duplicate_missing_and_fractional_indices_are_rejected(self):
        positions = np.zeros((5, 1, 3))
        for indices in [[0, 0, 4], [1, 4], [0, 3], [0, 5], [0.0, 2.5, 4.0], []]:
            with self.subTest(indices=indices):
                with self.assertRaises(ValueError):
                    reconstruct_linear(positions, indices)

    def test_invalid_timestamps_are_rejected(self):
        positions = np.zeros((3, 1, 3))
        for times in [[0.0, 0.0, 1.0], [0.0, 2.0, 1.0], [0.0, np.nan, 2.0], [0.0, 1.0]]:
            with self.subTest(times=times):
                with self.assertRaises(ValueError):
                    reconstruct_linear(positions, [0, 2], times=times)


class ErrorMetricTests(unittest.TestCase):
    def test_metrics_use_atomwise_euclidean_error(self):
        reference = np.zeros((2, 1, 3))
        reconstructed = reference.copy()
        reconstructed[1, 0] = [3.0, 4.0, 0.0]
        result = reconstruction_metrics(reference, reconstructed)
        self.assertAlmostEqual(result["rmse"], np.sqrt(12.5))
        self.assertEqual(result["max_error"], 5.0)
        self.assertAlmostEqual(result["p95_error"], 4.75)

    def test_mismatched_shapes_and_nonfinite_values_are_rejected(self):
        for other in [np.zeros((3, 1, 3)), np.full((2, 1, 3), np.inf)]:
            with self.subTest(shape=other.shape):
                with self.assertRaises(ValueError):
                    reconstruction_metrics(np.zeros((2, 1, 3)), other)


if __name__ == "__main__":
    unittest.main()
