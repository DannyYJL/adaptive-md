"""Behavioral tests for selection, including cases that explain its limits."""

import unittest

import numpy as np

from mdsampling.metrics import displacement_metrics
from mdsampling.sampling import adaptive_sample, uniform_sample


def line_trajectory(values, n_atoms=1):
    positions = np.zeros((len(values), n_atoms, 3), dtype=float)
    positions[:, :, 0] = np.asarray(values)[:, None]
    return positions


class AdaptiveSamplingTests(unittest.TestCase):
    def test_cumulative_motion_is_measured_from_last_retained_frame(self):
        positions = line_trajectory([0.0, 0.4, 0.8, 1.2, 1.6, 2.0])
        np.testing.assert_array_equal(adaptive_sample(positions, 1.0), [0, 3, 5])

    def test_threshold_equality_retains_frame(self):
        np.testing.assert_array_equal(
            adaptive_sample(line_trajectory([0.0, 0.5, 1.0, 1.5]), 0.5),
            [0, 1, 2, 3],
        )

    def test_maximum_gate_protects_a_single_mobile_atom(self):
        positions = np.zeros((3, 100, 3))
        positions[1:, 0, 0] = 1.0
        np.testing.assert_array_equal(adaptive_sample(positions, 0.5), [0, 2])
        np.testing.assert_array_equal(
            adaptive_sample(positions, 0.5, max_threshold=0.8), [0, 1, 2]
        )

    def test_max_gap_limits_stationary_intervals(self):
        positions = np.zeros((10, 2, 3))
        np.testing.assert_array_equal(
            adaptive_sample(positions, 1.0, max_gap=3), [0, 3, 6, 9]
        )

    def test_final_frame_is_kept_even_below_threshold(self):
        np.testing.assert_array_equal(
            adaptive_sample(line_trajectory([0.0, 0.01, 0.02, 0.03]), 1.0),
            [0, 3],
        )

    def test_singleton_is_supported(self):
        np.testing.assert_array_equal(adaptive_sample(np.zeros((1, 1, 3)), 1.0), [0])

    def test_subthreshold_return_motion_can_disappear(self):
        # The rule is displacement-triggered, not an interpolation-error bound.
        # Even though every input frame is scanned, this excursion is discarded.
        positions = line_trajectory([0.0, 0.4, 0.0])
        np.testing.assert_array_equal(adaptive_sample(positions, 0.5), [0, 2])

    def test_invalid_thresholds_are_rejected(self):
        positions = np.zeros((3, 2, 3))
        for value in [0.0, -0.1, np.nan, np.inf]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    adaptive_sample(positions, value)
                with self.assertRaises(ValueError):
                    adaptive_sample(positions, 1.0, max_threshold=value)

    def test_invalid_gap_is_rejected(self):
        for gap in [0, -1, 1.5, True]:
            with self.subTest(gap=gap):
                with self.assertRaises(ValueError):
                    adaptive_sample(np.zeros((3, 1, 3)), 1.0, max_gap=gap)

    def test_invalid_trajectory_is_rejected(self):
        cases = [np.zeros((0, 1, 3)), np.zeros((3, 0, 3)), np.zeros((3, 3)),
                 np.zeros((3, 1, 2)), np.full((2, 1, 3), np.nan)]
        for positions in cases:
            with self.subTest(shape=positions.shape):
                with self.assertRaises(ValueError):
                    adaptive_sample(positions, 1.0)


class UniformSamplingTests(unittest.TestCase):
    def test_exact_counts_unique_indices_and_endpoints(self):
        for n_frames in range(2, 30):
            for n_keep in range(2, n_frames + 1):
                with self.subTest(n_frames=n_frames, n_keep=n_keep):
                    indices = uniform_sample(n_frames, n_keep)
                    self.assertEqual(len(indices), n_keep)
                    self.assertEqual(indices[0], 0)
                    self.assertEqual(indices[-1], n_frames - 1)
                    self.assertTrue(np.all(np.diff(indices) > 0))
                    # Integer temporal gaps differ by at most one frame.
                    self.assertLessEqual(np.ptp(np.diff(indices)), 1)

    def test_singleton(self):
        np.testing.assert_array_equal(uniform_sample(1, 1), [0])

    def test_invalid_budgets_and_counts(self):
        for args in [(0, 0), (10, 1), (10, 11), (10, 0), (3.5, 2), (5, 2.5)]:
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    uniform_sample(*args)


class DisplacementMetricTests(unittest.TestCase):
    def test_euclidean_rms_has_no_extra_coordinate_normalization(self):
        positions = np.zeros((3, 2, 3))
        positions[1:, 0] = [3.0, 4.0, 0.0]
        rms, maximum = displacement_metrics(positions)
        np.testing.assert_allclose(rms, [0.0, np.sqrt(12.5), 0.0])
        np.testing.assert_allclose(maximum, [0.0, 5.0, 0.0])


if __name__ == "__main__":
    unittest.main()
