"""XYZ validation and roundtrip tests without depending on repository fixtures."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from mdsampling.io import Trajectory, read_xyz, write_xyz


class XYZTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "trajectory.xyz"

    def write_fixture(self, text):
        self.path.write_text(text, encoding="utf-8")
        return self.path

    def test_roundtrip_keeps_coordinates_symbols_and_actual_times(self):
        positions = np.array([
            [[0.0, 0.1, 0.2], [1.0, 1.1, 1.2]],
            [[0.3, 0.4, 0.5], [1.3, 1.4, 1.5]],
            [[0.6, 0.7, 0.8], [1.6, 1.7, 1.8]],
        ])
        original = Trajectory(("Ar", "Ne"), positions, np.array([0.0, 0.2, 1.3]),
                              units="angstrom")
        write_xyz(self.path, original)
        loaded = read_xyz(self.path)
        self.assertEqual(loaded.symbols, original.symbols)
        self.assertEqual(loaded.units, "angstrom")
        np.testing.assert_allclose(loaded.positions, positions, atol=1e-10)
        np.testing.assert_allclose(loaded.times, original.times)

    def test_subset_roundtrip_retains_original_timestamps(self):
        original = Trajectory(("Ar",), np.zeros((4, 1, 3)),
                              np.array([0.0, 0.1, 0.3, 1.0]))
        write_xyz(self.path, original, indices=[0, 3])
        loaded = read_xyz(self.path)
        np.testing.assert_array_equal(loaded.times, [0.0, 1.0])
        self.assertEqual(loaded.positions.shape, (2, 1, 3))

    def test_plain_comments_use_explicit_default_timestep(self):
        path = self.write_fixture("1\nfirst configuration\nAr 0 0 0\n1\n\nAr 1 0 0\n")
        loaded = read_xyz(path, dt=0.25)
        np.testing.assert_array_equal(loaded.times, [0.0, 0.25])

    def test_truncated_coordinates_are_rejected(self):
        self.write_fixture("2\ntruncated frame\nAr 0 0 0\n")
        with self.assertRaises(ValueError):
            read_xyz(self.path)

    def test_atom_identity_and_order_must_be_consistent(self):
        self.write_fixture("2\n\nAr 0 0 0\nNe 1 0 0\n2\n\nNe 0 0 0\nAr 1 0 0\n")
        with self.assertRaises(ValueError):
            read_xyz(self.path)

    def test_atom_count_must_be_consistent(self):
        self.write_fixture("1\n\nAr 0 0 0\n2\n\nAr 0 0 0\nAr 1 0 0\n")
        with self.assertRaises(ValueError):
            read_xyz(self.path)

    def test_bad_coordinates_and_extended_columns_are_rejected(self):
        for record in ["Ar nan 0 0", "Ar 0 inf 0", "Ar bad 0 0", "Ar 0 0", "Ar 0 0 0 1"]:
            with self.subTest(record=record):
                self.write_fixture("1\n\n" + record + "\n")
                with self.assertRaises(ValueError):
                    read_xyz(self.path)

    def test_empty_file_is_rejected(self):
        self.write_fixture("")
        with self.assertRaises(ValueError):
            read_xyz(self.path)

    def test_invalid_explicit_timestamps_are_rejected(self):
        self.write_fixture("1\ntime=0\nAr 0 0 0\n1\ntime=0\nAr 1 0 0\n")
        with self.assertRaises(ValueError):
            read_xyz(self.path)


class TrajectoryValidationTests(unittest.TestCase):
    def test_invalid_shapes_symbols_and_times_are_rejected(self):
        cases = [
            (("Ar",), np.zeros((0, 1, 3)), np.array([])),
            (("Ar",), np.zeros((2, 1, 2)), np.array([0.0, 1.0])),
            (("Ar", "Ne"), np.zeros((2, 1, 3)), np.array([0.0, 1.0])),
            (("Ar",), np.full((2, 1, 3), np.inf), np.array([0.0, 1.0])),
            (("Ar",), np.zeros((2, 1, 3)), np.array([0.0, 0.0])),
            (("Ar",), np.zeros((2, 1, 3)), np.array([1.0, 0.0])),
            (("Ar",), np.zeros((2, 1, 3)), np.array([0.0, np.nan])),
        ]
        for symbols, positions, times in cases:
            with self.subTest(shape=positions.shape, times=times):
                with self.assertRaises(ValueError):
                    Trajectory(symbols, positions, times)


if __name__ == "__main__":
    unittest.main()
