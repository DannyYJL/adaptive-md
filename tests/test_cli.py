"""Small end-to-end checks of the public command-line comparison workflow."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from mdsampling.cli import main
from mdsampling.io import Trajectory, read_xyz, write_xyz


class ComparisonCLITests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.input = self.root / "tiny.xyz"
        self.output = self.root / "results"
        positions = np.zeros((5, 2, 3))
        positions[:, :, 0] = np.array([0.0, 0.1, 0.2, 0.9, 1.0])[:, None]
        self.trajectory = Trajectory(
            ("Ar", "Ne"), positions, np.array([0.0, 0.1, 0.3, 1.0, 2.0]),
            units="angstrom",
        )
        write_xyz(self.input, self.trajectory)

    def invoke(self, *arguments):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return main(list(arguments))

    def test_comparison_writes_equal_budgets_and_preserves_times(self):
        self.invoke("compare", str(self.input), "--rms-threshold", "0.5",
                    "--output", str(self.output))

        def reject_nonfinite(value):
            self.fail(f"Nonfinite JSON value: {value}")

        summary = json.loads((self.output / "comparison.json").read_text(),
                             parse_constant=reject_nonfinite)
        adaptive = read_xyz(self.output / "adaptive.xyz")
        uniform = read_xyz(self.output / "uniform.xyz")
        self.assertEqual(summary["frames"], 5)
        self.assertEqual(summary["retained"], 3)
        self.assertEqual(adaptive.n_frames, uniform.n_frames)
        self.assertEqual(adaptive.n_frames, summary["retained"])
        self.assertEqual(summary["coordinate_units"], "angstrom")
        self.assertAlmostEqual(summary["frame_reduction"], 0.4)
        np.testing.assert_array_equal(summary["adaptive"]["indices"], [0, 3, 4])
        for name, exported in [("adaptive", adaptive), ("uniform", uniform)]:
            selected = np.asarray(summary[name]["indices"])
            np.testing.assert_array_equal(exported.times, self.trajectory.times[selected])
            np.testing.assert_array_equal(summary[name]["times"], exported.times)
            np.testing.assert_array_equal(exported.positions, self.trajectory.positions[selected])
            self.assertEqual(exported.symbols, self.trajectory.symbols)
            for metric in ["rmse", "max_error", "p95_error"]:
                self.assertTrue(np.isfinite(summary[name][metric]))
                self.assertGreaterEqual(summary[name][metric], 0.0)
        image = self.output / "comparison.png"
        self.assertTrue(image.is_file())
        self.assertEqual(image.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_bad_thresholds_exit_with_status_two(self):
        for threshold in ["0", "-1", "nan", "inf"]:
            with self.subTest(threshold=threshold):
                with self.assertRaises(SystemExit) as raised:
                    self.invoke("compare", str(self.input), "--rms-threshold", threshold,
                                "--output", str(self.output))
                self.assertEqual(raised.exception.code, 2)

    def test_missing_or_malformed_input_exits_with_status_two(self):
        malformed = self.root / "malformed.xyz"
        malformed.write_text("2\ntruncated\nAr 0 0 0\n")
        for path in [self.root / "missing.xyz", malformed]:
            with self.subTest(path=path.name):
                with self.assertRaises(SystemExit) as raised:
                    self.invoke("compare", str(path), "--rms-threshold", "0.5",
                                "--output", str(self.output))
                self.assertEqual(raised.exception.code, 2)

    def test_output_cannot_overwrite_input(self):
        protected_input = self.root / "adaptive.xyz"
        write_xyz(protected_input, self.trajectory)
        before = protected_input.read_bytes()
        with self.assertRaises(SystemExit) as raised:
            self.invoke("compare", str(protected_input), "--rms-threshold", "0.5",
                        "--output", str(self.root))
        self.assertEqual(raised.exception.code, 2)
        self.assertEqual(protected_input.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
