"""Adaptive temporal sampling and evaluation for plain XYZ trajectories."""

from .io import Trajectory, read_xyz, write_xyz
from .metrics import displacement_metrics, frame_errors, reconstruct_linear, reconstruction_metrics
from .sampling import adaptive_sample, uniform_sample

__version__ = "1.0.0"

__all__ = [
    "Trajectory", "read_xyz", "write_xyz", "adaptive_sample", "uniform_sample",
    "displacement_metrics", "frame_errors", "reconstruct_linear",
    "reconstruction_metrics", "__version__",
]
