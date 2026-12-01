"""Euclidean atomic displacement and time-aware reconstruction metrics."""

from __future__ import annotations

from typing import Sequence
import numpy as np

from .io import _indices_array, _positions_array, _times_array


def displacement_metrics(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return consecutive-frame RMS and maximum atomic displacement.

    Each output has length T, with a zero for frame 0. RMS displacement is
    ``sqrt(mean_i(sum_xyz(delta_x**2)))``, not the per-coordinate RMS.
    """
    array = _positions_array(positions)
    difference = np.diff(array, axis=0)
    squared = np.einsum("tij,tij->ti", difference, difference)
    rms = np.zeros(len(array))
    maximum = np.zeros(len(array))
    rms[1:] = np.sqrt(squared.mean(axis=1))
    maximum[1:] = np.sqrt(squared.max(axis=1))
    return rms, maximum


def reconstruct_linear(
    positions: np.ndarray,
    indices: Sequence[int],
    times: np.ndarray | None = None,
) -> np.ndarray:
    """Reconstruct every original time by piecewise linear interpolation.

    The full input is used only as a source of retained frames; discarded
    coordinates are never consulted. Both endpoints must be retained. For
    irregular frame times, interpolation uses elapsed time rather than index.
    This does not restore unresolved vibrations or periodic boundary crossings.
    """
    array = _positions_array(positions)
    selected = _indices_array(indices, len(array), endpoints=True)
    frame_times = np.arange(len(array), dtype=float) if times is None else _times_array(times, len(array))
    result = np.empty_like(array)
    if len(selected) == 1:
        result[0] = array[0]
        return result
    for left, right in zip(selected[:-1], selected[1:]):
        weights = (frame_times[left:right + 1] - frame_times[left]) / (frame_times[right] - frame_times[left])
        result[left:right + 1] = (1.0 - weights[:, None, None]) * array[left] + weights[:, None, None] * array[right]
    # Preserve exact retained values rather than relying on floating arithmetic.
    result[selected] = array[selected]
    return result


def _squared_errors(reference: np.ndarray, reconstructed: np.ndarray) -> np.ndarray:
    expected = _positions_array(reference)
    actual = _positions_array(reconstructed)
    if expected.shape != actual.shape:
        raise ValueError("Reference and reconstructed trajectories must have the same shape.")
    difference = expected - actual
    return np.einsum("tij,tij->ti", difference, difference)


def frame_errors(reference: np.ndarray, reconstructed: np.ndarray) -> np.ndarray:
    """Return per-frame RMS Euclidean atomic reconstruction error."""
    return np.sqrt(_squared_errors(reference, reconstructed).mean(axis=1))


def reconstruction_metrics(reference: np.ndarray, reconstructed: np.ndarray) -> dict[str, float]:
    """Summarize all frame-atom Euclidean errors, including retained frames.

    ``rmse`` is sqrt(mean_{t,i}(||x_ti - xhat_ti||^2)). ``max_error``
    and ``p95_error`` summarize the individual Euclidean distances. All three
    use the same length units as the input trajectory, with no rigid alignment.
    """
    squared = _squared_errors(reference, reconstructed)
    distances = np.sqrt(squared)
    return {
        "rmse": float(np.sqrt(squared.mean())),
        "max_error": float(distances.max()),
        "p95_error": float(np.percentile(distances, 95)),
    }
