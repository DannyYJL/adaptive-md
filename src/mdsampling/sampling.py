"""Threshold-based temporal selection and exact-budget uniform sampling."""

from __future__ import annotations

import numbers
import numpy as np

from .io import _positions_array


def _positive_threshold(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number.")
    return float(value)


def adaptive_sample(
    positions: np.ndarray,
    rms_threshold: float,
    max_threshold: float | None = None,
    max_gap: int | None = None,
) -> np.ndarray:
    """Keep frames whose configuration moved sufficiently from the last kept frame.

    A candidate is retained when ``sqrt(mean_i(||x_i - x_last,i||^2))``
    reaches ``rms_threshold`` OR any atom moves at least ``max_threshold``.
    ``max_gap`` optionally limits the number of original frame intervals between
    retained frames. Both endpoints are always kept, including a single frame.

    The selection loop is O(T*N), with O(N) transient work and O(K) output.
    Input validation additionally creates an O(T*N) boolean temporary, and the
    supplied trajectory itself remains in memory. A displacement threshold
    is a selection heuristic, not a guarantee on linear reconstruction error.
    """
    array = _positions_array(positions)
    rms_limit = _positive_threshold(rms_threshold, "rms_threshold")
    maximum_limit = None if max_threshold is None else _positive_threshold(max_threshold, "max_threshold")
    if max_gap is not None and (isinstance(max_gap, (bool, np.bool_)) or not isinstance(max_gap, numbers.Integral) or max_gap < 1):
        raise ValueError("max_gap must be a positive integer or None.")
    selected = [0]
    last = 0
    for frame in range(1, len(array)):
        difference = array[frame] - array[last]
        squared = np.einsum("ij,ij->i", difference, difference)
        rms = float(np.sqrt(squared.mean()))
        maximum = float(np.sqrt(squared.max()))
        if rms >= rms_limit or (maximum_limit is not None and maximum >= maximum_limit) or (max_gap is not None and frame - last >= max_gap):
            selected.append(frame)
            last = frame
    if selected[-1] != len(array) - 1:
        selected.append(len(array) - 1)
    return np.asarray(selected, dtype=np.intp)


def uniform_sample(n_frames: int, n_keep: int) -> np.ndarray:
    """Return exactly K unique, nearly equally spaced frame indices.

    For T > 1, 2 <= K <= T is required so both endpoints are included.
    Consecutive retained gaps differ by at most one original frame interval.
    """
    if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral) for value in (n_frames, n_keep)):
        raise ValueError("n_frames and n_keep must be integers.")
    if n_frames < 1 or n_keep < 1 or n_keep > n_frames or (n_frames > 1 and n_keep < 2):
        raise ValueError("Require T >= 1 and 2 <= K <= T, except K=1 for T=1.")
    if n_frames == 1:
        return np.array([0], dtype=np.intp)
    # Integer arithmetic prevents duplicate indices and avoids linspace rounding.
    return np.asarray([(i * (n_frames - 1)) // (n_keep - 1) for i in range(n_keep)], dtype=np.intp)
