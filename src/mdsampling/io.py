"""Strict plain XYZ input/output with optional time and unit metadata.

Atom order must remain fixed throughout a trajectory. Cell geometry and periodic
boundary unwrapping are deliberately outside this plain XYZ interface.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import shlex
from typing import Sequence

import numpy as np


def _positions_array(positions: np.ndarray) -> np.ndarray:
    """Validate a nonempty (frames, atoms, 3) finite coordinate array."""
    try:
        array = np.asarray(positions, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Positions must be a numeric (frames, atoms, 3) array.") from exc
    if array.ndim != 3 or array.shape[2] != 3 or min(array.shape[:2]) < 1:
        raise ValueError("Positions must have shape (frames >= 1, atoms >= 1, 3).")
    if not np.isfinite(array).all():
        raise ValueError("Positions must contain only finite coordinates.")
    return array


def _times_array(times: np.ndarray, n_frames: int) -> np.ndarray:
    """Validate strictly increasing finite frame times."""
    array = np.asarray(times, dtype=float)
    if array.shape != (n_frames,) or not np.isfinite(array).all():
        raise ValueError("Times must be a finite one-dimensional array, one per frame.")
    if np.any(np.diff(array) <= 0):
        raise ValueError("Frame times must be strictly increasing.")
    return array


def _indices_array(indices: Sequence[int], n_frames: int, *, endpoints: bool) -> np.ndarray:
    """Validate retained indices without silently truncating floating values."""
    array = np.asarray(indices)
    if array.ndim != 1 or array.size == 0 or array.dtype.kind not in "iu":
        raise ValueError("Indices must be a nonempty one-dimensional integer sequence.")
    if array[0] < 0 or array[-1] >= n_frames or np.any(np.diff(array.astype(float)) <= 0):
        raise ValueError("Indices must be in range, strictly increasing, and unique.")
    array = array.astype(np.intp)
    if endpoints and (array[0] != 0 or array[-1] != n_frames - 1):
        raise ValueError("Reconstruction requires both trajectory endpoints.")
    return array


@dataclass
class Trajectory:
    """Coordinates, fixed atom identities, physical times, and length units.

    Coordinates are not aligned or unwrapped automatically. For imported data,
    provide continuous coordinates before interpolation across periodic faces.
    """

    symbols: tuple[str, ...]
    positions: np.ndarray
    times: np.ndarray
    units: str = "reduced LJ units"

    def __post_init__(self) -> None:
        self.positions = _positions_array(self.positions)
        self.symbols = tuple(self.symbols)
        if len(self.symbols) != self.positions.shape[1]:
            raise ValueError("The number of symbols must equal the number of atoms.")
        if any(not isinstance(s, str) or not s or any(c.isspace() for c in s) for s in self.symbols):
            raise ValueError("Each atom symbol must be a nonempty token without whitespace.")
        self.times = _times_array(self.times, len(self.positions))
        if not isinstance(self.units, str) or not self.units.strip() or any(c in self.units for c in "\r\n"):
            raise ValueError("Units must be a nonempty single-line string.")

    @property
    def n_frames(self) -> int:
        return self.positions.shape[0]

    @property
    def n_atoms(self) -> int:
        return self.positions.shape[1]


def _comment_metadata(comment: str, line_number: int) -> dict[str, str]:
    if re.search(r"(?:^|\s)(?:Lattice|Properties)=", comment):
        raise ValueError(f"Line {line_number}: extended XYZ is unsupported; export plain XYZ with unwrapped coordinates.")
    if not re.search(r"(?:^|\s)(?:time|units)=", comment):
        return {}
    try:
        tokens = shlex.split(comment)
    except ValueError as exc:
        raise ValueError(f"Line {line_number}: malformed quoted XYZ metadata.") from exc
    metadata: dict[str, str] = {}
    for token in tokens:
        key, separator, value = token.partition("=")
        if not separator or key not in {"time", "units"}:
            continue
        if key in metadata:
            raise ValueError(f"Line {line_number}: duplicate {key} metadata.")
        metadata[key] = value
    return metadata


def read_xyz(path: str | Path, dt: float = 1.0) -> Trajectory:
    """Read a fixed-atom plain XYZ trajectory.

    Each atom row must contain exactly ``symbol x y z``. Optional comment tokens
    ``time=... units=...`` preserve times and units. If no frame supplies time,
    frame times are ``arange(T) * dt``; partially specified times are rejected.
    Unknown units are reported as ``unspecified`` rather than inferred.
    """
    if isinstance(dt, (bool, np.bool_)) or not np.isscalar(dt) or not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be a positive finite number.")
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    cursor = 0
    frames: list[list[list[float]]] = []
    symbols: tuple[str, ...] | None = None
    times: list[float | None] = []
    declared_units: list[str] = []
    while cursor < len(lines):
        if not lines[cursor].strip():
            cursor += 1
            continue
        if not re.fullmatch(r"[1-9]\d*", lines[cursor].strip()):
            raise ValueError(f"Line {cursor + 1}: expected a positive integer atom count.")
        count = int(lines[cursor].strip())
        cursor += 1
        if cursor >= len(lines):
            raise ValueError("Truncated XYZ: missing the frame comment line.")
        metadata = _comment_metadata(lines[cursor], cursor + 1)
        cursor += 1
        if "time" in metadata:
            try:
                time = float(metadata["time"])
            except ValueError as exc:
                raise ValueError("XYZ time metadata must be numeric.") from exc
            if not np.isfinite(time):
                raise ValueError("XYZ time metadata must be finite.")
            times.append(time)
        else:
            times.append(None)
        if "units" in metadata:
            declared_units.append(metadata["units"])
        if len(lines) - cursor < count:
            raise ValueError(f"Truncated XYZ: frame {len(frames)} requires {count} atom rows.")
        frame_symbols: list[str] = []
        frame_positions: list[list[float]] = []
        for _ in range(count):
            tokens = lines[cursor].split()
            if len(tokens) != 4:
                raise ValueError(f"Line {cursor + 1}: expected exactly symbol x y z (plain XYZ).")
            frame_symbols.append(tokens[0])
            try:
                coordinates = [float(value) for value in tokens[1:]]
            except ValueError as exc:
                raise ValueError(f"Line {cursor + 1}: coordinates must be numeric.") from exc
            if not np.isfinite(coordinates).all():
                raise ValueError(f"Line {cursor + 1}: coordinates must be finite.")
            frame_positions.append(coordinates)
            cursor += 1
        current_symbols = tuple(frame_symbols)
        if symbols is None:
            symbols = current_symbols
        elif current_symbols != symbols:
            raise ValueError(f"Frame {len(frames)} changes the atom count, symbols, or order.")
        frames.append(frame_positions)
    if not frames or symbols is None:
        raise ValueError("XYZ file contains no trajectory frames.")
    if any(time is None for time in times) and not all(time is None for time in times):
        raise ValueError("XYZ time metadata must be present on every frame or on none.")
    if len(set(declared_units)) > 1:
        raise ValueError("XYZ units must be consistent across frames.")
    units = declared_units[0] if declared_units else "unspecified"
    frame_times = np.arange(len(frames), dtype=float) * dt if times[0] is None else np.array(times, dtype=float)
    return Trajectory(symbols, np.array(frames, dtype=float), frame_times, units)


def write_xyz(path: str | Path, trajectory: Trajectory, indices: Sequence[int] | None = None) -> None:
    """Write selected frames without discarding their original time metadata."""
    # Revalidate arrays in case the caller modified a dataclass member in place.
    trajectory.__post_init__()
    selected = np.arange(trajectory.n_frames) if indices is None else _indices_array(indices, trajectory.n_frames, endpoints=False)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as stream:
        for index in selected:
            stream.write(f"{trajectory.n_atoms}\n")
            stream.write(f"time={trajectory.times[index]:.17g} units={shlex.quote(trajectory.units)} source_frame={index}\n")
            for symbol, position in zip(trajectory.symbols, trajectory.positions[index]):
                stream.write(f"{symbol} {position[0]:.17g} {position[1]:.17g} {position[2]:.17g}\n")
