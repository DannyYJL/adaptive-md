"""Headless, reproducible comparison plots and synchronized molecular animations."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from .metrics import reconstruct_linear, displacement_metrics

NAVY = "#142D4E"
TEAL = "#008C95"
ORANGE = "#DF6D37"


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": NAVY, "text.color": NAVY, "axes.titleweight": "bold",
        "figure.facecolor": "white", "axes.facecolor": "#F7F9FC", "savefig.facecolor": "white",
        "grid.color": "#DDE4ED", "axes.grid": True, "grid.alpha": 0.65})


def comparison_plot(trajectory, adaptive, uniform, path, title="Trajectory comparison", atom=0):
    """Plot displacement, selection times, a tracked atom, and reconstruction error."""
    style()
    pos, times = trajectory.positions, trajectory.times
    a = reconstruct_linear(pos, adaptive, times)
    u = reconstruct_linear(pos, uniform, times)
    rms, maximum = displacement_metrics(pos)
    fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True,
        gridspec_kw={"height_ratios": [1, 0.6, 1.25, 1]}, constrained_layout=True)
    fig.suptitle(f"{title}  |  {len(adaptive)}/{len(times)} frames retained by each method", fontsize=16)
    axes[0].plot(times, rms, color=NAVY, label="Consecutive-frame RMS displacement")
    axes[0].plot(times, maximum, color="#8799B0", alpha=0.7, label="Consecutive-frame maximum")
    axes[0].set_ylabel("Displacement")
    axes[0].legend(loc="upper left", ncol=2, fontsize=8)
    axes[1].vlines(times[uniform], 0.05, 0.4, color=ORANGE, linewidth=1)
    axes[1].vlines(times[adaptive], 0.6, 0.95, color=TEAL, linewidth=1)
    axes[1].set_yticks([0.22, 0.78], ["Uniform", "Adaptive"])
    axes[1].set_ylim(0, 1)
    axes[1].grid(False)
    axes[2].plot(times, pos[:, atom, 0], color=NAVY, linewidth=2, label=f"Reference atom {atom}: x")
    axes[2].plot(times, u[:, atom, 0], color=ORANGE, linestyle="--", label="Uniform reconstruction")
    axes[2].plot(times, a[:, atom, 0], color=TEAL, linestyle=":", linewidth=2, label="Adaptive reconstruction")
    axes[2].set_ylabel("x coordinate")
    axes[2].legend(loc="upper left", ncol=3, fontsize=8)
    for reconstructed, color, label in ((u, ORANGE, "Uniform"), (a, TEAL, "Adaptive")):
        error = np.sqrt(np.mean(np.sum((pos - reconstructed) ** 2, axis=2), axis=1))
        axes[3].plot(times, error, color=color, label=label)
    axes[3].set_ylabel("Frame RMS error")
    axes[3].set_xlabel("Time (input timestamp units)")
    axes[3].legend(fontsize=8)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def comparison_animation(trajectory, adaptive, uniform, path, n_frames=100):
    """Render identical physical times in all panels; show an XY projection, not bonds.

    Animation frames use equally spaced physical times, distinct from retained
    data frames. All three panels are interpolated onto this display-time grid,
    including the full reference when an input has irregular timestamps.
    """
    style()
    pos = trajectory.positions
    variants = [pos, reconstruct_linear(pos, uniform, trajectory.times),
        reconstruct_linear(pos, adaptive, trajectory.times)]
    display_times = np.linspace(trajectory.times[0], trajectory.times[-1], min(n_frames, len(pos)))
    display_variants = []
    for coordinates in variants:
        flat = coordinates.reshape(len(pos), -1)
        displayed = np.column_stack([np.interp(display_times, trajectory.times, flat[:, j]) for j in range(flat.shape[1])])
        display_variants.append(displayed.reshape(len(display_times), pos.shape[1], 3))
    titles = [f"Full reference: {len(pos)} frames", f"Uniform: {len(uniform)} frames",
        f"Adaptive: {len(adaptive)} frames"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.2))
    fig.subplots_adjust(left=0.05, right=0.99, bottom=0.2, top=0.82, wspace=0.28)
    fig.suptitle("Same physical time, same frame budget | XY projection", fontsize=13)
    low = pos[:, :, :2].min(axis=(0, 1)) - 0.35
    high = pos[:, :, :2].max(axis=(0, 1)) + 0.35
    scatters = []
    colors = np.arange(pos.shape[1])
    for ax, coordinates, title in zip(axes, display_variants, titles):
        scatters.append(ax.scatter(coordinates[0, :, 0], coordinates[0, :, 1],
            c=colors, cmap="viridis", s=35, edgecolor="white", linewidth=0.5))
        ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), xlabel="x", ylabel="y", title=title)
        ax.set_aspect("equal", adjustable="box")
    stamp = fig.text(0.5, 0.035, "", ha="center", fontsize=9)
    frames = np.arange(len(display_times))

    def update(index):
        for scatter, coordinates in zip(scatters, display_variants):
            scatter.set_offsets(coordinates[index, :, :2])
        stamp.set_text(f"Time = {display_times[index]:.3f} | Coordinates in {trajectory.units}")
        return [*scatters, stamp]

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    anim.save(str(Path(path)), writer=PillowWriter(fps=15), dpi=95)
    plt.close(fig)
