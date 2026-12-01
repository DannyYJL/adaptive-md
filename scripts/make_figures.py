"""Regenerate all README figures from committed measurements and trajectories."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from mdsampling.io import read_xyz
from mdsampling.metrics import displacement_metrics
from mdsampling.visualization import style, comparison_plot, comparison_animation, NAVY, TEAL, ORANGE

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"intermittent": "Intermittent motion (analytic)", "steady": "Steady oscillation (analytic)",
    "drift": "Constant drift (analytic)", "lj_pulse": "Lennard-Jones simulation"}


def workflow(out):
    fig, ax = plt.subplots(figsize=(12, 3.2), constrained_layout=True)
    ax.set(xlim=(-0.1, 12.15), ylim=(0, 3.2))
    ax.axis("off")
    ax.text(0.1, 2.85, "ADAPTIVE TEMPORAL SAMPLING", size=21, color=NAVY, weight="bold")
    ax.text(0.1, 2.45, "Keep more frames when configurations change. Measure what is lost.", size=12)
    stages = [(0.1, "01  READ", "XYZ trajectory\nStable atom order\nUnwrapped positions"),
        (3.15, "02  SELECT", "RMS + maximum displacement\nCompare to last retained frame\nAlways keep endpoints"),
        (6.2, "03  COMPARE", "Uniform baseline\nExactly the same frame count\nInterpolate original times"),
        (9.25, "04  EVALUATE", "Reconstruction error\nFrame and byte reduction\nMeasured processing time")]
    for i, (x, heading, text) in enumerate(stages):
        ax.add_patch(FancyBboxPatch((x, 0.3), 2.65, 1.65, boxstyle="round,pad=0.12", fc="#ECF4F7", ec="#C9DDE6"))
        ax.text(x + 0.1, 1.62, heading, size=11, weight="bold", color=TEAL)
        ax.text(x + 0.1, 1.13, text, size=8.8, va="center", linespacing=1.6)
        if i < 3:
            ax.add_patch(FancyArrowPatch((x + 2.8, 1.1), (x + 2.95, 1.1), arrowstyle="->", mutation_scale=12, color=NAVY))
    fig.savefig(out / "workflow.png", dpi=160)
    plt.close(fig)


def tradeoff(records, reps, out):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.8), constrained_layout=True)
    fig.suptitle("Accuracy versus retained frames | exactly matched budgets at every point", fontsize=15)
    for ax, (dataset, title) in zip(axes.flat, LABELS.items()):
        ax.set(title=title, xlabel="Retained frames (%)", ylabel="Positional RMSE")
        if dataset == "drift":
            ax.text(0.5, 0.55, "Both methods reconstruct constant drift\nto numerical precision (RMSE < 1e-15).", transform=ax.transAxes,
                ha="center", va="center", linespacing=1.6, size=11)
            ax.text(0.5, 0.25, "Motion magnitude alone does not\ndetermine interpolation difficulty.", transform=ax.transAxes, ha="center", size=10)
            ax.set(ylim=(0, 1), yticks=[], xlim=(0, 100))
            continue
        for method, color in (("uniform", ORANGE), ("adaptive", TEAL)):
            points = sorted((r for r in records if r["dataset"] == dataset and r["method"] == method), key=lambda r: r["retention"])
            ax.plot([r["retention"] * 100 for r in points], [r["rmse"] for r in points], "o-", color=color, label=method.capitalize(), markersize=5)
            rep = reps[dataset][method]
            ax.scatter([rep["retention"] * 100], [rep["rmse"]], s=125, facecolors="none", edgecolors=NAVY, linewidths=1)
        ax.legend(fontsize=9)
        unit = "sigma" if dataset == "lj_pulse" else "arbitrary length"
        ax.set_ylabel(f"Positional RMSE ({unit})")
    fig.savefig(out / "accuracy_tradeoff.png", dpi=160)
    plt.close(fig)


def cost_figure(reps, out, repeats):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    fig.suptitle("Storage savings have a processing cost", fontsize=16)
    names = list(reps)
    x = np.arange(len(names))
    for offset, method, color in ((-0.18, "uniform", ORANGE), (0.18, "adaptive", TEAL)):
        a = [reps[d][method] for d in names]
        axes[0].bar(x + offset, [r["selection_ms_median"] for r in a], 0.34, color=color, label=method.capitalize())
        axes[1].bar(x + offset, [100 * r["byte_reduction"] for r in a], 0.34, color=color)
    axes[0].set(yscale="log", ylabel="Selection median (ms, logarithmic scale)", title=f"One warm-up + {repeats} timed calls")
    axes[0].legend(fontsize=9)
    axes[1].set(ylabel="Measured XYZ byte reduction (%)", ylim=(0, 100), title="Representative equal-budget samples")
    for ax in axes:
        ax.set_xticks(x, ["Intermittent", "Steady", "Drift", "LJ"])
        ax.grid(axis="x", visible=False)
    fig.savefig(out / "cost_and_storage.png", dpi=160)
    plt.close(fig)


def lj_diagnostics(out):
    data = json.loads((ROOT / "data/lj_diagnostics.json").read_text())
    d = data["diagnostics"]
    trajectory = read_xyz(ROOT / "data/lj_pulse.xyz")
    rms, _ = displacement_metrics(trajectory.positions)
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), constrained_layout=True, sharex=True)
    fig.suptitle("A simulated test case: driven Lennard-Jones particles", fontsize=15)
    axes[0].plot(d["time"], d["target_temperature"], color="#8B9AAD", linestyle="--", label="Langevin target")
    axes[0].plot(d["time"], d["kinetic_temperature"], color=NAVY, label="Measured kinetic temperature")
    axes[0].set_ylabel("Temperature (epsilon / kB)")
    axes[0].legend(fontsize=9)
    axes[1].plot(trajectory.times, rms, color=TEAL)
    axes[1].set(xlabel="Time (reduced LJ time)", ylabel="Consecutive RMS displacement (sigma)")
    for ax in axes:
        for left, right in data["settings"]["heating_windows_fraction"]:
            ax.axvspan(left * trajectory.times[-1], right * trajectory.times[-1], color=ORANGE, alpha=0.12)
    fig.savefig(out / "lj_diagnostics.png", dpi=160)
    plt.close(fig)
    fig = plt.figure(figsize=(10.5, 5.5))
    fig.subplots_adjust(left=0.02, right=0.95, bottom=0.13, top=0.85, wspace=0.1)
    low = trajectory.positions.min(axis=(0, 1)) - 0.2
    high = trajectory.positions.max(axis=(0, 1)) + 0.2
    for panel, frame, title in ((1, 0, "Initial configuration"), (2, -1, "Final unwrapped configuration")):
        ax = fig.add_subplot(1, 2, panel, projection="3d")
        p = trajectory.positions[frame]
        ax.scatter(*p.T, c=np.arange(len(p)), cmap="viridis", s=50, edgecolor="white")
        for atom in (0, 1, 2):
            trace = trajectory.positions[:, atom]
            if frame == -1:
                ax.plot(*trace.T, linewidth=1.2, alpha=0.8)
        ax.set(title=title, xlabel="x (sigma)", ylabel="y (sigma)", zlabel="z (sigma)",
            xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(low[2], high[2]))
        ax.set_box_aspect((1, 1, 1))
        ax.grid(True)
    fig.suptitle("27 particles | atom labels are display markers; lines trace three atoms", fontsize=12)
    fig.savefig(out / "lj_structure.png", dpi=160, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-animation", action="store_true")
    args = parser.parse_args()
    style()
    out = ROOT / "results/figures"
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads((ROOT / "configs/benchmark.json").read_text())
    reps = json.loads((ROOT / "results/representatives.json").read_text())
    with (ROOT / "results/metrics.csv").open() as stream:
        records = list(csv.DictReader(stream))
    for record in records:
        for key in ("retention", "rmse"):
            record[key] = float(record[key])
    workflow(out)
    tradeoff(records, reps, out)
    cost_figure(reps, out, config["timing_repeats"])
    lj_diagnostics(out)
    for dataset in ("intermittent", "lj_pulse"):
        trajectory = read_xyz(ROOT / "data" / f"{dataset}.xyz")
        a, u = reps[dataset]["adaptive"]["indices"], reps[dataset]["uniform"]["indices"]
        comparison_plot(trajectory, a, u, out / f"{dataset}_comparison.png", LABELS[dataset])
        if not args.skip_animation:
            comparison_animation(trajectory, a, u, out / f"{dataset}_comparison.gif", config["animation_frames"])
    print(f"Figures saved to {out}")


if __name__ == "__main__":
    main()
