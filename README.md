# Adaptive Temporal Sampling for Efficient Molecular Dynamics Visualization

**CSCI 596: Scientific Computing and Visualization — Programming Final Project**

Python 3.11+ · NumPy · Matplotlib · Reproducible experiments · MIT License

Molecular dynamics simulations can produce many nearly redundant trajectory frames. This project implements a lightweight Python tool that retains frames when atomic configurations have moved enough, then measures the tradeoff between data reduction and positional accuracy. It includes working XYZ processing, adaptive and uniform samplers, a small MD simulation, visualizations, tests, and reproducible experiments.

![Project workflow: read, select, compare, and evaluate](results/figures/workflow.png)

**Main finding:** at an equal frame budget, the adaptive rule improves reconstruction for the included intermittent-motion and driven Lennard–Jones examples. Steady oscillation is slightly worse, and linear drift is reconstructed equally well by both methods. Displacement thresholds are useful heuristics; they are not reconstruction-error guarantees.

## See the idea

![Synchronized full-reference, uniform, and adaptive atomic motion](results/figures/intermittent_comparison.gif)

*An analytic motion control, not an MD simulation. Each atom keeps the same color. The XY projections display identical physical times; uniform and adaptive panels reconstruct the same number of retained frames. The GIF uses 100 display times and is illustrative; numerical evaluation uses all 601 original frames.*

![Motion intensity, selected frames, tracked atom, and reconstruction error](results/figures/intermittent_comparison.png)

*Adaptive sampling concentrates retained frames around two motion bursts. The first panel shows consecutive-frame motion for interpretation; selection itself compares each candidate against the last retained frame. The error panel also reveals interpolation error near the edges of quiet intervals.*

## What the program does

- Reads plain, multi-frame XYZ trajectories with a fixed atom count and atom order.
- Computes RMS and maximum Euclidean atomic displacements.
- Selects frames using RMS displacement, an optional maximum-displacement trigger, and an optional maximum frame gap.
- Retains the first and last frames and preserves original timestamps in exported XYZ comments.
- Builds a uniform baseline with **exactly the same retained-frame count**.
- Reconstructs positions at original times using piecewise linear interpolation.
- Reports frame reduction, measured XYZ byte reduction, positional RMSE, maximum and 95th-percentile errors, and processing times.
- Produces readable PNG figures, synchronized GIF animations, raw CSV measurements, and JSON provenance.

The implementation is a trajectory postprocessor. Sampling does not change the MD integration timestep.

## Quick start

From the repository root, create an environment and install the package:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Python 3.12 is recommended. For the top-level library versions used in the checked-in run, install `requirements.txt` before the editable package:

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

Run a complete comparison on the included intermittent example:

```bash
mdsample compare data/intermittent.xyz \
  --rms-threshold 0.1 \
  --max-threshold 0.25 \
  --max-gap 80 \
  --output demo-output \
  --animate
```

This writes `adaptive.xyz`, `uniform.xyz`, `comparison.json`, `comparison.png`, and `comparison.gif` into `demo-output/`. The terminal reports retained frames and both reconstruction errors. `python -m mdsampling` is an equivalent entry point.

Run the tests or reproduce every experiment and figure:

```bash
python -m unittest discover -s tests -v
python scripts/reproduce.py
```

GIF encoding is the slowest stage. To regenerate the data, measurements, and static figures without encoding GIFs:

```bash
python scripts/reproduce.py --skip-animation
```

The entire workflow runs on a CPU and needs no GPU, external trajectory download, SciPy, or MD engine. Installation requires access to the Python package index. Generated examples and results are already included for immediate inspection.

## How selection works

Let $x_{t,i}$ be atom $i$ at frame $t$, and let $a$ be the last retained frame. Compute:

$$d_{\mathrm{RMS}}(t,a)=\sqrt{\frac{1}{N}\sum_{i=1}^{N}\|x_{t,i}-x_{a,i}\|_2^2}, \qquad d_{\max}(t,a)=\max_i\|x_{t,i}-x_{a,i}\|_2.$$

Keep a candidate when **any** enabled condition holds:

1. RMS displacement reaches the RMS threshold.
2. Maximum atomic displacement reaches the maximum threshold.
3. The number of input-frame intervals since the last retained frame reaches `max_gap`.

After retaining a candidate, it becomes the new anchor. Comparing with the last retained frame captures accumulated motion that small consecutive-frame displacements could hide. The maximum trigger helps prevent one moving atom from being diluted in a global RMS value.

```text
keep frame 0
anchor = 0
for each later frame t:
    measure displacement from anchor
    if RMS trigger OR maximum trigger OR maximum-gap trigger:
        keep t
        anchor = t
keep the final frame if it is not already retained
```

Selection scans all input coordinates in $O(TN)$ time. The present parser and evaluation workflow keep trajectories in memory; this is not an out-of-core implementation. See [the method](docs/method.md) for equations, reconstruction, complexity, and measurement definitions.

## Experiments and measured results

The experiment uses four original, deterministic datasets generated with seed 7:

| Dataset | Frames × atoms | Purpose | Coordinate units |
|---|---:|---|---|
| Intermittent motion | 601 × 24 | Analytic oscillations concentrated in two motion bursts | Arbitrary |
| Steady oscillation | 601 × 24 | Analytic control with continuous motion | Arbitrary |
| Constant drift | 601 × 24 | Exactly linear motion; exposes a limitation of displacement-based selection | Arbitrary |
| Lennard–Jones pulse | 601 × 27 | Actual force integration with a Langevin thermostat and two heating pulses | Reduced LJ length, $\sigma$ |

The MD example uses periodic minimum-image forces, a force-shifted Lennard–Jones potential, BAOAB integration, and unwrapped output coordinates. It is a small driven model with an unequilibrated initial lattice, not a calibrated material simulation. [Data documentation](data/README.md) explains the equations and parameters.

For each of eight declared RMS thresholds, the maximum threshold is 2.5 times the RMS threshold and `max_gap` is 80. The uniform baseline retains the same $K$ frames as the adaptive method. The representative row is the sweep point closest to 15% retention, chosen without looking at error. The available drift sweep reaches only 33 retained frames at its closest point; retention is matched **within each dataset**, not across datasets.

| Dataset | Frames retained by each method | Frame reduction | Adaptive RMSE | Uniform RMSE | Interpretation |
|---|---:|---:|---:|---:|---|
| Intermittent | 98 / 601 | 83.7% | 0.0145025 | 0.0302015 | 52.0% lower RMSE |
| Steady | 92 / 601 | 84.7% | 0.00324258 | 0.00316885 | 2.3% higher RMSE |
| Constant drift | 33 / 601 | 94.5% | < 1e-15 | < 1e-15 | Both effectively exact |
| Lennard–Jones | 94 / 601 | 84.4% | 0.00450348 | 0.00515492 | 12.6% lower RMSE |

RMSE is $\sqrt{\operatorname{mean}_{t,i}\|x_{t,i}-\hat{x}_{t,i}\|_2^2}$ over **all original frame–atom pairs**, including retained frames, with no rigid alignment. Each row uses the corresponding dataset's coordinate units. Errors should be compared within a row.

![All declared thresholds, showing reconstruction accuracy against retained frames](results/figures/accuracy_tradeoff.png)

*Each point is an exactly matched-budget comparison; outlined points are the representative rows above. Lines connect measured points and are not fitted models. At the coarsest LJ setting, adaptive sampling is worse, illustrating why the full sweep matters.*

![Selection processing costs and measured XYZ storage reductions](results/figures/cost_and_storage.png)

Adaptive selection took approximately 2 ms per trajectory in the checked-in run; uniform index selection took approximately 0.002–0.005 ms. Adaptive selection has a real analysis cost. The small CPU microbenchmark uses one warm-up and seven timed calls per setting, recording medians and interquartile ranges. Selection timing includes input validation and excludes file I/O, reconstruction, plotting, and threshold-sweep tuning. Reconstruction is timed separately. Storage savings do not establish an interactive rendering speedup.

Inspect the [raw measurements](results/metrics.csv), [representative indices and exported byte counts](results/representatives.json), [machine and timing protocol](results/environment.json), and [technical report](docs/report.md). The results describe one seed and small examples; there is no statistical claim of superiority on general MD workloads.

## A molecular dynamics example

![Temperature and displacement during the driven Lennard-Jones simulation](results/figures/lj_diagnostics.png)

*Shaded intervals indicate thermostat heating targets. Measured kinetic temperature fluctuates and need not equal the target. Energy is exchanged with the thermostat, so total energy is not expected to be conserved in this run.*

![Initial and final configurations, with trajectories of three particles](results/figures/lj_structure.png)

The [MD comparison plot](results/figures/lj_pulse_comparison.png) and [synchronized MD animation](results/figures/lj_pulse_comparison.gif) show the same analysis on simulated particles. An independent unthermostatted velocity-Verlet check records maximum relative energy drift of approximately $7.80\times10^{-7}$ over 500 steps at $\Delta t=0.001$; tests also verify the force against a finite-difference energy gradient and timestep convergence.

## Use your own XYZ file

```bash
mdsample compare path/to/trajectory.xyz \
  --rms-threshold 0.05 \
  --max-threshold 0.15 \
  --max-gap 50 \
  --dt 0.01 \
  --output demo-output
```

Thresholds use the input coordinate units. `--dt` supplies the frame-time interval when comments contain no timestamps. If timestamps are supplied, every frame must contain one, and they must increase strictly. For example:

```text
2
time=0.0 units=angstrom
Ar 0.0 0.0 0.0
Ar 1.4 0.0 0.0
2
time=0.1 units=angstrom
Ar 0.02 0.0 0.0
Ar 1.41 0.0 0.0
```

Atom rows must contain exactly an element label and three coordinates. The reader checks atom counts, symbol order, finite coordinates, and timestamps. Atom identities must remain in the same order; swapping two atoms of the same element cannot be detected from plain XYZ. Unwrap periodic trajectories before processing. Extended XYZ cell/property metadata is not supported.

The baseline is uniform in frame index. That equals uniform temporal sampling for the constant-interval benchmark files; irregular user timestamps remain valid for reconstruction, but require this distinction when interpreting the baseline. The animation resamples all panels onto uniformly spaced physical display times.

## Repository layout

```text
adaptive-md-sampling/
├── README.md                     # Project introduction, visuals, results, and usage
├── pyproject.toml                # Installable package and mdsample command
├── requirements.txt              # Versions used in the saved experiment
├── configs/benchmark.json         # Declared sweep, data sizes, seed, and timing repeats
├── src/mdsampling/
│   ├── io.py                     # Validated trajectory model and XYZ I/O
│   ├── sampling.py               # Adaptive selection and exact-budget uniform baseline
│   ├── metrics.py                # Motion metrics and time-aware reconstruction
│   ├── generators.py             # Analytic controls and original LJ simulation
│   ├── visualization.py          # Comparison figures and synchronized animations
│   └── cli.py                    # User-facing comparison command
├── scripts/
│   ├── generate_data.py          # Generate original trajectories and diagnostics
│   ├── run_benchmark.py          # Run comparisons, timings, and selected XYZ exports
│   ├── make_figures.py            # Generate all README figures
│   ├── validate_results.py        # Recompute errors and check provenance
│   └── reproduce.py              # Run the complete workflow
├── data/                         # Four XYZ inputs, provenance, and MD diagnostics
├── results/                      # Raw CSV/JSON, summary, figures, and sampled XYZ
├── tests/                        # 43 unit, integration, and scientific checks
├── docs/                         # Method, report, limitations, references, presentation
└── .github/workflows/ci.yml       # Test and CLI smoke-check workflow
```

## Validation and limitations

The test suite checks cumulative motion, the maximum-atom safeguard, endpoint retention, exact uniform counts, reconstruction at irregular timestamps, analytical error values, XYZ roundtrips, invalid input, deterministic generators, MD force consistency, and command-line outputs. `scripts/validate_results.py` additionally recomputes every saved sweep error and verifies source hashes, exported frames, and image files. The GitHub Actions configuration is provided; hosted CI status is available only after upload and execution.

The method can miss excursions below its thresholds, cannot recover motions absent from the input, and is not invariant to rigid translation or rotation. A maximum frame gap reduces long intervals but does not bound reconstruction error. Spatial accuracy here does not establish preservation of velocities, forces, thermodynamics, transport statistics, or simulation restart states. Read the [limitations](docs/limitations.md) before interpreting the sampled trajectory scientifically.

Useful extensions include interpolation-error-aware refinement, time-based gap limits, streaming I/O, independently sourced production trajectories, multiple seeds, and direct visualization-latency measurements.

## Course presentation, references, and publishing

The project connects molecular dynamics integration, scientific data analysis, algorithmic efficiency, and scientific visualization. The [one-minute repository walkthrough](docs/presentation.md) provides the problem, method, and measured outcome for the required informal presentation. The [submission checklist](docs/submission.md) maps the deliverables to the Programming option and explains how to upload the repository.

See [primary scientific and format references](docs/references.md) and [the reviewed classmate repository structures](docs/repository-references.md). Classmate repositories informed organization only; project source, data, figures, and explanations were created for this topic. Implementation and documentation were developed with AI assistance and should be reviewed against the course's applicable disclosure rules.

Licensed under [MIT](LICENSE).
