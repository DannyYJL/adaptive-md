# Adaptive Temporal Sampling for Efficient Molecular Dynamics Visualization

## Abstract

This programming project implements a Python tool that selects representative XYZ trajectory frames using atomic displacement thresholds. It compares adaptive selection with uniform sampling at exactly equal retained frame counts and reconstructs both trajectories at the original timestamps. Four reproducible examples include intermittent analytic motion, steady oscillation, constant drift, and an integrated Lennard-Jones (LJ) system with heating pulses. At representative settings, adaptive sampling reduces RMSE by 52.0% for intermittent motion and 12.6% for the LJ example. It slightly worsens steady-motion accuracy and provides no meaningful advantage for constant drift. Selection also costs more computation. The implemented outcome is therefore a measurable, conditional storage-accuracy tradeoff, rather than a universal accuracy or visualization-speed improvement.

## Research question

Frequently recorded MD coordinates can repeat similar configurations across many frames. Uniformly discarding frames is inexpensive, but it allocates the same temporal resolution to quiet and active intervals. The question is whether a lightweight displacement-based selector can use a fixed frame budget more effectively when motion varies over time.

The comparison concerns positional reconstruction after temporal reduction. It does not measure preservation of thermodynamic statistics, chemical events, force accuracy, or a production viewer's frame rate. A smaller file is a useful output in itself, but faster playback requires a separate experiment.

## Implemented method

For candidate frame `t` and most recently retained frame `s`, the selector computes:

```text
RMS(t,s) = sqrt(mean_i(norm(x[t,i] - x[s,i])^2))
MAX(t,s) = max_i(norm(x[t,i] - x[s,i]))
```

It retains the candidate when RMS reaches its threshold, MAX reaches its threshold, or the frame gap reaches 80 original intervals. Both endpoints are retained. The maximum-displacement condition can detect substantial movement of an individual atom that an average could dilute. The gap condition maintains occasional coverage of quiet intervals. Consecutive-frame displacements are also calculated for visualization, but selection compares against the last retained configuration.

The algorithm is a displacement heuristic, with no guaranteed bound on interpolation error. Its scan requires `O(T*N)` work. The current implementation loads the complete trajectory; validation and reconstruction also allocate arrays, so this is not a streaming solution for arbitrarily large files.

For each adaptive output with `K` retained frames, the uniform baseline selects exactly `K` indices including both endpoints. Its consecutive index gaps differ by at most one. Both methods use the same piecewise linear interpolation, weighted by elapsed timestamp differences. They preserve original retained timestamps, avoiding artificial acceleration caused by treating unevenly spaced samples as evenly spaced frames.

Error is evaluated over all original frame-atom pairs, including retained frames:

```text
RMSE = sqrt(mean_(t,i)(norm(x[t,i] - reconstructed[t,i])^2))
```

Maximum and 95th-percentile errors summarize individual Euclidean atomic distances. No rigid alignment, mass weighting, or coordinate-axis averaging is applied. Frame reduction is `1-K/T`; actual exported XYZ byte reduction is measured separately.

![Implemented processing and evaluation workflow](../results/figures/workflow.png)

## Experiment setup

All datasets contain 601 frames and use seed 7. Three analytic controls contain 24 particles and span arbitrary time 0 to 12. Intermittent motion uses smooth phase changes concentrated near times 3.5 and 8.5; steady motion oscillates continuously. Constant drift translates every particle at fixed velocity and is exactly linear in time. These are constructed controls with arbitrary coordinate units, not physical MD simulations.

The LJ example integrates 27 particles at density 0.55 in a periodic cubic box. It uses reduced units with `m=sigma=epsilon=k_B=1`, a force-shifted cutoff `min(2.5,0.49*L)`, and BAOAB Langevin integration. The integration step is 0.002 tau, with every fifth step recorded over 6 tau. The bath target rises from 0.04 to 0.7 in two windows. Center-of-mass momentum is constrained, and kinetic temperature uses `3*N-3` degrees of freedom. Output coordinates remain unwrapped. The initial lattice is unequilibrated, and thermostat energy exchange makes total energy nonconserved. Exact formulas and provenance are in the [data documentation](../data/README.md); numerical sources appear in [references](references.md).

The configured RMS thresholds are `0.015, 0.025, 0.04, 0.065, 0.1, 0.16, 0.25, 0.4`; the maximum-displacement threshold is 2.5 times RMS. This yields 32 adaptive configurations and 32 matched uniform comparisons. The predeclared representative rule chooses the threshold producing retention closest to 15%, breaking ties toward the lower threshold, without examining reconstruction error or which method wins. The drift sweep never approaches 15%: its closest candidate retains only 33 frames, or 5.49%. The representative rule is consequently not an exact 15% constraint.

Input checksums are recorded in [manifest.json](../data/manifest.json) and [environment.json](../results/environment.json). Measurements used Python 3.12.14 and NumPy 2.3.5 on macOS 15.1, ARM64. These are small, single-process resident-array experiments with one seed, not a statistical population study.

## Results

The following tables use [representatives.json](../results/representatives.json), with the full sweep retained in [metrics.csv](../results/metrics.csv). Within each row, both methods use the displayed frame count and reduction.

| Dataset | RMS threshold | MAX threshold | Kept / input | Retention | Frame reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Intermittent | 0.065 | 0.1625 | 98 / 601 | 16.31% | 83.69% |
| Steady | 0.100 | 0.2500 | 92 / 601 | 15.31% | 84.69% |
| Drift | 0.015 | 0.0375 | 33 / 601 | 5.49% | 94.51% |
| LJ pulses | 0.040 | 0.1000 | 94 / 601 | 15.64% | 84.36% |

| Dataset | Method | RMSE | Maximum error | 95th-percentile error |
| --- | --- | ---: | ---: | ---: |
| Intermittent | Adaptive | 0.0145025 | 0.0557854 | 0.0328322 |
| Intermittent | Uniform | 0.0302015 | 0.363343 | 0.0585651 |
| Steady | Adaptive | 0.00324258 | 0.00879724 | 0.00618112 |
| Steady | Uniform | 0.00316885 | 0.00877971 | 0.00604585 |
| Drift | Adaptive | 1.67490e-16 | 5.43896e-16 | 3.14018e-16 |
| Drift | Uniform | 1.67381e-16 | 5.43896e-16 | 3.14018e-16 |
| LJ pulses | Adaptive | 0.00450348 | 0.0290788 | 0.00892743 |
| LJ pulses | Uniform | 0.00515492 | 0.0487278 | 0.0116746 |

Analytic errors and thresholds use arbitrary length units; LJ values use sigma. Absolute magnitudes should not be compared across those unit systems.

Intermittent motion benefits most: adaptive RMSE is 52.0% lower, with a substantially smaller worst-case error. Retained frames concentrate around the bursts, where uniform spacing misses more curvature. The LJ representative has 12.6% lower RMSE, and lower maximum and percentile errors. This smaller benefit supports testing integrated dynamics without implying the deliberately favorable analytic result generalizes unchanged.

Steady-motion adaptive RMSE is 2.33% higher, with slightly higher maximum and percentile errors. Uniform allocation already matches a workload whose motion persists throughout. Drift errors are effectively zero for both methods; percentage differences near `1e-16` are numerical noise, not an advantage. Constant motion can have substantial displacement while requiring only endpoints for linear reconstruction.

The sweep also limits the positive LJ finding. At the largest threshold, 0.4, both methods retain nine frames. Adaptive RMSE is 0.109205 sigma versus uniform 0.0996004 sigma, approximately 9.6% worse. Adaptive maximum error is 0.527984 versus 0.408026 sigma, and its percentile error is 0.228054 versus 0.211494 sigma. A successful representative setting therefore does not establish dominance at all reduction levels.

![Accuracy across the complete threshold sweep](../results/figures/accuracy_tradeoff.png)

![Intermittent motion, retained times, and reconstruction error](../results/figures/intermittent_comparison.png)

## Processing cost and storage

Timing uses `perf_counter`, one warm-up, and seven measured calls. The CSV reports medians and interquartile ranges, without confidence intervals. Representative selection medians are:

| Dataset | Adaptive selection (ms) | Uniform selection (ms) |
| --- | ---: | ---: |
| Intermittent | 1.918 | 0.005375 |
| Steady | 1.971 | 0.004708 |
| Drift | 1.998 | 0.002250 |
| LJ pulses | 1.966 | 0.004625 |

Adaptive selection takes about 2 ms while uniform selection takes approximately 0.005 ms near the target retention. Adaptive selection includes coordinate validation; uniform selection constructs indices without scanning coordinates. These are their actual implemented costs, not equal-work kernels. Selection timings exclude I/O, reconstruction, errors, plotting, and threshold-sweep tuning. Reconstruction is timed separately; LJ representative medians are 0.327 ms adaptive and 0.362 ms uniform. XYZ read times are single observations, not repeated throughput measurements. These timing values are the measured snapshot in the committed results; regeneration is expected to change execution times even when selected frames and reconstruction errors remain identical.

Adaptive exported byte reductions are 83.63%, 84.69%, 94.55%, and 84.36% for intermittent, steady, drift, and LJ respectively. Equal frame counts do not imply identical ASCII byte counts because coordinate strings vary. No renderer-FPS measurement or end-to-end speedup claim follows from these storage savings.

![Measured selection cost and exported storage reduction](../results/figures/cost_and_storage.png)

## Validation, limitations, and future work

The completed test suite contains 43 passing tests covering parsing, identity consistency, sampling budgets, time-aware interpolation, error formulas, CLI output, generators, and numerical integration. LJ forces agree with finite-difference potential gradients. An independent unthermostatted velocity-Verlet run uses 27 particles, seed 7, initial temperature 0.15, 500 steps, and timestep 0.001. Its maximum relative energy drift is `7.79769e-7`; timestep refinement further checks convergence. This validates force-energy consistency, not the physical realism of the driven demonstration.

Important limits remain: only one seed and small systems are evaluated; analytic controls are invented; the MD example is short and nonequilibrium. Timing repetitions quantify local execution variability, not uncertainty across physical trajectories. No confidence intervals or generalization estimates are supplied. XYZ import requires fixed identities and continuous coordinates; automatic periodic unwrapping is absent. Thresholds do not bound reconstruction error, and sparse samples cannot restore unresolved vibrations. Kinetic, structural, and event statistics may change even when positional RMSE is small.

Further work should evaluate multiple seeds and independently sourced MD trajectories, add a bounded interpolation-error selector, and measure structural observables alongside positional error. Streaming I/O, spatial acceleration of the toy force calculation, and instrumented viewer loading/playback would address scale and practical visualization cost.

## Conclusion

The repository delivers an implemented sampler, matched baseline, reproducible trajectories, recorded measurements, exported samples, and scientific figures. Its evidence shows useful accuracy gains for particular varying-motion cases at substantial frame reduction, alongside measurable overhead and explicit counterexamples. The result supports conditional use of adaptive temporal sampling and provides a reproducible basis for testing its next iteration.
