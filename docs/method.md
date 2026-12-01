# Method and experimental protocol

## Problem and scope

An MD trajectory contains atomic coordinates at many recorded times. Sending every recorded frame to a visualization workflow can require substantial storage and data transfer, even when adjacent configurations are visually similar. This project studies a simple question: **can a displacement-based selection rule retain fewer frames while preserving the spatial paths represented by a trajectory?**

This is a **Programming** project: the deliverable is executable trajectory processing, visualization, and evaluation software. The hypothesis is tested with generated data and measured comparisons. It is not a research proposal or a claim that adaptive selection always improves accuracy.

The input is a finite trajectory of $T$ frames and $N$ atoms, with coordinates $\mathbf{x}_{t,i}\in\mathbb{R}^3$ and strictly increasing recorded times $\tau_t$. Atom identity and ordering must stay fixed. The task selects an increasing set of indices $S$, of size $K$, including the first and last frame. A later visualization can interpolate between these retained coordinates at the original physical times.

The current implementation loads the complete trajectory into memory. Selection reduces the exported trajectory; it does not reduce the cost of generating the original MD simulation or the memory already required to read it.

## Displacement measurements

For a candidate frame $t$ and a reference frame $a$, define the Euclidean displacement of atom $i$ as

$$
d_{t,i}^{(a)} = \left\|\mathbf{x}_{t,i}-\mathbf{x}_{a,i}\right\|_2.
$$

The RMS atomic displacement and maximum atomic displacement are

$$
D_{\mathrm{RMS}}(t,a)=\sqrt{\frac{1}{N}\sum_{i=1}^{N}\left(d_{t,i}^{(a)}\right)^2},
\qquad
D_{\max}(t,a)=\max_i d_{t,i}^{(a)}.
$$

These quantities have the same length units as the coordinates. The RMS divides by the number of atoms, not by the number of Cartesian components. This differs by a factor of $\sqrt{3}$ from a per-coordinate RMS convention.

The diagnostic `displacement_metrics` function uses the immediately preceding frame as its reference and returns length-$T$ RMS and maximum arrays, with zero at frame 0. **The selector instead uses the last retained frame as its reference.** That distinction lets small consecutive motions accumulate until they become large enough to trigger retention.

## Adaptive frame selection

Let $a$ be the last retained index. A candidate $t>a$ is retained if any of these conditions holds:

$$
D_{\mathrm{RMS}}(t,a)\geq\theta_{\mathrm{RMS}}
\quad\text{or}\quad
D_{\max}(t,a)\geq\theta_{\max}
\quad\text{or}\quad
t-a\geq G.
$$

The maximum-atom gate protects a localized motion that an average over all atoms might dilute. The maximum-gap gate prevents arbitrarily long intervals with no retained frame. Both optional gates can be disabled through the Python API. The benchmark enables them with $\theta_{\max}=2.5\theta_{\mathrm{RMS}}$ and $G=80$ original frame intervals. The endpoint is appended if the final candidate did not otherwise trigger a gate.

```text
retained = [0]
anchor = 0
for candidate in 1, ..., T - 1:
    measure displacements from positions[anchor]
    if RMS gate OR maximum-atom gate OR maximum-gap gate:
        retained.append(candidate)
        anchor = candidate
append T - 1 if it is not already retained
```

The selector retains the first observed frame that crosses a threshold. It does not revise the preceding interval, insert a frame just before the crossing, or optimize an interpolation-error objective. A threshold therefore controls a **selection heuristic**, not a guaranteed reconstruction error. See [limitations](limitations.md) for concrete counterexamples.

No rigid-body alignment, center-of-mass subtraction, atom reassignment, or periodic unwrapping occurs in the selector. Translation and rotation are counted as motion. For periodic simulations, the input coordinates must already follow continuous, unwrapped atomic paths.

## Uniform baseline at exactly the same budget

For each adaptive result with $K$ retained frames, the uniform baseline retains exactly $K$ frames using

$$
s_j=\left\lfloor\frac{j(T-1)}{K-1}\right\rfloor,
\qquad j=0,\ldots,K-1.
$$

For $2\leq K\leq T$, these indices are unique, include both endpoints, and have gaps that differ by at most one frame interval. A single-frame input is handled separately with $K=1$.

Uniform spacing here means **uniform in frame index**. All benchmark inputs have constant recorded time intervals, so this is also approximately uniform in physical time. An imported trajectory with irregular timestamps would require a separately defined time-spaced baseline to answer that different question. The reconstruction code still uses actual timestamps correctly for either selection.

## Reconstruction and error definitions

For an original time between consecutive retained indices $a$ and $b$, interpolation uses

$$
\alpha_t=\frac{\tau_t-\tau_a}{\tau_b-\tau_a},
\qquad
\widehat{\mathbf{x}}_{t,i}=(1-\alpha_t)\mathbf{x}_{a,i}+\alpha_t\mathbf{x}_{b,i}.
$$

Only retained coordinates contribute to the interpolation. Original discarded coordinates are used afterward as the evaluation reference, never as interpolation inputs. Retained frames are copied back exactly to avoid endpoint rounding differences.

Let $e_{t,i}=\|\mathbf{x}_{t,i}-\widehat{\mathbf{x}}_{t,i}\|_2$. The reported reconstruction RMSE is

$$
\mathrm{RMSE}=\sqrt{\frac{1}{TN}\sum_{t=0}^{T-1}\sum_{i=1}^{N}e_{t,i}^2}.
$$

The maximum error is $\max_{t,i}e_{t,i}$. The 95th-percentile error is the NumPy 95th percentile of the flattened $TN$ individual Euclidean errors. The per-frame curve uses $\sqrt{N^{-1}\sum_i e_{t,i}^2}$. All original frames and atoms are included, including retained frames whose errors are zero. This convention is shared by both methods at the same $K$. Errors are coordinate-space distances, with no mass weighting or structural alignment.

The analytic controls use arbitrary length units. The `lj_pulse` dataset uses reduced Lennard-Jones length $\sigma$. Values from different datasets should not be treated as measurements of the same material or directly averaged into a physical aggregate score.

## Reduction measures

Frame retention and reduction are

$$
\text{retention}=K/T,
\qquad
\text{frame reduction}=1-K/T.
$$

The corresponding frame-count compression factor is $T/K$. For the representative exported XYZ files, the measured byte reduction is

$$
\text{byte reduction}=1-\frac{\text{selected XYZ file bytes}}{\text{source XYZ file bytes}}.
$$

Byte reduction is measured from the files rather than assumed equal to frame reduction: comment metadata, coordinate formatting, and text lengths contribute to file size. This is frame deletion with interpolation metadata, not a new lossless coordinate compression codec. A smaller export alone does not demonstrate a faster renderer.

## Benchmark design

The settings are committed in [`configs/benchmark.json`](../configs/benchmark.json). The default experiment contains 601 recorded frames per dataset, 24 atoms in each analytic control, and 27 atoms in the Lennard-Jones example, with a fixed seed of 7.

| Dataset | Purpose | Interpretation |
|---|---|---|
| `intermittent` | Smooth analytic oscillations concentrated in two motion windows | Tests whether a changing allocation of frames can help when motion is localized in time |
| `steady` | Continuous analytic oscillations | A control without long quiet intervals |
| `drift` | Analytic constant-velocity translation | Linear interpolation is already exact up to floating-point rounding |
| `lj_pulse` | Force-shifted Lennard-Jones particles with a Langevin thermostat and two heating windows | A small, driven MD demonstration with an initial relaxation, not an equilibrated material model |

The benchmark sweeps RMS thresholds `0.015, 0.025, 0.04, 0.065, 0.1, 0.16, 0.25, 0.4`, with the maximum and gap settings above. Every threshold produces an adaptive selection and its own exact-count uniform comparison. Every pair is recorded, including unfavorable adaptive outcomes. Threshold values are interpreted in the units of each individual dataset.

There is no binary search for a target $K$. The greedy reference changes when a frame is retained, so increasing a threshold does not establish a general monotonic-count guarantee. The displayed representative is chosen by a predeclared rule: select the swept threshold whose retention is closest to 15%, breaking ties by the smaller threshold. This choice does not inspect reconstruction error or which method wins. It need not reach exactly 15%, and each dataset may have a different $K$.

Selection timings use `perf_counter`, one warm-up, and seven timed calls by default. The median and interquartile range are recorded. Selection timing includes input validation but excludes XYZ reading, interpolation, error evaluation, plotting, and the cost of the complete threshold sweep. Reconstruction is timed separately. XYZ read times are single observations, not robust timing estimates. The machine and settings are saved in [`results/environment.json`](../results/environment.json).

The small resident-array measurements are processing microbenchmarks. They do not measure visualization frames per second, large-file throughput, simulation runtime savings, or an end-to-end speedup after threshold tuning.

## Complexity and implementation boundaries

The adaptive selection loop performs $O(TN)$ work, uses $O(N)$ temporary coordinate work, and stores $O(K)$ retained indices. The displacement rule itself could be implemented while streaming one frame at a time, with a retained anchor and the final frame buffered. **The current software is an offline, in-memory implementation**, not that streaming implementation.

The full position array requires $O(TN)$ memory. Finite-value input validation additionally creates an $O(TN)$ boolean temporary. XYZ parsing also constructs Python text and coordinate containers before the final NumPy array. Uniform index generation uses $O(K)$ work and output memory, without inspecting coordinates. Reconstruction allocates another $O(TN)$ coordinate array and performs $O(TN)$ interpolation work; error calculation creates additional arrays of that scale. Sweeping $M$ thresholds repeats the processing for $M$ adaptive/uniform pairs rather than representing one production pass.

The deliberately small atom counts keep the complete demonstration reproducible. They do not establish scalability to production molecular simulations. The full interpretation and failure cases are documented in [limitations](limitations.md).
