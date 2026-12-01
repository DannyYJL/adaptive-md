# Limitations and interpretation

## What the method preserves

The project evaluates the geometry of atomic paths at the original recorded times. Retained coordinates are exact copies of selected input frames, and discarded coordinates are approximated by straight-line interpolation between those frames. The reported error is a positional approximation error relative to the recorded input, not a physical simulation error.

This makes the output useful for studying storage reduction and spatial visualization. It does **not** establish preservation of forces, velocities, accelerations, energies, vibrational spectra, temperature, transport coefficients, transition rates, or equilibrium statistics. A visually plausible interpolation can alter these quantities substantially. The selected files do not contain the complete state required to restart an MD simulation, and interpolated coordinates should not be used as a validated MD restart state.

The original recording itself is a temporal sample. Any event that occurs entirely between original recorded frames is absent from the reference and cannot be discovered by this project.

## A displacement threshold is not an error bound

The selector compares each candidate configuration with the last retained configuration. It does not estimate the maximum distance from a later interpolation segment. Retaining the first threshold-crossing frame does not bound errors in the preceding interval, and keeping the final endpoint can create an interval with different geometry from those that triggered retention.

A returning excursion demonstrates the problem. Consider one atom at positions `0.00, 0.04, 0.00` along one axis, with RMS threshold `0.10`, maximum threshold `0.25`, and maximum gap greater than two intervals. Only the endpoints are retained. Their linear reconstruction is zero at every time, so the middle error is `0.04` despite a motion that returns to the anchor. A similar excursion below a chosen threshold can be missed regardless of how many small consecutive changes produced it. The gap gate limits the interval length, but it does not transform this rule into a reconstruction-error guarantee.

The maximum-atom gate helps when only a few atoms move, because averaging their motion over many atoms can make the RMS small. It still uses displacement from the anchor, so it cannot guarantee that every local excursion, collision, or structural transition is resolved. A change in bonding or an important collective coordinate may require a domain-specific selection criterion even when coordinate displacements are small.

## Motion intensity does not determine interpolation difficulty

Constant-velocity translation is a useful counterexample. Two endpoint frames reconstruct the entire translation exactly in exact arithmetic, however far the atoms travel. A displacement threshold may retain many frames along this path because distance accumulates. Those additional frames spend storage without improving an already exact linear representation. At a matched budget, both adaptive and uniform interpolation have effectively zero error on the drift control; tiny floating-point differences do not imply a meaningful winner.

Conversely, a short, sharply curved path can require many frames even when its displacement from the last anchor is small. Oscillation frequency, curvature, localization across atoms, and the timing of reversals matter. Varying levels of motion therefore motivate the experiment but do not assure an adaptive advantage. The full threshold sweep and controls should be inspected rather than treating one favorable picture as a general result.

Thresholds are dimensional parameters. A value suited to reduced Lennard-Jones coordinates cannot be transferred unchanged to an angstrom-scale protein trajectory or a different displacement convention without considering its meaning. The benchmark does not learn a transferable threshold or claim an optimum.

## Coordinates and atom identity must be suitable

The input must contain the same atoms in the same order in every frame. The XYZ reader verifies count and the ordered list of symbol tokens. It cannot detect a permutation of two atoms with the same symbol. A same-element swap can therefore pass format validation while corrupting both displacement calculations and interpolation. The data producer must guarantee stable atom identity.

Plain XYZ does not provide a reliable periodic cell or topology. The parser rejects extended XYZ cell/property declarations and extra per-atom columns rather than silently interpreting their meaning. It also does not infer bonds, unwrap periodic coordinates, or align molecular structures.

Periodic trajectories must be unwrapped before processing. Otherwise, an atom crossing a box face may appear to jump by nearly a box length, causing false retention and an interpolation path through the box interior. The bundled Lennard-Jones generator uses minimum-image pair forces while saving continuously unwrapped positions. The force calculation's periodic convention should not be confused with the coordinate convention required by the sampling algorithm.

No rigid-body alignment or removal of center-of-mass motion is applied. Rotation and translation contribute to the displacement and error metrics. This is appropriate for the displayed laboratory-frame paths, but a structural comparison after optimal molecular alignment would be a different experiment. Minimum-image RMSD, mass-weighted RMSD, bond-aware metrics, and atom matching are not implemented.

Time metadata must also be understood. The reader preserves explicit `time=` values or, when all frames lack them, assigns times from the supplied constant `dt`. These inferred times are a convention, not recovered physical metadata. Coordinate `units=` labels are preserved but do not perform unit conversion. Imported data need a separately established time-unit convention.

## Frame gaps and uniform sampling use indices

The maximum gap is measured in original frame intervals. With `max_gap=80`, a new frame is forced when the current index is 80 intervals beyond the anchor. The physical duration of that interval depends on the timestamps. It is constant in the benchmark because each dataset has a constant output interval, but it can vary greatly in an imported irregular-time trajectory.

The uniform baseline is also spaced by index. Its retained gaps differ by at most one frame interval, and it uses exactly the adaptive count. On irregular timestamps, index-spaced and time-spaced uniform sampling answer different questions. Reconstruction uses actual elapsed times in both cases, but that does not make the baseline itself time-spaced.

Both endpoints are always retained. Consequently, multi-frame inputs require at least two retained frames. The maximum-gap gate creates a further floor on achievable retention. The heuristic cannot promise an arbitrary storage budget, and retained counts need not change monotonically as thresholds change: different early selections change all subsequent anchor comparisons.

## Data are small and deliberately controlled

The analytic controls are constructed motion examples, not trajectories obtained by solving a molecular force model. They expose differences between quiet periods, continuous oscillation, and constant translation. Their atom symbols are display labels, and their length units are arbitrary.

The Lennard-Jones dataset is a small, finite example with all 27 particles recorded. It uses a simple initial lattice, a finite integration timestep, a periodic box, a force-shifted cutoff, and a Langevin thermostat with two externally imposed heating windows. Its initial relaxation is included; the example is not an equilibrated material model. Thermostat heating and cooling exchange energy with the system, so total-energy conservation is not expected in this driven demonstration. A separate conservative integration check evaluates the force/energy implementation, not the physical validity of the heating schedule.

The `Ar` token is an XYZ visualization label for a reduced-unit Lennard-Jones particle. It does not make the trajectory a calibrated simulation of argon. These examples do not represent a protein, a chemical reaction, a material with validated parameters, or a production MD workload. A fixed seed supports reproducibility but does not replace multiple independent trajectories, uncertainty analysis, or external real-world data.

## Reduction, processing time, and visualization performance differ

The exported frame count and file-byte reduction are measured directly. They establish that fewer coordinates are stored in the selected XYZ files. They do not establish a proportional reduction in memory for a downstream viewer or a proportional improvement in rendering speed.

The current reader loads all original frames, the sampler validates the full coordinate array, and evaluation allocates complete reconstructed trajectories. This implementation therefore does not solve out-of-core processing. A streaming implementation is possible for the selection rule, but it is not provided here.

Adaptive selection inspects coordinates; uniform index generation does not. Adaptive processing is therefore expected to cost more than simply constructing uniform indices. The timing comparison measures that overhead honestly. Reported selection timings exclude the threshold sweep as a whole, data generation, XYZ I/O, reconstruction, error calculation, and plotting; reconstruction is timed separately. A deployment must account for all relevant stages, including reading and threshold choice, before claiming an end-to-end saving.

The small microbenchmarks include Python overhead and vary with the machine and background load. Medians and interquartile ranges describe repeated calls in the recorded environment; they are not cross-platform performance guarantees. No interactive-viewer FPS benchmark or production-scale throughput benchmark is included.

The animation and static figures are explanatory displays. An animation may show fewer playback frames than the source for compactness, and a spatial projection can hide motion along its viewing direction. Quantitative error tables and curves are computed from the full three-dimensional recorded arrays, not estimated from the rendered images. Temporal interpolation should preserve actual timestamp spacing; playing every retained frame for equal duration would distort the apparent speed of an adaptive sequence.

## How to read a favorable result

A lower adaptive RMSE at an exactly matched retained count supports a narrow conclusion: for that recorded trajectory, those thresholds, and linear interpolation, this selection produced a better average positional approximation than index-uniform selection. A lower average does not guarantee a lower maximum error or preservation of a scientifically important event. The maximum and percentile errors should be considered as well.

The representative threshold is selected by closeness to a predeclared 15% retention target, not by choosing the largest observed improvement. The full sweep remains available so sensitivity and unfavorable outcomes are visible. Results on the included demonstrations are evidence about these examples, rather than proof that the method generalizes to arbitrary MD trajectories.

Useful extensions would include real trajectories with documented provenance, cell-aware unwrapping, an interpolation-error criterion, event-specific observables, a time-duration gap gate, streamed I/O, and end-to-end viewer measurements. Each extension changes the experiment and requires its own validation.
