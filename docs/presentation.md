# One-minute repository walkthrough

Use the repository itself for the informal class presentation. Open the README before class; the following script takes approximately one minute at a normal speaking pace.

## Suggested script

"My project studies adaptive temporal sampling for molecular dynamics visualization. MD trajectories often contain redundant frames, so I ask whether we can store fewer frames while preserving important atomic motion.

I built a Python XYZ processing tool. It compares each configuration to the last retained frame using RMS and maximum atomic displacement, with a maximum gap between retained frames. It then compares reconstruction against uniform sampling with exactly the same frame count.

This plot shows more adaptive frames around motion bursts. On this analytic example, retaining 98 of 601 frames reduces data by about 84 percent and halves positional reconstruction error relative to uniform sampling. A small simulated Lennard-Jones example improves by about 13 percent. Steady motion is slightly worse, so the benefit is conditional.

The repository includes source, original data, animations, measured results, tests, and a single reproduction command. Future work would add interpolation-error control and production trajectories."

## What to show while speaking

| Time | README location | Point to make |
|---|---|---|
| 0–12 s | Title and workflow | Redundant frames motivate the project. |
| 12–30 s | Selection algorithm | RMS, maximum displacement, and a gap limit decide when to retain a frame. |
| 30–48 s | Selection/error plot and results table | Both methods have exactly equal frame budgets; show both improvements and the steady-motion limitation. |
| 48–60 s | Quick start and repository layout | The code, data, figures, and reproduction commands are available. |

The script describes the checked-in measurements, not promised future results. If presenting before running your own modified experiments, distinguish those modifications from the included run.
