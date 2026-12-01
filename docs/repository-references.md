# Repository structure references

The public repositories below were selected from the class-project links in the supplied screenshot. Their GitHub file listings and README pages were inspected to understand how classmates present programming projects. They informed organization and presentation only; this project does not reuse their source code, datasets, prose, or figures.

| Repository inspected | Observed organization and presentation | Pattern used here |
| --- | --- | --- |
| [Jingzhen-Wang/hmd-cuda-graph](https://github.com/Jingzhen-Wang/hmd-cuda-graph) | Separates `src`, `include`, and `benchmarks`; explains the motivation, architecture, build commands, repository layout, and implementation status. | Keep the executable implementation separate from experiment outputs, and explain both the algorithm and how to run it. |
| [Richard080481/scalable-neural-textures](https://github.com/Richard080481/scalable-neural-textures) | Uses `configs`, `docs`, `scripts`, `src`, `tests`, and `results`; its README combines a short introduction, figures, measured comparisons, reproduction commands, a repository map, and limitations. Raw metrics and plotting commands are linked. | Introduce the project in the README, embed generated figures, preserve machine-readable measurements, and document reproducible experiments and their limits. |
| [MerlynGeorge/kuramoto-brain-states](https://github.com/MerlynGeorge/kuramoto-brain-states) | Groups related simulation programs and their data; explains the scientific question, methods, animations, measured results, execution commands, validation, and scope. | Present visual evidence together with numerical evaluation and clearly distinguish model demonstrations from claims about real systems. |

These observations describe the pages available during preparation, not a complete audit of those projects. GitHub contents can change. Other screenshot links were not needed once these three examples provided sufficient structure references; no claims about their contents are made here.

The scientific method, Python implementation, trajectory generators, experiment design, and visualizations in this repository are developed for **Adaptive Temporal Sampling for Efficient Molecular Dynamics Visualization**. The class repositories above are presentation references, not scientific evidence that adaptive sampling outperforms uniform sampling. Any performance claim in this project must be supported by its own recorded experiments.
