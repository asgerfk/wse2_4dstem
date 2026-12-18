# Notebooks

| Notebook | What it is |
|---|---|
| `project_overview.ipynb` | The full project overview: methods, results, checks and references. Saved with its outputs, so the figures show on GitHub. |
| `project_summary.ipynb` | A short version of the results, for the supervisor and the group. Saved without outputs. |
| `project_figures.ipynb` | Every figure and result table of the overview, with short captions. Saved without outputs. |

The notebooks only read and plot stored results (no new simulations or fits). Those results are
not in the repository, so running a notebook needs the run folders it lists. Run copies go in
the gitignored `results/` folder.

For new work: anything reused twice moves into `src/wse2_4dstem/`, and anything that produces a
result becomes a driver in `scripts/` with a config, so it can be rerun and traced through `run.json`.
