# Notebooks

For exploration and quick looks at results only. Anything reused twice moves into
`src/wse2_4dstem/`, and anything that produces a result for the report becomes a driver in
`scripts/` with a config — so it can be rerun and traced through `run.json`.

**Exception:** `project_overview.ipynb` makes the figures for the project overview. It only reads and
plots stored results (no new simulations or fits) and lists every source by its full name. It is kept
without outputs; run copies go in the gitignored `results/` folder.
