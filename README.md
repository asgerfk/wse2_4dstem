# wse2_4dstem

Simulated 4D-STEM of twisted WSe₂ multilayers: MSc special course, DTU (autumn 2026).

Two blocks of 2H WSe₂ stacked with a small twist relax into a moiré pattern of domains. This
project asks whether 4D-STEM can measure that relaxation at the **buried** interface of a thick
stack, on a SiNₓ support. Everything is **simulated**. The pipeline builds the twisted
stack, relaxes it with LAMMPS, simulates 4D-STEM scans with [abTEM](https://abtem.readthedocs.io)
and fits the scans. It then compares the fit with the known relaxed structure.

## Main findings

1. **The in-plane relaxation fades within one or two layers of the interface.** For a parallel
   6+6 stack, the decay length is 1.4, 0.8 and 0.6 layers at 1°, 2° and 3°. A simple elastic
   model predicts the depth profile without fitting it.
2. **With separate diffraction disks (small convergence angle α), 4D-STEM can recover the
   relaxation at the buried interface**, even in 6+6 on 20 nm SiNₓ. On SiNₓ the error is still
   about half the signal at 200 kV, and thick stacks need a model in which the relaxation fades
   with depth.
3. **At 200 kV on SiNₓ, α ≈ 1 mrad works well.** At 10 mrad the disks overlap, so the
   disk-overlap method can't be used. Fitting averaged patterns to a template library still
   finds which stacking is where (97–98 % of clear windows), but it doesn't measure the relaxation.
4. **Specimen tilt matters for thick stacks**, but a small tilt and an unknown scan origin can be
   fitted.
5. **Side project:** the depth of the relaxation depends strongly on the bonding. In-plane, it
   fades within about one layer in graphite, over one or two layers in WSe₂, and over several
   bilayers in diamond.

All of this uses one force field. Its stacking energies are softer than RPA reference
calculations (see [Known caveats](#known-caveats)), so real WSe₂ could relax by a different amount. The 4D-STEM simulations use a
parallel interface. The real samples (layers lifted off one flake and twisted) are antiparallel.
The antiparallel stacks were relaxed but not scanned.

## Where to read more

| | |
|---|---|
| [`notebooks/project_overview.ipynb`](notebooks/project_overview.ipynb) | The full story with figures, checks and references (saved outputs, so it reads on GitHub) |
| [`notebooks/project_summary.ipynb`](notebooks/project_summary.ipynb) | A short version of the results |
| [`notebooks/project_figures.ipynb`](notebooks/project_figures.ipynb) | Every figure with a short caption |
| [`docs/overview.md`](docs/overview.md) | The detailed written record: every number, its source and its confidence |
| [`docs/data_contracts.md`](docs/data_contracts.md) | File formats passed between the steps |
| [`docs/hpc_setup.md`](docs/hpc_setup.md) | What runs where, the DTU HPC setup and the LAMMPS build |
| [`CLAUDE.md`](CLAUDE.md) | Conventions (units, basis, atom tags) and physics notes. The project was written with the help of Claude Code, which reads this file |

The simulation results themselves are too large for the repository. Every
result folder has a `run.json` with the full config and the git commit, so any run can be
repeated.

## Pipeline

| Step | Driver | What it does |
|---|---|---|
| 00 | `00_gpu_check.py` | CPU vs GPU agreement of abTEM scans on the cluster |
| 1a, 1b | `01a_convergence.py`, `01b_fourdstem_basic.py` | Multislice convergence; 4D-STEM of untwisted stacks |
| 2 | `02_forcefield_check.py` | Force field against RPA/DFT stacking energies and spacings |
| 2a | `02a_build_twisted.py`, `02a_build_untwisted.py` | Twisted N+N stack (`parallel`/`antiparallel` interface); untwisted reference |
| 2b | `02b_relax.py` | LAMMPS relaxation, optionally on a SiNₓ wall |
| 2c | `02c_groundtruth.py` | Ground-truth maps: spacing, local twist, stacking, displacement per layer |
| 3a, 3b | `03a_tilt_series.py`, `03b_tilt_rotated_check.py` | Tilt-series diffraction and a kinematic layer-count fit |
| 4a | `04a_fourdstem_moire.py` | 4D-STEM of a relaxed moiré cell, with SiNₓ and specimen tilt |
| 4b | `04b_bragg_interferometry.py` | Interface displacement from the overlap of the two blocks' disks |
| 4c | `04c_bragg_library.py` | Beam intensities against interlayer shift, for thick stacks |
| 4d | `04d_disk_maps.py` | Disk intensity maps without a fit |
| 5b, 5c, 5f | `05b_elastic_constants.py`, `05c_depth_comparison.py`, `05f_bending_rigidity.py` | Side project: relaxation depth in graphite, diamond and WSe₂, measured and predicted |
| 6a, 6b | `06a_pacbed_library.py`, `06b_stacking_map.py` | 10 mrad: PACBED template library and stacking maps |
| – | `submit.py` | Render (and optionally submit) an LSF job for any driver |
| – | `plot_*.py` | Figures from stored results; `emd_to_tiff.py` converts Velox `.emd` images |

Every driver runs the same way:

```bash
python scripts/<driver>.py <config.yaml> [--set key.sub=value ...] [--site NAME] [--name NAME] [--dry-run]
```

`--dry-run` prints the resolved config and the run directory without computing anything.
Each run writes to `<data_root>/<task>/<name>_<timestamp>/` with a `run.json` (resolved config,
git commit, package versions, site, seed).

## Layout

| Path | Contents |
|---|---|
| `src/wse2_4dstem/` | The library: structures, relaxation, simulation, analysis, run bookkeeping |
| `scripts/` | Thin drivers, one per step; all parameters come from a YAML config |
| `configs/` | Run configs, plus registries: `materials/`, `forcefields/`, `sites/`, `production/` |
| `submission/` | LSF job templates and the shell scripts that ran whole series on the cluster |
| `tests/` | pytest suite |
| `notebooks/` | The overview, summary and figure notebooks |

## Install

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

The install must be editable (`-e`): the package finds `configs/` relative to the repository.
abTEM is pinned to 1.0.9. LAMMPS (steps 2, 2b, 5b, 5f) is not a pip dependency. It needs the
MANYBODY, INTERLAYER and MOLECULE packages. Set its command in `configs/sites/<site>.yaml`
(`lammps_cmd`). See [docs/hpc_setup.md](docs/hpc_setup.md#building-lammps).

## Configs

- A config may start with `extends: <other.yaml>`; the base is loaded first and this file
  overrides only what it lists. Paths are relative to `configs/`.
- Every config maps onto a dataclass. Unknown keys raise an error, so typos fail loudly.
- The compute site (`configs/sites/*.yaml`: data location, threads, LAMMPS command, LSF
  settings) is chosen with `--site` or the `WSE2_4DSTEM_SITE` environment variable (default
  `laptop`).

## Tests

```bash
pytest -m "not lammps and not gpu and not slow"   # quick: 359 tests, ~3 min
pytest -m "not lammps and not gpu"                # full laptop suite
```

The full laptop suite last passed on 2026-12-06: 385 passed, 1 skipped, 42 min on a 2-core
laptop. The tests check the physics against independent results where possible: analytic
limits, known inputs recovered, and two methods agreeing (for example PRISM against multislice).

## Known caveats

- **The force field's stacking energies are softer than RPA.** `swmod_ilp_wse2` reproduces the
  monolayer lattice constant (3.289 Å vs 3.282 Å experiment) but puts the 2H interlayer
  distance at 6.68 Å (experiment 6.49 Å) and its stacking-energy differences at roughly
  45–70 % of RPA. The amount of relaxation in real WSe₂ could differ.
- **Tilt implementation matters.** `tilt.mode: shear_atoms` (default) shears the structure and
  doesn't depend on the slicing. With abTEM's tilted propagator (`beam`), a monolayer's {0,2}
  intensity at 12° came out between 0.04 and 1.09 of its zero-tilt value, depending only on the slicing.
- **The kinematic layer-count fit breaks down early for WSe₂** (it misses 5 layers at 80 kV);
  read its residual before trusting a count.
- **SiNₓ is a model**: randomly placed, unbonded Si and N atoms for diffraction, and a smooth
  wall for the relaxation.

## License

MIT, see [LICENSE](LICENSE). The force-field parameter files in `configs/forcefields/params/`
come from LAMMPS and keep the LAMMPS license (GPL-2.0).
