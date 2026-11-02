# wse2_4dstem

Simulation (and later analysis) of 4D-STEM on twisted WSe₂ multilayers — MSc special course, DTU.

> **Status: implemented and tested, except the LAMMPS path.** Structure building, 4D-STEM,
> the tilt series and the ground-truth fields all run (`pytest` covers them). Relaxation
> (2b) and the force-field check are written but have never been executed: they need a
> LAMMPS build and the force-field parameter files, which are not in the repository yet.
> `CLAUDE.md` has the conventions and the physics notes.

## Tasks

| Step | Driver | What it does |
|---|---|---|
| 1a | `scripts/01a_convergence.py` | Converge multislice parameters (sampling, slicing, frozen phonons) for WSe₂ → `configs/production/` |
| 1b | `scripts/01b_fourdstem_basic.py` | 4D-STEM of single-orientation WSe₂ (monolayer, 2H stacks), small and large α |
| 2a | `scripts/02a_build_twisted.py` | Twisted stack: N_bottom + N_top layers, twist θ, `parallel`/`antiparallel` interface |
| 2  | `scripts/02_forcefield_check.py` | Force-field validation: lattice constant, interlayer distance per stacking vs DFT |
| 2b | `scripts/02b_relax.py` | Relax a twisted stack with LAMMPS (HPC) |
| 2c | `scripts/02c_groundtruth.py` | Ground-truth maps: interlayer spacing, local twist, dilation, stacking |
| 3a | `scripts/03a_tilt_series.py` | Tilt-series diffraction + kinematic layer-count fit (port of the BSc hBN pipeline) |
| 3b | `scripts/03b_tilt_rotated_check.py` | Beam-tilt approximation vs a rotated flake |
| –  | `scripts/submit.py` | Render (and optionally submit) an LSF job for any driver on the DTU HPC |

Every driver runs the same way:

```bash
python scripts/<driver>.py <config.yaml> [--set key.sub=value ...] [--site NAME] [--name NAME] [--dry-run]
```

`--dry-run` prints the resolved config and the run directory without computing or writing anything.

## Layout

| Path | Contents |
|---|---|
| `src/wse2_4dstem/` | The library: structures, relaxation, simulation, tilt analysis, run bookkeeping |
| `scripts/` | Thin drivers, one per task step; all parameters come from a YAML config |
| `configs/` | Run configs, plus registries: `materials/`, `forcefields/`, `sites/`, `production/` |
| `submission/templates/` | LSF job templates for the DTU HPC |
| `docs/data_contracts.md` | File formats passed between steps (structure, simulation output, ground truth) |
| `tests/` | pytest suite |
| `notebooks/` | Exploration only — anything reusable moves into `src/` |
| `Articles/`, `Scans/`, `data/` | Papers, experimental data and outputs — **not tracked** by git |

## Install

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

The install must be editable (`-e`): the package finds `configs/` relative to the repository.
LAMMPS (step 2b) is not a pip dependency — on the HPC use the cluster module (TODO: confirm
name and packages) or the conda-forge build.

## Configs

- A config may start with `extends: <other.yaml>`; the base is loaded first and this file
  overrides only what it lists. Paths are relative to `configs/`.
- Every config maps onto a dataclass. Unknown keys raise an error, so typos fail loudly.
- The compute site (`configs/sites/*.yaml`: data location, threads, LSF settings) is chosen with
  `--site` or the `WSE2_4DSTEM_SITE` environment variable (default `laptop`).

## Data

Each run writes to `<data_root>/<task>/<name>_<timestamp>/` together with a `run.json`
(resolved config, git commit, package versions, site, seed). `data_root` is set per site;
on the laptop it is `data/` in this folder.

## Where to run what

Measured on the laptop (2-core i7-7600U, 16 GB, no CUDA) unless marked as an estimate.

| Task | Cost | Run it on |
|---|---|---|
| Test suite | 17 s | laptop |
| 2a build twisted stack (1°, up to 8+8 layers, 160k atoms) | < 1 s | laptop |
| 2c ground-truth maps (same structure) | ~20 s | laptop |
| 3a tilt series, production config (7 layer counts × 45 tilts) | ~25 min | laptop |
| 1b 4D-STEM, large α, production config (~500 positions) | ~20 min (estimate) | laptop |
| 1b 4D-STEM, small α (PRISM), sampling 0.1 Å | 2.1 GB S-matrix, ~6 min | laptop |
| 1b 4D-STEM, small α (PRISM), sampling 0.05 Å | **8.5 GB S-matrix** | workstation / HPC |
| 3b rotated-flake check | big cell, many slices | workstation / HPC |
| 2b LAMMPS relaxation | needs LAMMPS | HPC |
| 4D-STEM of a twisted moiré cell | ~19 × 33 nm cell per probe position | HPC (GPU node) |
| Parameter sweeps (many configs) | one job each | HPC |

The laptop is genuinely useful here: everything except the small-α production scans, the
relaxation and moiré-cell 4D-STEM fits in 16 GB and finishes inside half an hour.

### Setting up the HPC

```bash
module load python3/3.11.9
python -m venv $HOME/wse2_venv_311
source $HOME/wse2_venv_311/bin/activate
pip install -e .
```

Then fill in `configs/sites/dtu_hpc.yaml`: `data_root` (a scratch directory, not `$HOME`),
`lammps_cmd`, and `queue_gpu` if you want GPU jobs. Never run the heavy drivers on a login
node — render a job script and submit it:

```bash
python scripts/submit.py scripts/03a_tilt_series.py tilt/wse2_80kV.yaml --cores 8 --submit
```

`--site` (or `WSE2_4DSTEM_SITE`) picks the site; `submit.py` passes it into the job for you.
GPU nodes additionally need CuPy in the venv — without it the run warns and uses the CPU.

## Tests

```bash
pytest -m "not lammps and not gpu"
```

81 tests, ~16 s on the laptop. Drop `-m ...` once LAMMPS is available. The suite checks the
physics, not just the plumbing: 2H stacking geometry, commensurate angles and atom counts,
the measured twist and interface type of built structures, the kinematic model against the
analytic N-slit limit, layer-count and tilt-offset recovery, PRISM against multislice, and
recovery of a known rotation and layer spacing by the ground-truth fields.

## Known caveats

- **Tilt implementation matters.** `tilt.mode: shear_atoms` (default) shears the structure and
  is independent of slicing. `beam` uses abTEM's tilted propagator, whose in-slice projection
  error made a monolayer's {0,2} intensity at 12° vary between 0.04 and 1.09 of its zero-tilt
  value depending only on the slicing. Use `beam` only with thin uniform slices.
- **The kinematic layer-count fit breaks down early for WSe₂.** Against multislice data at
  80 kV it recovers 1, 2 and 3 layers but misses 5, with the residual growing from 0.09 to
  0.43. That residual is the intended breakdown indicator — read it before trusting a count.
- **The fitted tilt offset absorbs model error**, not just the specimen's real tilt zero:
  multislice data with no offset at all fits to −1 to −2°.
