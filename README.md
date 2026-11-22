# wse2_4dstem

Simulation (and later analysis) of 4D-STEM on twisted WSe₂ multilayers — MSc special course, DTU.

> **Status:** structure building, 4D-STEM, the tilt series and the ground-truth fields all run
> (`pytest` covers them). The force-field check (02) has run on the DTU HPC with the default
> force field (`swmod_ilp_wse2`: sw/mod + ilp/tmd) and is compared against RPA/DFT reference
> data. Relaxation (2b) and ground truth (2c) have run on the HPC for a reconstruction series
> (`submission/reconstruction_series.sh`: 1+1 at 0.5–3°, N+N at 1° for N ≤ 6, both interfaces).
> Relaxation can also free the in-plane cell (`protocol.fix_inplane_cell: false`) and put the
> flake on a SiNₓ membrane (`relax/substrate.yaml`, a calibrated 9-3 wall); both have run on
> the HPC (2026-11-16, 1+1 at 0.5° and 1°). GPU jobs run on the DTU A100s (`00_gpu_check.py` passed
> 2026-11-21). The exploratory moiré 4D-STEM runs (parallel 1+1 and 6+6 at 2° and 3°,
> relaxed on the substrate, 20 nm SiNₓ on either side and membrane-free references, α = 1–2 mrad;
> `submission/moire_4dstem_series.sh` relax → scan → analyse) have run, and Bragg
> interferometry (4b) recovers the 1+1 reconstruction but not yet the 6+6 one; the library
> model (4c) for the thick stacks is implemented but has not run on the HPC yet. `CLAUDE.md` has
> the conventions and the physics notes.

## Tasks

| Step | Driver | What it does |
|---|---|---|
| 00 | `scripts/00_gpu_check.py` | CuPy on a GPU node; CPU vs GPU agreement of abTEM 4D-STEM scans and their wall times |
| 1a | `scripts/01a_convergence.py` | Converge multislice parameters (sampling, slicing, frozen phonons) for WSe₂ → `configs/production/` |
| 1b | `scripts/01b_fourdstem_basic.py` | 4D-STEM of single-orientation WSe₂ (monolayer, 2H stacks), small and large α |
| 2a | `scripts/02a_build_twisted.py` | Twisted stack: N_bottom + N_top layers, twist θ, `parallel`/`antiparallel` interface |
| 2  | `scripts/02_forcefield_check.py` | Force-field validation: lattice constant; interlayer distance, stacking energy and binding energy per stacking vs RPA (spread over DFT-D2, vdW-DF, PBEsol; He et al., PRB 89, 075409) |
| 2b | `scripts/02b_relax.py` | Relax a twisted stack with LAMMPS (HPC); records the in-plane stress; optional free cell and substrate wall |
| 2c | `scripts/02c_groundtruth.py` | Ground-truth maps: interlayer spacing, local twist, dilation, stacking |
| 3a | `scripts/03a_tilt_series.py` | Tilt-series diffraction + kinematic layer-count fit (port of the BSc hBN pipeline) |
| 3b | `scripts/03b_tilt_rotated_check.py` | Beam-tilt approximation vs a rotated flake |
| 4a | `scripts/04a_fourdstem_moire.py` | 4D-STEM of a relaxed moiré cell (exact orthogonal cell, optional amorphous SiNₓ membrane, size guard) |
| 4b | `scripts/04b_bragg_interferometry.py` | Bragg interferometry: local interlayer displacement at the twisted interface from the overlapping-disk intensities, compared with U from the 2c displacement fields (interface layers and block means) |
| 4c | `scripts/04c_bragg_library.py` | Library of Bragg-beam intensities vs interlayer shift for the stack of a 4a run (untwisted, top block shifted), for 4b's model `library` on thick stacks (series: `library` step, then `MODEL=library` analyse) |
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
| `Articles/`, `Scans/`, `data/`, `figures/`, `results/` | Papers, experimental data and outputs — **not tracked** by git (only `Scans/index.xlsx` is) |

## Install

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

The install must be editable (`-e`): the package finds `configs/` relative to the repository.
LAMMPS (steps 2 and 2b) is not a pip dependency. It needs the MANYBODY, INTERLAYER and
MOLECULE packages (`sw/mod`, `ilp/tmd`, `atom_style full`). None of the DTU HPC modules has
INTERLAYER, so the HPC uses a private build — see [Building LAMMPS](#building-lammps). The
driver checks `lmp -h` before the first job and names any missing package.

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
| 2 force-field check | many LAMMPS single points | HPC (8 cores) |
| 2b LAMMPS relaxation | needs LAMMPS | HPC |
| 4D-STEM of a twisted moiré cell | ~19 × 33 nm cell per probe position | HPC (GPU node) |
| Parameter sweeps (many configs) | one job each | HPC |

The laptop is genuinely useful here: everything except the small-α production scans, the
relaxation and moiré-cell 4D-STEM fits in 16 GB and finishes inside half an hour.

### Setting up the HPC

The code is synced with git (private repo `asgerfk/wse2_4dstem`): commit and push locally,
`git pull` on the cluster. The install is editable, so a pull is enough; only dependency
changes in `pyproject.toml` need `pip install -e ".[dev]"` again. `data/`, `logs/`,
`results/` and `myenv/` are ignored.

First-time setup on a node (a login node works; the checkout is in `~/projects/wse2_4dstem`):

```bash
module purge
unset PYTHONHOME PYTHONPATH       # a stale PYTHONHOME makes `python -m venv` fail with "No module named 'encodings'"
module load python3/3.11.9
cd ~/projects/wse2_4dstem
python3 -m venv myenv && source myenv/bin/activate
pip install -e ".[dev]"
```

Pulling asks for a GitHub username and a fine-grained personal access token with read-only
*Contents* access to this repo. `git config --global credential.helper 'cache --timeout=86400'`
avoids retyping it.

`configs/sites/dtu_hpc.yaml` holds the cluster settings (checked 2026-11-02):

- `data_root` is an **absolute** path (`$HOME` and `~` are not expanded):
  `/work3/s234448/wse2_data` (300 GB scratch, no backup). See "Storage on the cluster".
- LAMMPS is a private build, `~/opt/lammps/bin/lmp`. LAMMPS jobs also load
  `gcc/12.3.0-binutils-2.40` and `mpi/4.1.5-gcc-12.3.0-binutils-2.40` (`lammps_modules_extra`).
- `queue_cpu: hpc`. `queue_gpu: gpua100` with `cuda_module: cuda/12.4`; the account can also use
  `gpul40s`, `gpua40`, `gpua10`, `gpuv100` (`bqueues -u $USER`), but not `gpuh100`.
  `submit.py --queue <name>` picks another queue for one job.

Never run the heavy drivers on a login node — render a job script and submit it:

```bash
python scripts/submit.py scripts/02_forcefield_check.py forcefield_check/default.yaml \
    --site dtu_hpc --template cpu_mpi_lammps --cores 8 --submit
python scripts/submit.py scripts/03a_tilt_series.py tilt/wse2_80kV.yaml --site dtu_hpc --cores 8 --submit
```

Drop `--submit` to print the job script instead. Logs are written to `logs/`.

**GPU jobs.** `--gpus N` renders the `gpu_abtem` template and switches to the site named in
`lsf.gpu_site` (`dtu_hpc_gpu`: same cluster, `device: gpu`), so abTEM runs on the GPU inside
the job; `run.json` records the device actually used (`device`, `gpu`). Install CuPy once in
the venv with `pip install -e ".[gpu]"` (`cupy-cuda12x`, matching `cuda_module: cuda/12.4`),
then run the check job before any GPU production run — it compares CuPy's FFT with NumPy and
the same 4D-STEM scans (multislice and PRISM) on the CPU and the GPU, writes
`gpu_check/<run>/gpu_check.json` with the CPU/GPU times, and exits with 1 if anything disagrees:

```bash
python scripts/submit.py scripts/00_gpu_check.py gpu_check/default.yaml --gpus 1 --walltime 0:30 --submit
```

First run (2026-11-21, gpua100, A100 80 GB, CuPy 14.2, commit 5bb6a0d): passed. Max relative
CPU–GPU difference 4.6e-5 (multislice) and 7.3e-6 (PRISM), within the 1e-4 tolerance; the
whole job took 3.5 min. The 3–5× speed-up against the job's 4 CPU cores is for these tiny
scans and says little about the moiré runs.

### Storage on the cluster

Results go to `/work3/s234448/wse2_data` (granted 2026-11-21): 300 GB of scratch with **no
backup**, meant for living data, and lost when the DTU affiliation ends. Home is ~30 GB with
backup. The 4D patterns (`*/patterns.zarr`, 0.1–0.45 GB per moiré run) are most of the volume
and can be regenerated from `run.json` (config + commit); everything else — relaxed
structures, ground-truth maps, summaries, images — is small (~0.65 GB on 2026-11-21) and goes
to home as a backup after each batch of runs:

```bash
rsync -a --exclude='*.zarr' /work3/s234448/wse2_data/ ~/wse2_data_backup/
getquota_work3.sh                     # scratch usage
```

`~/wse2_data` is a symlink to the scratch folder, so the absolute `/zhome/...` paths that older
`run.json` files and job arguments contain still resolve.

### Building LAMMPS

None of the cluster's LAMMPS modules has the INTERLAYER package (checked 2026-10-19), so
`ilp/tmd` needs a private build. The build lives in `~/src/lammps/build` and installs to
`~/opt/lammps`. It needs three packages: MANYBODY (`sw/mod`), INTERLAYER (`ilp/tmd`) and
MOLECULE (`atom_style full`, which `ilp/tmd` needs for the molecule ID = layer). The first
build was missing MOLECULE and the force-field check failed with *Unrecognized atom style
'full'*; it was fixed by re-running CMake in the same build directory. On a compute node
(`bsub -Is -q hpcint ...`), not the login node:

```bash
module purge
module load gcc/12.3.0-binutils-2.40 mpi/4.1.5-gcc-12.3.0-binutils-2.40
cd ~/src/lammps/build
cmake . -D PKG_MOLECULE=on        # and PKG_MANYBODY=on PKG_INTERLAYER=on if building from scratch
make -j8 && make install
~/opt/lammps/bin/lmp -h | sed -n '/Installed packages/,/^List/p'   # check the package list
```

The force-field parameter files `TMD.ILP` and `tmd.sw.mod` come from LAMMPS's `potentials/`
directory and are in `configs/forcefields/params/` (see the README there).

## Tests

```bash
pytest -m "not lammps and not gpu"
```

93 tests, ~20 s on the laptop (one LAMMPS-marked test is deselected). Drop `-m ...` where
LAMMPS is available (the HPC site). The suite checks the physics, not just the plumbing: the
force-field comparison recovers the reference data it was built from, 2H stacking geometry,
commensurate angles and atom counts,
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
- **The force field's stacking energies are softer than RPA.** `swmod_ilp_wse2` reproduces the
  monolayer lattice constant (3.2889 Å vs 3.282 Å experiment) but puts the 2H interlayer
  distance at 6.68 Å (RPA 6.50, experiment 6.49) and its stacking-energy differences at
  roughly 45–70 % of RPA per formula unit, with AB′ (`antiparallel_MM`) furthest off
  (6.3 vs 14.2 meV/f.u.). It also ranks 3R (`parallel_MX`) marginally below 2H, where RPA
  has it 3.6 meV above. The binding energies and the high-energy stackings (AA, A′B) lie
  within the scatter between the four DFT methods; the 2H, AB and AB′ distances and the AB and
  AB′ energy differences lie outside it. Keep this in mind for reconstruction results. Figures
  from the 2026-10-19 run; re-run `02_forcefield_check.py` for the current table.
