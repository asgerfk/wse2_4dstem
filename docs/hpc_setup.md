# Running on a laptop and on the DTU HPC

How the project was run: what fits on a laptop, how jobs were set up on the DTU cluster (LSF),
where the results were stored and how LAMMPS was built. Replace `<user>` with your own user
name in `configs/sites/dtu_hpc.yaml`.

## Where to run what

Measured on the laptop (2-core i7-7600U, 16 GB, no CUDA) unless marked as an estimate.

| Task | Cost | Run it on |
|---|---|---|
| 2a build twisted stack (1°, up to 8+8 layers, 160k atoms) | < 1 s | laptop |
| 2c ground-truth maps (same structure) | ~20 s | laptop |
| 3a tilt series, production config (7 layer counts × 45 tilts) | ~25 min | laptop |
| 1b 4D-STEM, large α, production config (~500 positions) | ~20 min (estimate) | laptop |
| 1b 4D-STEM, small α (PRISM), sampling 0.1 Å | 2.1 GB S-matrix, ~6 min | laptop |
| 1b 4D-STEM, small α (PRISM), sampling 0.05 Å | **8.5 GB S-matrix** | workstation / HPC |
| 3b rotated-flake check | big cell, many slices | workstation / HPC |
| 2 force-field check | many LAMMPS single points | HPC (8 cores) |
| 2b LAMMPS relaxation of large moiré cells | needs LAMMPS | HPC |
| 4D-STEM of a twisted moiré cell, 6a template library | ~19 × 33 nm cell per probe position | HPC (GPU node) |
| Parameter sweeps (many configs) | one job each | HPC |

LAMMPS also runs on the laptop (`configs/sites/laptop.yaml`, `lammps_cmd`) for small cells.

## Setting up the HPC

The code is synced with git: commit and push locally, `git pull` on the cluster. The install is
editable, so a pull is enough; only dependency changes in `pyproject.toml` need
`pip install -e ".[dev]"` again. `data/`, `logs/`, `results/` and `myenv/` are ignored.

First-time setup on a node (a login node works; the checkout is in `~/projects/wse2_4dstem`):

```bash
module purge
unset PYTHONHOME PYTHONPATH       # a stale PYTHONHOME makes `python -m venv` fail with "No module named 'encodings'"
module load python3/3.11.9
cd ~/projects/wse2_4dstem
python3 -m venv myenv && source myenv/bin/activate
pip install -e ".[dev]"
```

`configs/sites/dtu_hpc.yaml` holds the cluster settings (checked 2026-11-02):

- `data_root` is an **absolute** path (`$HOME` and `~` are not expanded):
  `/work3/<user>/wse2_data`. See "Storage on the cluster".
- `lsf.email` (optional) is where LSF sends job notifications.
- LAMMPS is a private build, `~/opt/lammps/bin/lmp`. LAMMPS jobs also load
  `gcc/12.3.0-binutils-2.40` and `mpi/4.1.5-gcc-12.3.0-binutils-2.40` (`lammps_modules_extra`).
- `queue_cpu: hpc`. `queue_gpu: gpua100` with `cuda_module: cuda/12.4`; `bqueues -u $USER`
  lists the queues your account can use. `submit.py --queue <name>` picks another queue for one job.

Never run the heavy drivers on a login node. Render a job script and submit it:

```bash
python scripts/submit.py scripts/02_forcefield_check.py forcefield_check/default.yaml \
    --site dtu_hpc --template cpu_mpi_lammps --cores 8 --submit
python scripts/submit.py scripts/03a_tilt_series.py tilt/wse2_80kV.yaml --site dtu_hpc --cores 8 --submit
```

Drop `--submit` to print the job script instead. Logs are written to `logs/`. The
`submission/*.sh` scripts chain whole series (relax → scan → analyse) this way.

**GPU jobs.** `--gpus N` renders the `gpu_abtem` template and switches to the site named in
`lsf.gpu_site` (`dtu_hpc_gpu`: same cluster, `device: gpu`), so abTEM runs on the GPU inside
the job; `run.json` records the device actually used (`device`, `gpu`). Install CuPy once in
the venv with `pip install -e ".[gpu]"` (`cupy-cuda12x`, matching `cuda_module: cuda/12.4`),
then run the check job before any GPU production run. It compares CuPy's FFT with NumPy and
the same 4D-STEM scans (multislice and PRISM) on the CPU and the GPU, writes
`gpu_check/<run>/gpu_check.json` with the CPU/GPU times, and exits with 1 if anything disagrees:

```bash
python scripts/submit.py scripts/00_gpu_check.py gpu_check/default.yaml --gpus 1 --walltime 0:30 --submit
```

First run (2026-11-21, gpua100, A100 80 GB, CuPy 14.2, commit 5bb6a0d): passed. Max relative
CPU–GPU difference 4.6e-5 (multislice) and 7.3e-6 (PRISM), within the 1e-4 tolerance; the
whole job took 3.5 min.

## Storage on the cluster

Results go to `/work3/<user>/wse2_data`: scratch space with **no backup**, meant for living
data. Home is ~30 GB with backup. The 4D patterns (`*/patterns.zarr`, 0.1–0.45 GB per moiré
run) are most of the volume and can be regenerated from `run.json` (config + commit);
everything else (relaxed structures, ground-truth maps, summaries, images) is small and can go
to home as a backup after each batch of runs:

```bash
rsync -a --exclude='*.zarr' --exclude='*.lammpstrj' /work3/<user>/wse2_data/ ~/wse2_data_backup/
getquota_work3.sh                     # scratch usage
```

## Building LAMMPS

None of the cluster's LAMMPS modules had the INTERLAYER package (checked 2026-10-19), so
`ilp/tmd` needs a private build. The build lives in `~/src/lammps/build` and installs to
`~/opt/lammps`. It needs three packages: MANYBODY (`sw/mod`, `rebo`), INTERLAYER (`ilp/tmd`,
`ilp/graphene/hbn`) and MOLECULE (`atom_style full`, which `ilp/tmd` needs for the molecule
ID = layer). Without MOLECULE the force-field check fails with *Unrecognized atom style
'full'*; re-running CMake in the same build directory fixes it. On a compute node
(`bsub -Is -q hpcint ...`), not the login node:

```bash
module purge
module load gcc/12.3.0-binutils-2.40 mpi/4.1.5-gcc-12.3.0-binutils-2.40
cd ~/src/lammps/build
cmake . -D PKG_MOLECULE=on        # and PKG_MANYBODY=on PKG_INTERLAYER=on if building from scratch
make -j8 && make install
~/opt/lammps/bin/lmp -h | sed -n '/Installed packages/,/^List/p'   # check the package list
```

The force-field parameter files come from LAMMPS's `potentials/` directory and are in
`configs/forcefields/params/` (see the README there).
