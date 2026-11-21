"""Compute sites: where data goes and how jobs run on each machine.

One YAML file per site in ``configs/sites/`` (laptop, workstation, dtu_hpc, ...). The active
site comes from ``--site`` or the ``WSE2_4DSTEM_SITE`` environment variable (default ``laptop``),
so the same drivers and configs run unchanged everywhere.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from wse2_4dstem.config import CONFIG_DIR, REPO_ROOT, from_dict, load_yaml

SITE_ENV_VAR = "WSE2_4DSTEM_SITE"
DEFAULT_SITE = "laptop"


@dataclass
class LSFDefaults:
    """LSF batch settings (DTU HPC). Mirrors the BSc ``submission/submit_*.sh`` scripts."""
    project_root: str = "$HOME/wse2_4dstem"       # repo checkout on the cluster
    venv: str = "$HOME/wse2_venv_311"             # virtualenv activated in every job
    email: str | None = None                      # -u; None → no notification
    modules: list[str] = field(default_factory=list)
    lammps_module: str | None = None   # loaded only by the LAMMPS job template
    lammps_modules_extra: list[str] = field(default_factory=list)   # extra modules for LAMMPS jobs
                                       # (a private MPI build needs its compiler/MPI at run time)
    venv_lammps: str | None = None     # venv for LAMMPS jobs; None → `venv`. The LAMMPS module
                                       # brings its own python3, which clashes with a different
                                       # python3 module, so those jobs often need their own venv.
    queue_cpu: str = "hpc"
    queue_gpu: str | None = None                  # a `bqueues` name, e.g. gpuh100
    cuda_module: str | None = None                # loaded by the GPU job template; must match CuPy's CUDA 12.x build
    gpu_site: str | None = None                   # site used for --gpus jobs (one with device: gpu);
                                                  # None → this site is used as it is
    mem_per_core_gb: int = 4
    walltime: str = "12:00"                       # hh:mm


@dataclass
class Site:
    name: str
    data_root: str | None = None      # relative paths are relative to the repo root
    n_threads: int | None = None      # None → $LSB_DJOB_NUMPROC on LSF, else os.cpu_count()
    device: str = "cpu"               # abTEM device: "cpu" or "gpu"
    lammps_cmd: str | None = None     # e.g. "lmp" or "mpirun -np {n} lmp"; None → LAMMPS unavailable
    lsf: LSFDefaults | None = None

    def data_path(self) -> Path:
        """Absolute data root; raises if `data_root` is unset for this site."""
        if not self.data_root:
            raise ValueError(
                f"site '{self.name}' has no data_root — set it in configs/sites/{self.name}.yaml"
            )
        root = Path(self.data_root)
        return root if root.is_absolute() else (REPO_ROOT / root)

    def threads(self) -> int:
        """Number of threads/processes to use (see `n_threads`)."""
        if self.n_threads:
            return int(self.n_threads)
        lsf_cores = os.environ.get("LSB_DJOB_NUMPROC")
        if lsf_cores:
            return int(lsf_cores)
        return os.cpu_count() or 1


def load_site(name: str) -> Site:
    """Load ``configs/sites/<name>.yaml``."""
    return from_dict(Site, load_yaml(CONFIG_DIR / "sites" / f"{name}.yaml"))


def current_site(override: str | Site | None = None) -> Site:
    """`override` if given, else $WSE2_4DSTEM_SITE, else the laptop site."""
    if isinstance(override, Site):
        return override
    name = override or os.environ.get(SITE_ENV_VAR) or DEFAULT_SITE
    return load_site(name)


def list_sites() -> list[str]:
    return sorted(path.stem for path in (CONFIG_DIR / "sites").glob("*.yaml"))
