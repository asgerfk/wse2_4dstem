"""Render and submit LSF jobs from ``submission/templates/*.sh.j2`` + the site config.

The templates are based on the BSc ``submission/submit_*.sh`` scripts (queue, span[hosts=1],
memory, email, logs/%J, module loads, venv activation, thread variables).
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from wse2_4dstem.config import REPO_ROOT
from wse2_4dstem.sites import Site

TEMPLATE_DIR = REPO_ROOT / "submission" / "templates"


@dataclass
class JobSpec:
    name: str
    template: str                       # "cpu_python" | "cpu_mpi_lammps" | "gpu_abtem"
    command: str                        # e.g. "python scripts/03a_tilt_series.py configs/tilt/wse2_80kV.yaml"
    n_cores: int = 4
    walltime: str | None = None         # hh:mm; None → site default
    mem_per_core_gb: int | None = None  # None → site default
    queue: str | None = None            # None → site's CPU/GPU queue by template
    n_gpus: int = 0
    venv: str | None = None             # overrides the site's venv for this job
    env: dict[str, str] = field(default_factory=dict)


def render_job(spec: JobSpec, site: Site) -> str:
    """Fill the Jinja2 template; raise if the site has no LSF settings."""
    import jinja2

    if site.lsf is None:
        raise ValueError(f"site '{site.name}' has no LSF settings — use --site dtu_hpc")

    template_path = TEMPLATE_DIR / f"{spec.template}.sh.j2"
    if not template_path.is_file():
        available = sorted(path.name.replace(".sh.j2", "") for path in TEMPLATE_DIR.glob("*.sh.j2"))
        raise FileNotFoundError(f"no template '{spec.template}' in {TEMPLATE_DIR} (have: {available})")

    queue = spec.queue or (site.lsf.queue_gpu if spec.n_gpus else site.lsf.queue_cpu)
    if queue is None:
        raise ValueError(
            f"site '{site.name}' has no queue for this job type — fill queue_gpu in "
            f"configs/sites/{site.name}.yaml (check `bqueues` on the cluster)"
        )

    lammps_job = spec.template == "cpu_mpi_lammps"
    venv = spec.venv or (site.lsf.venv_lammps if lammps_job and site.lsf.venv_lammps else site.lsf.venv)
    modules = site.lsf.modules
    if lammps_job and site.lsf.lammps_module and site.lsf.venv_lammps:
        # the LAMMPS module loads its own python3; loading another one first aborts the load
        modules = [m for m in modules if not m.startswith("python3/")]
    if lammps_job and site.lsf.lammps_modules_extra:
        modules = [*modules, *site.lsf.lammps_modules_extra]

    template = jinja2.Template(template_path.read_text(encoding="utf-8"), keep_trailing_newline=True)
    return template.render(
        job_name=spec.name,
        queue=queue,
        n_cores=spec.n_cores,
        n_gpus=spec.n_gpus,
        walltime=spec.walltime or site.lsf.walltime,
        mem_per_core_gb=spec.mem_per_core_gb or site.lsf.mem_per_core_gb,
        email=site.lsf.email,
        modules=modules,
        lammps_module=site.lsf.lammps_module,
        cuda_module=site.lsf.cuda_module,
        project_root=site.lsf.project_root,
        venv=venv,
        site=site.name,
        env=spec.env,
        command=spec.command,
    )


def submit(script_text: str, *, workdir: str | Path | None = None, dry_run: bool = True) -> str | None:
    """Write the script and pipe it to ``bsub``; return the job id. With dry_run (default),
    only print the script."""
    if dry_run:
        print(script_text)
        return None

    directory = Path(workdir) if workdir else Path.cwd()
    directory.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(["bsub"], input=script_text, cwd=directory,
                            capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"bsub failed: {result.stderr.strip()}")
    print(result.stdout.strip())
    return result.stdout.strip()
