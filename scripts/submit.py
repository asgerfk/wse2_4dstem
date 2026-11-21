"""Render (and optionally submit) an LSF job that runs a driver on the DTU HPC.

Prints the job script by default; add --submit to pipe it to bsub. Resources default to the
site config (configs/sites/dtu_hpc.yaml).

    python scripts/submit.py scripts/03a_tilt_series.py tilt/wse2_80kV.yaml --cores 8 --walltime 12:00
    python scripts/submit.py scripts/02b_relax.py relax/default.yaml --template cpu_mpi_lammps --cores 32 --submit
    python scripts/submit.py scripts/02a_build_twisted.py twisted/example_3p3_parallel_1deg.yaml --driver-args "--set theta_deg=1.5"
    python scripts/submit.py scripts/00_gpu_check.py gpu_check/default.yaml --gpus 1 --walltime 0:30 --submit
"""
from __future__ import annotations

import argparse
from pathlib import Path

from wse2_4dstem.hpc.lsf import JobSpec, render_job, resolve_gpu_job, submit
from wse2_4dstem.sites import load_site


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("driver", help="driver script, e.g. scripts/03a_tilt_series.py")
    p.add_argument("config", help="config passed to the driver")
    p.add_argument("--driver-args", default="", dest="driver_args",
                   help='extra arguments for the driver, as one quoted string (e.g. "--set theta_deg=1.5")')
    p.add_argument("--template", default=None, choices=["cpu_python", "cpu_mpi_lammps", "gpu_abtem"],
                   help="default: gpu_abtem with --gpus, else cpu_python")
    p.add_argument("--cores", type=int, default=4)
    p.add_argument("--gpus", type=int, default=0,
                   help="GPUs per job; also switches to the site's gpu_site (device: gpu)")
    p.add_argument("--walltime", default=None, help="hh:mm (default: site)")
    p.add_argument("--mem", type=int, default=None, help="GB per core (default: site)")
    p.add_argument("--name", default=None, help="job name (default: driver + config stem)")
    p.add_argument("--queue", default=None,
                   help="LSF queue for this job (default: the site's queue_cpu / queue_gpu)")
    p.add_argument("--site", default="dtu_hpc")
    p.add_argument("--submit", action="store_true", help="actually call bsub")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    template, n_gpus, site = resolve_gpu_job(args.template, args.gpus, load_site(args.site))

    command = " ".join(["python", args.driver, args.config, "--site", site.name,
                        args.driver_args]).strip()
    name = args.name or f"{Path(args.driver).stem}_{Path(args.config).stem}"

    spec = JobSpec(name=name, template=template, command=command,
                   n_cores=args.cores, walltime=args.walltime, mem_per_core_gb=args.mem,
                   n_gpus=n_gpus, queue=args.queue)
    submit(render_job(spec, site), workdir=None, dry_run=not args.submit)


if __name__ == "__main__":
    main()
