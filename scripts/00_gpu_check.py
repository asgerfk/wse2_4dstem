"""Task 00 — GPU check: CuPy on the GPU node, and abTEM CPU vs GPU agreement.

Exits with status 1 if any check fails, so the LSF report shows it.

    python scripts/submit.py scripts/00_gpu_check.py gpu_check/default.yaml --gpus 1 --walltime 0:30 --submit
"""
from __future__ import annotations

import sys

from wse2_4dstem.cli import default_run_name, load_driver_config, parse_driver_args
from wse2_4dstem.runs import start_run
from wse2_4dstem.sim.gpu_check import GPUCheckConfig, run_gpu_check


def main(argv: list[str] | None = None) -> None:
    args = parse_driver_args(__doc__, argv)
    cfg = load_driver_config(args, GPUCheckConfig)
    run = start_run("gpu_check", cfg, name=default_run_name(args), site=args.site,
                    seed=cfg.seed, dry_run=args.dry_run)
    if args.dry_run:
        return
    # no configure_device here: the check switches abTEM between CPU and GPU itself
    report = run_gpu_check(cfg, run)
    run.finish("ok" if report["passed"] else "failed")
    if not report["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
