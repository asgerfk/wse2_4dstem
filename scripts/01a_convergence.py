"""Task 1a — converge multislice parameters (sampling, slicing, frozen phonons) for WSe₂.

Writes recommended values to the run directory; copy them into
configs/production/wse2_<E>kV.yaml, which every later simulation `extends`.

    python scripts/01a_convergence.py convergence/wse2_80kV.yaml
"""
from __future__ import annotations

from wse2_4dstem.cli import default_run_name, load_driver_config, parse_driver_args
from wse2_4dstem.runs import start_run
from wse2_4dstem.sim import configure_device
from wse2_4dstem.sim.convergence import ConvergenceConfig, run_convergence


def main(argv: list[str] | None = None) -> None:
    args = parse_driver_args(__doc__, argv)
    cfg = load_driver_config(args, ConvergenceConfig)
    run = start_run("convergence", cfg, name=default_run_name(args), site=args.site, dry_run=args.dry_run)
    if args.dry_run:
        return
    print(f"[device] {configure_device(run.site, run)}")
    run_convergence(cfg, run)
    run.finish()


if __name__ == "__main__":
    main()
