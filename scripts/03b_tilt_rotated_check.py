"""Task 3b — how good is beam tilt as a stand-in for specimen tilt?

At the largest tilt of the series and one layer count, compare Bragg intensities from the two
periodic-cell tilt modes (sheared atoms and abTEM's tilted propagator) with a physically
rotated finite flake. The shear approximation is expected to be short by 1/cos θ − 1 in path
length (1.0 % at 8°, 3.5 % at 15°). The rotated flake needs a big cell → run it on the HPC.

    python scripts/03b_tilt_rotated_check.py tilt/rotated_check.yaml --site dtu_hpc
"""
from __future__ import annotations

from wse2_4dstem.cli import default_run_name, load_driver_config, parse_driver_args
from wse2_4dstem.runs import start_run
from wse2_4dstem.sim import configure_device
from wse2_4dstem.tilt.series import RotatedCheckConfig, run_rotated_check


def main(argv: list[str] | None = None) -> None:
    args = parse_driver_args(__doc__, argv)
    cfg = load_driver_config(args, RotatedCheckConfig)
    run = start_run("tilt_rotated_check", cfg, name=default_run_name(args), site=args.site, dry_run=args.dry_run)
    if args.dry_run:
        return
    print(f"[device] {configure_device(run.site, run)}")
    run_rotated_check(cfg, run)
    run.finish()


if __name__ == "__main__":
    main()
