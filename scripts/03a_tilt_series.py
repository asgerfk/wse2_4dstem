"""Task 3a — tilt-series layer counting for WSe₂ (port of the BSc pristine_thickness.py).

Simulates plane-wave diffraction vs tilt for each layer count, integrates Bragg spots, and
fits the layer count with structure-aware kinematic models. ``--refit`` reuses the cached
intensities of an earlier run (pass its directory) and redoes only the analysis.

    python scripts/03a_tilt_series.py tilt/wse2_80kV.yaml
    python scripts/03a_tilt_series.py tilt/wse2_80kV.yaml --refit data/tilt_series/<run dir>
"""
from __future__ import annotations

import argparse

from wse2_4dstem.cli import default_run_name, load_driver_config, parse_driver_args
from wse2_4dstem.runs import start_run
from wse2_4dstem.sim import configure_device
from wse2_4dstem.storage import load_json
from wse2_4dstem.tilt.series import TiltSeriesConfig, analyse_series, simulate_series


def _extra_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--refit", metavar="RUN_DIR", default=None,
                        help="skip simulation; re-analyse the cached intensities in RUN_DIR")


def main(argv: list[str] | None = None) -> None:
    args = parse_driver_args(__doc__, argv, extra=_extra_args)
    cfg = load_driver_config(args, TiltSeriesConfig)
    run = start_run("tilt_series", cfg, name=default_run_name(args), site=args.site,
                    resume=args.refit, dry_run=args.dry_run)
    if args.dry_run:
        return
    print(f"[device] {configure_device(run.site, run)}")

    if args.refit:
        data = load_json(run.path("intensities.json"), tuple_keys=True)
    else:
        data = simulate_series(cfg, run)
    analyse_series(cfg, data, run)
    run.finish()


if __name__ == "__main__":
    main()
