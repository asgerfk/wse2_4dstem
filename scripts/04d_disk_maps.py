"""Task 4d — Bragg-disk intensity maps and contrast of a 4a run, twisted or untwisted, without
fitting a displacement. Output in the run directory: disk_maps.npz, summary.json.

    python scripts/04d_disk_maps.py disk_maps/default.yaml --set run=<4a run dir>
"""
from __future__ import annotations

from wse2_4dstem.analysis.disk_maps import DiskMapsConfig, run_analysis
from wse2_4dstem.cli import default_run_name, load_driver_config, parse_driver_args
from wse2_4dstem.runs import start_run


def main(argv: list[str] | None = None) -> None:
    args = parse_driver_args(__doc__, argv)
    cfg = load_driver_config(args, DiskMapsConfig)
    if not cfg.run:
        raise SystemExit("no input: pass --set run=<4a run directory>")
    run = start_run("disk_maps", cfg, name=default_run_name(args), site=args.site, dry_run=args.dry_run)
    if args.dry_run:
        return
    run_analysis(cfg, run)
    run.finish()


if __name__ == "__main__":
    main()
