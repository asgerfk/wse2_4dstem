"""Task 6a — position-averaged (PACBED) templates against registry and specimen tilt, for stacking
maps where the disks overlap (10 mrad at 200 kV).

Output in the run directory: pacbed_library.npz (data contract §7), written after every row of
registries. --resume <run dir> continues an interrupted build (same settings only); --dry-run prints the
cost. Run it where the 4a run's relaxed structure exists (the cluster). Time one registry first:

    python scripts/06a_pacbed_library.py pacbed_library/default.yaml --set run=<4a run dir> --dry-run
    python scripts/submit.py scripts/06a_pacbed_library.py pacbed_library/default.yaml --gpus 1 \
        --driver-args "--set run=<4a run dir> --set shifts=1 --name time_one_registry"
"""
from __future__ import annotations

from wse2_4dstem.analysis.pacbed import PacbedLibraryConfig, build_library, estimate_cost
from wse2_4dstem.cli import default_run_name, load_driver_config, parse_driver_args
from wse2_4dstem.runs import start_run
from wse2_4dstem.sim import configure_device


def main(argv: list[str] | None = None) -> None:
    args = parse_driver_args(__doc__, argv, extra=lambda parser: parser.add_argument(
        "--resume", default=None, help="run directory of an interrupted build to continue"))
    cfg = load_driver_config(args, PacbedLibraryConfig)
    if not cfg.run:
        raise SystemExit("no input: pass --set run=<4a run directory>")
    print("[6a] " + ", ".join(f"{key} {value}" for key, value in estimate_cost(cfg).items()))

    run = start_run("pacbed_library", cfg, name=default_run_name(args), site=args.site,
                    resume=args.resume, dry_run=args.dry_run)
    if args.dry_run:
        return
    print(f"[device] {configure_device(run.site, run)}")
    library = build_library(cfg, run)
    print(f"[6a] {library.intensity.shape[0]}² registries × {library.intensity.shape[2]}² tilts × "
          f"{library.intensity.shape[-1]} bins")
    run.finish()


if __name__ == "__main__":
    main()
