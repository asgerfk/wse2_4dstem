"""Task 4c — library of Bragg-beam intensities versus interlayer shift for the N+N stack of a 4a
run, for Bragg interferometry with model "library" (04b).

Output in the run directory: library.npz (data contract §5), written after every row of shifts;
--resume <run dir> continues an interrupted build. --dry-run prints the cost.

    python scripts/04c_bragg_library.py bragg_library/default.yaml --set run=<4a run dir>
    python scripts/submit.py scripts/04c_bragg_library.py bragg_library/default.yaml --gpus 1 \
        --driver-args "--set run=<4a run dir> --name <cell>_<side>"
"""
from __future__ import annotations

from wse2_4dstem.analysis.bragg_library import BraggLibraryConfig, build_library, estimate_cost
from wse2_4dstem.cli import default_run_name, load_driver_config, parse_driver_args
from wse2_4dstem.runs import start_run
from wse2_4dstem.sim import configure_device


def main(argv: list[str] | None = None) -> None:
    args = parse_driver_args(__doc__, argv, extra=lambda parser: parser.add_argument(
        "--resume", default=None, help="run directory of an interrupted build to continue"))
    cfg = load_driver_config(args, BraggLibraryConfig)
    if not cfg.run:
        raise SystemExit("no input: pass --set run=<4a run directory>")
    print("[4c] " + ", ".join(f"{key} {value}" for key, value in estimate_cost(cfg).items()))

    run = start_run("bragg_library", cfg, name=default_run_name(args), site=args.site,
                    resume=args.resume, dry_run=args.dry_run)
    if args.dry_run:
        return
    print(f"[device] {configure_device(run.site, run)}")
    library = build_library(cfg, run)
    print(f"[4c] {library.intensity.shape[0]} beams × {library.intensity.shape[1]}² shifts")
    run.finish()


if __name__ == "__main__":
    main()
