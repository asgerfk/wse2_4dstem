"""Task 5c — how far a twist relaxation reaches into graphite, diamond (and WSe2), against θ.

Reads 2c ground-truth runs (+ 5b elastic constants for the prediction) → ``summary.json``
(per case and block: w_j, depth in layers / Å / moiré periods, decay lengths, prediction)
+ figures ``depth_profiles.png``, ``decay_vs_theta.png``, ``interface.png``.

    python scripts/05c_depth_comparison.py depth_comparison/carbon.yaml
"""
from __future__ import annotations

from wse2_4dstem.analysis.depth_comparison import DepthComparisonConfig
from wse2_4dstem.cli import default_run_name, load_driver_config, parse_driver_args
from wse2_4dstem.runs import start_run


def main(argv: list[str] | None = None) -> None:
    args = parse_driver_args(__doc__, argv)
    cfg = load_driver_config(args, DepthComparisonConfig)
    run = start_run("depth_comparison", cfg, name=default_run_name(args), site=args.site,
                    dry_run=args.dry_run)
    if args.dry_run:
        return
    # TODO(5c): summary = compare(cfg); run.write_json("summary.json", summary);
    #           plotting.figures.depth_comparison(summary, run); print one line per case
    #           (label, w1 bottom/top, decay one-step and fit in layers and Å, prediction)
    raise NotImplementedError("TODO(5c): 05c driver")
    run.finish()


if __name__ == "__main__":
    main()
