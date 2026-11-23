"""Figures of the 4D-STEM findings so far, from stored run outputs (nothing is re-simulated).

Output in the run directory: one file per figure and format.

    python scripts/plot_findings.py findings/default.yaml
    python scripts/plot_findings.py findings/default.yaml --set figures=[model_ladder]
"""
from __future__ import annotations

from wse2_4dstem.cli import default_run_name, load_driver_config, parse_driver_args
from wse2_4dstem.plotting.findings import FindingsConfig, make_figures, validate_config
from wse2_4dstem.runs import start_run


def main(argv: list[str] | None = None) -> None:
    args = parse_driver_args(__doc__, argv)
    cfg = load_driver_config(args, FindingsConfig)
    validate_config(cfg)
    run = start_run("figures", cfg, name=default_run_name(args), site=args.site, dry_run=args.dry_run)
    if args.dry_run:
        return
    for path in make_figures(cfg, run):
        print(f"[figures] {path}")
    run.finish()


if __name__ == "__main__":
    main()
