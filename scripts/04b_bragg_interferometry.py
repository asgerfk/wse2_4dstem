"""Task 4b — Bragg interferometry: local interlayer displacement u(r) at the twisted interface
from the Bragg-disk intensities of a 4a run, compared with the 2c ground truth if given.

Outputs in the run directory: bragg_fit.npz (data contract §4), summary.json, overview figure.

    python scripts/04b_bragg_interferometry.py bragg/default.yaml --set run=<4a run dir> \
        --set groundtruth=<2c run dir>/groundtruth.npz
"""
from __future__ import annotations

from wse2_4dstem.analysis.bragg_interferometry import BraggInterferometryConfig, load_fit, run_analysis
from wse2_4dstem.cli import default_run_name, load_driver_config, parse_driver_args
from wse2_4dstem.plotting.figures import bragg_overview
from wse2_4dstem.runs import start_run


def main(argv: list[str] | None = None) -> None:
    args = parse_driver_args(__doc__, argv)
    cfg = load_driver_config(args, BraggInterferometryConfig)
    if not cfg.run:
        raise SystemExit("no input: pass --set run=<4a run directory>")

    run = start_run("bragg", cfg, name=default_run_name(args), site=args.site, dry_run=args.dry_run)
    if args.dry_run:
        return
    summary = run_analysis(cfg, run)
    bragg_overview(load_fit(run.path("bragg_fit.npz")), run)
    fit = summary["fit"]
    print(f"[4b] {fit['iterations']} iterations, residual {fit['residual_rms']:.3f} (relative), "
          f"disk/background {min(d['disk_over_background'] for d in summary['disks']):.1f}"
          f"–{max(d['disk_over_background'] for d in summary['disks']):.1f}")
    if "origin" in fit:
        origin = fit["origin"]
        print(f"[4b] free origin U₀ = ({origin['origin_A'][0]:+.3f}, {origin['origin_A'][1]:+.3f}) Å, residual "
              f"{origin['residual_rms']:.3f} (U₀ = 0: {origin['residual_rms_fixed']:.3f}), runner-up "
              f"ratio {origin['runner_up_ratio']:.2f}, {origin['n_fits']} fits (a wrong tilt adds a constant to d)")
    for name, numbers in summary.get("comparison", {}).items():
        ratio = numbers["error_over_reconstruction"]
        print(f"[4b] vs 2c {name}: |U − U_2c| rms {numbers['rms_A']:.3f} Å "
              f"(p95 {numbers['p95_A']:.3f}); reconstruction rms {numbers['reconstruction_rms_A']:.3f} Å; "
              f"ratio {'–' if ratio is None else f'{ratio:.2f}'}; sign {numbers['gauge']['sign']:+d}")
        if "absolute" in numbers:
            absolute = numbers["absolute"]
            print(f"[4b]   absolute (no shift or sign fitted): rms {absolute['rms_A']:.3f} Å "
                  f"(p95 {absolute['p95_A']:.3f})")
    run.finish()


if __name__ == "__main__":
    main()
