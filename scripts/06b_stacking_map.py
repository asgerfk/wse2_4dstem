"""Task 6b — stacking map of a 4a scan with overlapping disks: the registry of every n × n window and
one specimen tilt, scored against 2c with the approved rules if given.

Outputs in the run directory: stacking_map.npz (data contract §8) and summary.json. A verdict is only
given with the approved settings (the defaults); anything else is extra information.

    python scripts/06b_stacking_map.py stacking_map/default.yaml --set run=<4a run dir> \
        --set library=<06a run dir> --set groundtruth=<2c run dir>/groundtruth.npz
"""
from __future__ import annotations

from wse2_4dstem.analysis.pacbed import StackingMapConfig, run_stacking_map
from wse2_4dstem.cli import default_run_name, load_driver_config, parse_driver_args
from wse2_4dstem.runs import start_run


def _percent(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.1f} %"


def main(argv: list[str] | None = None) -> None:
    args = parse_driver_args(__doc__, argv)
    cfg = load_driver_config(args, StackingMapConfig)
    if not cfg.run or not cfg.library:
        raise SystemExit("no input: pass --set run=<4a run directory> --set library=<06a run directory>")

    run = start_run("stacking_map", cfg, name=default_run_name(args), site=args.site, dry_run=args.dry_run)
    if args.dry_run:
        return
    summary = run_stacking_map(cfg, run)
    if summary["kernel"] is not None:
        kernel = summary["kernel"]
        print(f"[6b] SiNx kernel: unscattered {kernel['unscattered']:.3f}, scattered {sum(kernel['ring_weights']):.3f}, "
              f"fit residual {kernel['fit_residual']:.3f}")
    for entry in summary.get("scores", []):
        print(f"[6b] seed {entry['seed']}: registry error median {entry['registry_error_median_A']:.3f} A, "
              f"rms {entry['registry_error_rms_A']:.3f} A; right {_percent(entry['right'])} of the clear windows ("
              + ", ".join(f"{name} {_percent(entry['right_each'][name])} of {count}"
                          for name, count in entry["clear_windows"].items())
              + f"); aligned error {entry['aligned_error_A']:.3f} A of {entry['reconstruction_rms_A']:.3f} A "
                f"reconstruction, correlation {entry['correlation']:.2f}; tilt error {entry['tilt_error_mrad']:.2f} mrad")
    if "verdict" not in summary:
        print("[6b] no 2c maps: not scored, no verdict")
    elif not summary["scan"]["approved"]:
        print("[6b] not the approved settings: extra information, no verdict")
    else:
        for name, verdict in summary["verdict"].items():
            if verdict is not None:
                print(f"[6b] {name}: {verdict if isinstance(verdict, str) else 'PASS' if verdict else 'FAIL'}")
    run.finish()


if __name__ == "__main__":
    main()
