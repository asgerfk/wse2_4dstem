"""Task 5c — how far a twist relaxation reaches into graphite, diamond (and WSe2), against θ.

Reads 2c ground-truth runs (+ 5b elastic constants for the prediction) → ``summary.json``
(per case and block: w_j, depth in layers / Å / moiré periods, decay lengths, prediction)
+ figures ``depth_profiles.png``, ``decay_vs_theta.png``, ``interface.png``. With
``vertical: true`` (task 5e) also the z displacement and ``vertical_profiles.png``.
A case with ``bending`` (a 5f run, task 5f) also gets a z prediction with the layers' bending
rigidity.

    python scripts/05c_depth_comparison.py depth_comparison/carbon.yaml
    python scripts/05c_depth_comparison.py depth_comparison/wse2_check.yaml   # laptop, existing runs
    python scripts/05c_depth_comparison.py depth_comparison/vertical.yaml     # laptop, z displacement
"""
from __future__ import annotations

from pathlib import Path

from wse2_4dstem.analysis.depth_comparison import DepthComparisonConfig, compare
from wse2_4dstem.cli import default_run_name, load_driver_config, parse_driver_args
from wse2_4dstem.config import REPO_ROOT
from wse2_4dstem.plotting.figures import depth_comparison, vertical_depth
from wse2_4dstem.runs import start_run
from wse2_4dstem.sites import current_site


def _fmt(value: float | None, digits: int = 2) -> str:
    return "  -  " if value is None else f"{value:.{digits}f}"


def main(argv: list[str] | None = None) -> None:
    args = parse_driver_args(__doc__, argv)
    cfg = load_driver_config(args, DepthComparisonConfig)
    site = current_site(args.site)
    run = start_run("depth_comparison", cfg, name=default_run_name(args), site=site, dry_run=args.dry_run)
    if args.dry_run:
        return

    base = site.data_path() if cfg.results is None else (REPO_ROOT / cfg.results).resolve()
    summary = compare(cfg, base)
    run.write_json("summary.json", summary)
    depth_comparison(summary, run)

    print("[5c] label                       w1     w1 pred   decay one-step / fit (layers)   fit (A)")
    for case in summary["cases"]:
        block = case["blocks"]["bottom"]
        prediction = block["predicted_spectral"] or block["predicted_first_harmonic"]
        w1 = block["w"][1] if len(block["w"]) > 1 else None
        p1 = prediction[1] if prediction and len(prediction) > 1 else None
        print(f"     {case['label']:<26s} {_fmt(w1, 3)}  {_fmt(p1, 3)}     "
              f"{_fmt(block['decay_one_step_layers'])} / {_fmt(block['decay_fit_layers'])}"
              f"                  {_fmt(block['decay_fit_A'])}")
    if cfg.vertical:
        vertical_depth(summary, run)
        print(f"[5c] z displacement, outer layer of each block (w_z relative to layer {cfg.vertical_reference})")
        print("     label                      block    w_z   predicted   + bending   rms z (A): layer 0   outer   predicted")
        for case in summary["cases"]:
            for name, block in case["blocks"].items():
                z = block["vertical"]
                w_pred, rms_pred = (values[-1] if values else None for values in (z["predicted_w_z"], z["predicted_rms_A"]))
                w_bending = (z.get("predicted_w_z_bending") or [None])[-1]
                print(f"     {case['label']:<26s} {name:<6s} {_fmt(z['w_z'][-1], 3)}   {_fmt(w_pred, 3)}       {_fmt(w_bending, 3)}"
                      f"                 {z['rms_A'][0]:.4f}  {z['rms_A'][-1]:.4f}   {_fmt(rms_pred, 4)}")
    run.finish()


if __name__ == "__main__":
    main()
