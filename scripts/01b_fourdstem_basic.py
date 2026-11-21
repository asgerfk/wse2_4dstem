"""Task 1b — 4D-STEM of single-orientation WSe₂ (monolayer or 2H stack).

Outputs in the run directory: 4D patterns (zarr), virtual BF/ADF/HAADF images, CoM maps,
and a figure with example patterns. --dry-run also prints the predicted dataset size.

    python scripts/01b_fourdstem_basic.py fourdstem/monolayer_small_alpha.yaml
"""
from __future__ import annotations

import numpy as np

from wse2_4dstem.cli import default_run_name, load_driver_config, parse_driver_args
from wse2_4dstem.plotting.figures import fourdstem_overview
from wse2_4dstem.runs import start_run
from wse2_4dstem.sim import configure_device, fourdstem
from wse2_4dstem.structures.stacks import build_from_spec


def main(argv: list[str] | None = None) -> None:
    args = parse_driver_args(__doc__, argv)
    cfg = load_driver_config(args, fourdstem.FourDSTEMConfig)
    atoms = build_from_spec(cfg.structure)
    _, _, gpts = fourdstem.scan_region(atoms, cfg)
    print(f"{len(atoms)} atoms, scan {gpts[0]}x{gpts[1]}, predicted dataset "
          f"{fourdstem.estimate_size_bytes(cfg, atoms) / 1e9:.2f} GB")

    run = start_run("fourdstem", cfg, name=default_run_name(args), site=args.site,
                    seed=cfg.potential.seed, dry_run=args.dry_run)
    if args.dry_run:
        return
    print(f"[device] {configure_device(run.site, run)}")

    patterns = fourdstem.run_scan(atoms, cfg, run)
    images = fourdstem.virtual_images(patterns, cfg.detector.virtual)
    com_x, com_y = fourdstem.center_of_mass(patterns, cfg.energy_eV)

    np.savez_compressed(run.path("images.npz"), com_x=com_x, com_y=com_y, **images)
    run.write_json("summary.json", {
        "n_atoms": len(atoms),
        "scan_gpts": list(gpts),
        "pattern_shape": list(np.asarray(patterns.array).shape[-2:]),
        "virtual_detectors": {name: [float(image.min()), float(image.max())]
                              for name, image in images.items()},
        "com_range_mrad": [float(com_x.min()), float(com_x.max()),
                           float(com_y.min()), float(com_y.max())],
    })
    fourdstem_overview(patterns, images, (com_x, com_y), run)
    run.finish()


if __name__ == "__main__":
    main()
