"""Task 4a — 4D-STEM of a relaxed twisted (moiré) cell, optionally on a SiNx membrane.

Reads a relaxed structure from 02b; writes the 4D patterns (zarr), virtual images, CoM maps,
a summary with the cost figures and the source structure (so results can be compared with its
02c ground-truth maps), and an overview figure. --dry-run prints the predicted cost only.

    python scripts/04a_fourdstem_moire.py fourdstem_moire/small_alpha.yaml --set structure=<relaxed.extxyz> --dry-run
"""
from __future__ import annotations

import numpy as np

from wse2_4dstem.cli import default_run_name, load_driver_config, parse_driver_args
from wse2_4dstem.plotting.figures import fourdstem_overview
from wse2_4dstem.runs import start_run
from wse2_4dstem.sim import configure_device, fourdstem, moire
from wse2_4dstem.structures.io import read_structure


def main(argv: list[str] | None = None) -> None:
    args = parse_driver_args(__doc__, argv)
    cfg = load_driver_config(args, moire.MoireFourDSTEMConfig)
    if not cfg.structure:
        raise SystemExit("no input structure: pass --set structure=<path to a 02b relaxed.extxyz>")

    source = read_structure(cfg.structure)
    if not source.info.get("relaxed"):
        print("[4a] note: this structure is not relaxed")
    atoms = moire.apply_specimen_tilt(moire.assemble(moire.prepare_cell(source), cfg.membrane), cfg.tilt)
    cost = moire.estimate_cost(atoms, cfg)
    print("[4a] " + ", ".join(f"{key} {value}" for key, value in cost.items()))

    run = start_run("fourdstem_moire", cfg, name=default_run_name(args), site=args.site,
                    seed=cfg.potential.seed, dry_run=args.dry_run)
    if args.dry_run:
        return
    print(f"[device] {configure_device(run.site, run)}")

    patterns = moire.run_moire_scan(atoms, cfg, run)
    images = fourdstem.virtual_images(patterns, cfg.detector.virtual)
    com_x, com_y = fourdstem.center_of_mass(patterns, cfg.energy_eV)
    np.savez_compressed(run.path("images.npz"), com_x=com_x, com_y=com_y, **images)
    # a_used: at θ = 0 the lattice constant cannot be recovered from moire_period_A
    run.write_json("summary.json", {
        "structure": cfg.structure,
        "structure_info": {key: source.info[key] for key in
                           ("material", "n_bottom", "n_top", "interface", "theta_actual", "a_used",
                            "moire_period_A", "relaxed", "forcefield", "stacking") if key in source.info},
        # specimen_tilt_mrad / tilt_pivot_A only for tilted runs (older runs: untilted)
        "frame": {**{key: atoms.info[key] for key in
                     ("frame_rotation_deg", "orthogonalisation_shear", "flipped_about_x")},
                  **{key: atoms.info[key] for key in ("specimen_tilt_mrad", "tilt_pivot_A") if key in atoms.info}},
        "cost": cost,
        "com_range_mrad": [float(com_x.min()), float(com_x.max()),
                           float(com_y.min()), float(com_y.max())],
    })
    fourdstem_overview(patterns, images, (com_x, com_y), run)
    run.finish()


if __name__ == "__main__":
    main()
