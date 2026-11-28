"""Task 2a — build a rigid twisted stack (bottom 2H block + top 2H block rotated by θ).

Writes ``structure.extxyz`` (data contract §1) and prints θ_actual, atom count and cell size.
For structures that will be relaxed, set ``a_from_forcefield`` so the lattice constant matches
the force field.

    python scripts/02a_build_twisted.py twisted/example_2p2_antiparallel_2deg.yaml
    python scripts/02a_build_twisted.py twisted/example_2p2_antiparallel_2deg.yaml --set theta_deg=1.0
"""
from __future__ import annotations

import numpy as np

from wse2_4dstem.cli import default_run_name, load_driver_config, parse_driver_args
from wse2_4dstem.materials import load_material
from wse2_4dstem.plotting.figures import structure_topview
from wse2_4dstem.runs import start_run
from wse2_4dstem.structures.commensurate import moire_period_A, nearest_commensurate
from wse2_4dstem.structures.io import write_structure
from wse2_4dstem.structures.twisted import (TwistedStackConfig, build_twisted_stack,
                                            measure_interface, measure_twist_deg, n_atoms_per_site)


def main(argv: list[str] | None = None) -> None:
    args = parse_driver_args(__doc__, argv)
    cfg = load_driver_config(args, TwistedStackConfig)

    cell = nearest_commensurate(cfg.theta_deg, cfg.r)
    material = load_material(cfg.material)
    n_atoms = n_atoms_per_site(material, cfg.n_bottom + cfg.n_top) * cell.n_sites_per_layer
    print(f"nearest commensurate angle for r={cfg.r}: {cell.theta_deg:.4f}° "
          f"(requested {cfg.theta_deg}°), m={cell.m}, {n_atoms} atoms, "
          f"moiré period {moire_period_A(cell.theta_deg, cfg.a_A or material.a_A):.1f} Å")

    run = start_run("twisted", cfg, name=default_run_name(args), site=args.site, dry_run=args.dry_run)
    if args.dry_run:
        return

    atoms = build_twisted_stack(cfg)
    path = write_structure(atoms, run.path("structure.extxyz"))
    interface_layer = cfg.n_bottom - 1
    run.write_json("summary.json", {
        "structure": str(path),
        "n_atoms": len(atoms),
        "theta_actual_deg": atoms.info["theta_actual"],
        "theta_measured_deg": measure_twist_deg(atoms, interface_layer, interface_layer + 1),
        "interface_requested": cfg.interface,
        "interface_measured": measure_interface(atoms),
        "moire_period_A": atoms.info["moire_period_A"],
        "a_used_A": atoms.info["a_used"],
        "cell": np.asarray(atoms.cell).tolist(),
    })
    structure_topview(atoms, run)
    run.finish()


if __name__ == "__main__":
    main()
