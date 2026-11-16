"""Task 2b — relax a twisted stack with LAMMPS (normally on the HPC).

Reads a rigid structure from 2a, writes ``relaxed.extxyz`` (data contract §1, relaxed=True)
plus the LAMMPS input/log in ``lammps/``.

    python scripts/02b_relax.py relax/default.yaml --set structure=<path to structure.extxyz> --site dtu_hpc
"""
from __future__ import annotations

import numpy as np

from wse2_4dstem.cli import default_run_name, load_driver_config, parse_driver_args
from wse2_4dstem.relax.lammps import RelaxConfig, relax
from wse2_4dstem.runs import start_run
from wse2_4dstem.sites import current_site
from wse2_4dstem.structures.io import read_structure, write_structure
from wse2_4dstem.structures.twisted import minimum_image_xy


def main(argv: list[str] | None = None) -> None:
    args = parse_driver_args(__doc__, argv)
    cfg = load_driver_config(args, RelaxConfig)
    if not cfg.structure:
        raise SystemExit("no input structure: pass --set structure=<path to a 02a structure.extxyz>")
    site = current_site(args.site)
    run = start_run("relax", cfg, name=default_run_name(args), site=site, dry_run=args.dry_run)
    if args.dry_run:
        return

    atoms = read_structure(cfg.structure)
    relaxed = relax(atoms, cfg, site, workdir=run.path("lammps"))
    path = write_structure(relaxed, run.path("relaxed.extxyz"))
    # minimum image: relaxation can wrap an atom across the boundary, which would otherwise
    # look like a displacement of a whole cell edge
    offset = relaxed.get_positions() - relaxed.arrays["positions_rigid"]
    displacement = np.column_stack([minimum_image_xy(offset[:, :2], relaxed.cell), offset[:, 2]])
    run.write_json("summary.json", {
        "structure": str(path),
        "forcefield": relaxed.info["forcefield"],
        "final_energy_eV": relaxed.info.get("final_energy_eV"),
        "final_fmax_eV_per_A": relaxed.info.get("final_fmax_eV_per_A"),
        "inplane_stress_N_per_m": [relaxed.info.get(f"stress_{c}_N_per_m") for c in ("xx", "yy", "xy")],
        "inplane_area_strain": relaxed.info.get("inplane_area_strain"),
        "fix_inplane_cell": cfg.protocol.fix_inplane_cell,
        "max_displacement_A": float(abs(displacement).max()),
    })
    run.finish()


if __name__ == "__main__":
    main()
