"""Task 2 (before 2b) — validate a force field for twisted WSe₂.

1. Monolayer equilibrium lattice constant → put into the force field's YAML
   (``lattice_constant_A``); the twisted builder uses it.
2. Interlayer distance + energy per high-symmetry stacking vs DFT reference values.
Needs LAMMPS (run on the HPC or wherever ``site.lammps_cmd`` is set).

    python scripts/02_forcefield_check.py forcefield_check/default.yaml --site dtu_hpc
"""
from __future__ import annotations

from wse2_4dstem.cli import default_run_name, load_driver_config, parse_driver_args
from wse2_4dstem.materials import load_material
from wse2_4dstem.plotting.figures import forcefield_check
from wse2_4dstem.relax import validation
from wse2_4dstem.relax.forcefields import load_forcefield
from wse2_4dstem.relax.lammps import check_lammps_build
from wse2_4dstem.runs import start_run
from wse2_4dstem.sites import current_site


def _compare(row: dict, key: str, fmt: str) -> str:
    """'FF vs reference [min–max]' for one quantity of a `compare_to_reference` row."""
    value = row[f"{key}_forcefield"]
    if row[f"{key}_reference"] is None:
        return f"{value:{fmt}} (no reference)"
    low, high = row[f"{key}_range"]
    return f"{value:{fmt}} vs {row[f'{key}_reference']:{fmt}} [{low:{fmt}}..{high:{fmt}}]"


def main(argv: list[str] | None = None) -> None:
    args = parse_driver_args(__doc__, argv)
    cfg = load_driver_config(args, validation.ForceFieldCheckConfig)
    site = current_site(args.site)
    run = start_run("forcefield_check", cfg, name=default_run_name(args), site=site,
                    dry_run=args.dry_run)
    if args.dry_run:
        return

    material = load_material(cfg.material)
    ff = load_forcefield(cfg.forcefield)
    check_lammps_build(ff, site)

    lattice = validation.monolayer_lattice_constant(
        cfg.forcefield, material, cfg.a_scan_A, site, run.path("lammps", "lattice"))
    print(f"[2] monolayer minimum at a = {lattice['a_min_A']:.4f} Å "
          f"(experimental {material.a_A} Å) — write this into "
          f"configs/forcefields/{cfg.forcefield}.yaml as lattice_constant_A")

    curves = validation.interlayer_binding_curves(
        cfg.forcefield, material, lattice["a_min_A"], cfg.spacing_scan_A,
        site, run.path("lammps", "spacing"))
    table = validation.compare_to_reference(curves, ff.validation, lattice["e_min_eV"])
    print(f"     reference: {ff.validation.get('reference_method', 'none')} "
          f"(range over methods in brackets); energies in meV per formula unit")
    for name, row in sorted(table.items(), key=lambda item: item[1]["energy_rank"]):
        print(f"     {name:16s} d {_compare(row, 'd', '.3f')} Å   "
              f"dE {_compare(row, 'dE', '.1f')}   Eb {_compare(row, 'Eb', '.1f')}   "
              f"rank {row['energy_rank']}")

    run.write_json("forcefield_check.json",
                   {"lattice": lattice, "curves": curves, "comparison": table})
    forcefield_check(lattice, curves, run)
    run.finish()


if __name__ == "__main__":
    main()
