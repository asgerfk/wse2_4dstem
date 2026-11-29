"""Task 5f — bending rigidity D of a single layer of a layered material, from its force field.

→ ``summary.json`` with D (q → 0, per direction and mean), the single layer's lattice constant
and every ripple's energies and fit. 05c uses it for the z prediction (a case's ``bending``).

    python scripts/05f_bending_rigidity.py bending/graphite.yaml
    python scripts/05f_bending_rigidity.py bending/wse2.yaml
"""
from __future__ import annotations

import dataclasses

from wse2_4dstem.cli import default_run_name, load_driver_config, parse_driver_args
from wse2_4dstem.relax import bending
from wse2_4dstem.relax.bending import BendingConfig
from wse2_4dstem.runs import start_run
from wse2_4dstem.sites import current_site


def main(argv: list[str] | None = None) -> None:
    args = parse_driver_args(__doc__, argv)
    cfg = load_driver_config(args, BendingConfig)
    site = current_site(args.site)
    run = start_run("bending", cfg, name=default_run_name(args), site=site, dry_run=args.dry_run)
    if args.dry_run:
        return

    result = bending.run(cfg, site, run.path("lammps"))
    run.write_json("summary.json", {**dataclasses.asdict(result), "anisotropy": result.anisotropy,
                                    "material": cfg.material, "forcefield": cfg.forcefield})
    print(f"[5f] {cfg.material} / {cfg.forcefield}: D = {result.d_eV:.3f} eV (q → 0; x/y anisotropy "
          f"{result.anisotropy:+.1e}), single layer a = {result.a_A:.5f} Å")
    for wave in result.ripples:
        print(f"     {wave.direction}  wavelength {wave.wavelength_A:6.1f} Å  D(q) = {wave.d_eV:7.3f} eV  "
              f"quartic share {100 * wave.quartic_share:4.1f} %  misfit {wave.fit_misfit:.0e}")
    run.finish()


if __name__ == "__main__":
    main()
