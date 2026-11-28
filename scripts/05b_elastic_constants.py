"""Task 5b — lattice constant and shear constants C66, C44 of a force field (relaxed ions).

→ ``summary.json`` with a, d, C66, C44, √(C66/C44) and the E(γ) curves, + ``shear_fits.png``.
Write the lattice constant into the force-field YAML before building structures to relax.

    python scripts/05b_elastic_constants.py elastic/graphite.yaml
    python scripts/05b_elastic_constants.py elastic/diamond.yaml
"""
from __future__ import annotations

import dataclasses

from wse2_4dstem.cli import default_run_name, load_driver_config, parse_driver_args
from wse2_4dstem.plotting.figures import elastic_fits
from wse2_4dstem.relax import elastic
from wse2_4dstem.relax.elastic import ElasticConfig
from wse2_4dstem.runs import start_run
from wse2_4dstem.sites import current_site


def main(argv: list[str] | None = None) -> None:
    args = parse_driver_args(__doc__, argv)
    cfg = load_driver_config(args, ElasticConfig)
    site = current_site(args.site)
    run = start_run("elastic", cfg, name=default_run_name(args), site=site, dry_run=args.dry_run)
    if args.dry_run:
        return

    result = elastic.run(cfg, site, run.path("lammps"))
    run.write_json("summary.json", {**dataclasses.asdict(result), "anisotropy": result.anisotropy,
                                    "material": cfg.material, "forcefield": cfg.forcefield})
    elastic_fits(result, run)
    print(f"[5b] {cfg.material} / {cfg.forcefield}: a = {result.a_A:.5f} Å, d = {result.d_A:.5f} Å "
          f"(cell aspect {result.aspect_check:+.1e})")
    print(f"     C66 = {result.c66_GPa:.2f} GPa, C44 = {result.c44_GPa:.3f} GPa, "
          f"sqrt(C66/C44) = {result.anisotropy:.3f}; fit residuals xy {result.fit_residual['xy']:.1e}, "
          f"xz {result.fit_residual['xz']:.1e}")
    print(f"     -> set lattice_constant_A: {result.a_A:.5f} in configs/forcefields/{cfg.forcefield}.yaml")
    run.finish()


if __name__ == "__main__":
    main()
