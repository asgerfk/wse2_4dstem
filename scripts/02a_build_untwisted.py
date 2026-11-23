"""Task 2a (reference) — build an untwisted N+N stack in the supercell of a twisted run.

Writes ``structure.extxyz`` (data contract §1) for 02b, then 04a and 04d as for a twisted stack.

    python scripts/02a_build_untwisted.py untwisted/default.yaml --set stacking=XM
"""
from __future__ import annotations

from wse2_4dstem.cli import default_run_name, load_driver_config, parse_driver_args
from wse2_4dstem.runs import start_run
from wse2_4dstem.structures.io import write_structure
from wse2_4dstem.structures.untwisted import (UntwistedStackConfig, build_untwisted_stack,
                                              measure_stacking, validate_config)


def main(argv: list[str] | None = None) -> None:
    args = parse_driver_args(__doc__, argv)
    cfg = load_driver_config(args, UntwistedStackConfig)
    validate_config(cfg)
    run = start_run("twisted", cfg, name=default_run_name(args), site=args.site, dry_run=args.dry_run)
    if args.dry_run:
        return
    atoms = build_untwisted_stack(cfg)
    path = write_structure(atoms, run.path("structure.extxyz"))
    run.write_json("summary.json", {"structure": str(path), "n_atoms": len(atoms), "stacking_requested": cfg.stacking,
                                    "stacking_measured": measure_stacking(atoms), "a_used_A": atoms.info["a_used"]})
    run.finish()


if __name__ == "__main__":
    main()
