"""Task 2c — ground-truth maps from a relaxed twisted stack.

Interlayer spacing (vertical strain), local twist, dilation and stacking maps per layer /
interface → ``groundtruth.npz`` (data contract §3) + figures + summary numbers.

    python scripts/02c_groundtruth.py groundtruth/default.yaml --set structure=<path to relaxed.extxyz>
"""
from __future__ import annotations

from wse2_4dstem.cli import default_run_name, load_driver_config, parse_driver_args
from wse2_4dstem.groundtruth.fields import GroundTruthConfig, compute_all, save_maps
from wse2_4dstem.plotting.figures import groundtruth_depth_profile, groundtruth_overview
from wse2_4dstem.runs import start_run
from wse2_4dstem.structures.io import read_structure


def main(argv: list[str] | None = None) -> None:
    args = parse_driver_args(__doc__, argv)
    cfg = load_driver_config(args, GroundTruthConfig)
    if not cfg.structure:
        raise SystemExit("no input structure: pass --set structure=<path to a relaxed .extxyz>")

    run = start_run("groundtruth", cfg, name=default_run_name(args), site=args.site,
                    dry_run=args.dry_run)
    if args.dry_run:
        return

    atoms = read_structure(cfg.structure)
    if not atoms.info.get("relaxed"):
        print("[2c] note: this structure is not relaxed — all fields will be zero by construction")

    maps = compute_all(atoms, cfg)
    save_maps(maps, run.path("groundtruth.npz"))
    run.write_json("summary.json", maps.meta)
    groundtruth_overview(maps, run)

    summary = maps.meta["summary"]
    print(f"[2c] max |local twist| = {summary['max_abs_local_rotation_deg']:.3f}°, "
          f"max |dilation| = {summary['max_abs_dilation']:.2e}")
    for interface, (low, high) in zip(maps.meta["interfaces"], summary["interlayer_spacing_range_A"]):
        print(f"     interface {interface}-{interface + 1}: spacing {low:.3f}–{high:.3f} Å")
    profile = summary["depth_profile"]
    if profile:
        print("     depth profile (position in layers from the twisted interface):")
        rows = [(row["position"], f"layer {row['layer']}: twist std {row['local_rotation_std_deg']:.3f}°, "
                                  f"u_z std {row['vertical_displacement_std_A']:.4f} Å")
                for row in profile["layers"]]
        rows += [(row["position"], f"interface {row['interface']}-{row['interface'] + 1}: "
                                   f"spacing std {row['spacing_std_A']:.4f} Å")
                 for row in profile["interfaces"]]
        for position, text in sorted(rows):
            print(f"     {position:+5.1f}  {text}")
        groundtruth_depth_profile(profile, run)
    run.finish()


if __name__ == "__main__":
    main()
