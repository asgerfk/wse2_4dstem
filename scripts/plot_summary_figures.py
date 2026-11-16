"""Summary figures of the relaxation results (force field, reconstruction vs angle and depth,
substrate, per-layer displacements), one PNG per figure.

    python scripts/plot_summary_figures.py --data ../wse2_data --extra data --out figures/summary

`--data` holds the HPC runs (forcefield_check/, relax/, groundtruth/); `--extra` holds 2c runs
made locally (substrate and free-cell runs). The newest run of each name is used.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from wse2_4dstem.plotting.figures import (ANTIPARALLEL_COLOUR, PARALLEL_COLOUR, colormap,
                                          layer_displacements)
from wse2_4dstem.plotting.style import apply_style

INTERFACES = {"par": ("parallel (R-type)", PARALLEL_COLOUR, "o"),
              "anti": ("antiparallel (H-type)", ANTIPARALLEL_COLOUR, "s")}


def newest(roots: list[str], task: str, name: str, filename: str) -> str:
    hits = [path for root in roots for path in glob.glob(os.path.join(root, task, f"{name}_2026*", filename))
            if os.path.basename(os.path.dirname(path)).startswith(f"{name}_2026")]
    if not hits:
        raise FileNotFoundError(f"no {task}/{name}_*/{filename} under {roots}")
    return max(hits, key=lambda path: os.path.basename(os.path.dirname(path)))


def summary(roots, name) -> dict:
    with open(newest(roots, "groundtruth", name, "summary.json"), encoding="utf-8") as handle:
        return json.load(handle)


def domain_untwist(roots, name) -> float:
    """Share of the twist removed inside the low-energy domains: (φ_bottom − φ_top)/θ, medians
    over grid points whose interlayer spacing is within 0.02 Å of its minimum."""
    data = np.load(newest(roots, "groundtruth", name, "groundtruth.npz"))
    meta = json.loads(str(data["meta"]))
    twisted = meta["summary"]["twisted_interface"]
    spacing = data["field__interlayer_spacing"][meta["interfaces"].index(twisted)]
    rotation = data["field__local_rotation"]
    lower, upper = meta["layers"].index(twisted), meta["layers"].index(twisted + 1)
    domains = spacing < np.nanmin(spacing) + 0.02
    return float((np.nanmedian(rotation[lower][domains]) - np.nanmedian(rotation[upper][domains]))
                 / meta["structure_info"]["theta_actual"])


def save(fig, out, name):
    import matplotlib.pyplot as plt
    path = os.path.join(out, name)
    fig.savefig(path)
    plt.close(fig)
    print(f"  -> {path}")


def new_figure(width=5.2, height=3.4):
    import matplotlib.pyplot as plt
    apply_style()
    return plt.subplots(figsize=(width, height), layout="constrained")


def titles(fig, axis, title, subtitle):
    fig.suptitle(title, fontsize=10, fontweight="bold")
    axis.set_title(subtitle, fontsize=8, color="#52514e")


def locality(roots, out):
    """Twist spread per layer and spacing spread per interface vs distance, 6+6 at 1°."""
    for quantity, rows, key, ylabel, name, title in (
        ("twist", "layers", "local_rotation_std_deg", "local twist spread, std (°)",
         "01_locality_twist.png", "In-plane reconstruction decays away from the twisted interface"),
        ("spacing", "interfaces", "spacing_std_A", "interlayer spacing spread, std (Å)",
         "02_locality_spacing.png", "Interlayer-spacing modulation is confined to the twisted interface"),
    ):
        fig, axis = new_figure()
        for tag, (label, colour, marker) in INTERFACES.items():
            profile = summary(roots, f"{tag}_6p6_1deg")["summary"]["depth_profile"][rows]
            position = np.array([row["position"] for row in profile])
            value = np.array([row[key] for row in profile])
            text = label
            if quantity == "twist":                       # exponential decay length, both sides together
                slope = np.polyfit(np.abs(position), np.log(value), 1)[0]
                text += f" — decay length {-1 / slope:.1f} layers"
            axis.plot(position, value, marker=marker, color=colour, linewidth=2, markersize=6,
                      markeredgecolor="white", markeredgewidth=1, label=text)
        axis.set_yscale("log")
        axis.axvline(0.0, color="#52514e", linestyle="--", linewidth=1)
        axis.text(0.12, np.sqrt(np.prod(axis.get_ylim())), "twisted interface", fontsize=7,
                  color="#52514e", rotation=90, va="center")
        axis.set_xlabel("position relative to the twisted interface (layers)")
        axis.set_ylabel(ylabel)
        axis.legend(loc="lower center" if quantity == "twist" else "upper left")
        titles(fig, axis, title, "6+6 layers, θ = 0.99°, free-standing, relaxed with sw/mod + ilp/tmd")
        save(fig, out, name)


def thickness(roots, out):
    fig, axis = new_figure()
    for tag, (label, colour, marker) in INTERFACES.items():
        n_values, spreads = [], []
        for n in (1, 2, 4, 6):
            profile = summary(roots, f"{tag}_{n}p{n}_1deg")["summary"]["depth_profile"]["layers"]
            spreads.append(max(row["local_rotation_std_deg"] for row in profile))
            n_values.append(n)
        axis.plot(n_values, spreads, marker=marker, color=colour, linewidth=2, markersize=6,
                  markeredgecolor="white", markeredgewidth=1, label=label)
    axis.set_xticks([1, 2, 4, 6])
    axis.set_xlabel("layers on each side of the twisted interface (N in N+N)")
    axis.set_ylabel("local twist spread at the interface layer (°)")
    axis.set_ylim(bottom=0)
    axis.legend(loc="lower left")
    titles(fig, axis, "Interface reconstruction saturates from about 4 layers per side",
           "θ = 0.99°, free-standing; a bilayer (1+1) reconstructs 25–38 % more than 6+6")
    save(fig, out, "03_thickness_saturation.png")


def onset(roots, out):
    fig, axis = new_figure()
    for tag, (label, colour, marker) in INTERFACES.items():
        angles, fractions = [], []
        for angle in ("0p5", "1", "2", "3"):
            name = f"{tag}_1p1_{angle}deg"
            angles.append(summary(roots, name)["structure_info"]["theta_actual"])
            fractions.append(100 * domain_untwist(roots, name))
        axis.plot(angles, fractions, marker=marker, color=colour, linewidth=2, markersize=6,
                  markeredgecolor="white", markeredgewidth=1, label=label)
    axis.set_xlabel("twist angle θ (°)")
    axis.set_ylabel("twist removed inside the domains (%)")
    axis.set_ylim(0, 100)
    axis.legend(loc="upper right")
    titles(fig, axis, "Domains untwist progressively as the twist angle decreases",
           "bilayer (1+1), free-standing; 100 % = domains rotated back to perfect stacking")
    save(fig, out, "04_onset_vs_angle.png")


def maps(roots, out):
    import matplotlib.pyplot as plt
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 4.6), layout="constrained")
    fields = []
    for tag in INTERFACES:
        data = np.load(newest(roots, "groundtruth", f"{tag}_1p1_0p5deg_sub0p2", "groundtruth.npz"))
        fields.append((tag, data["x"] / 10, data["y"] / 10, data["field__interlayer_spacing"][0]))
    low = min(np.nanmin(field) for *_, field in fields)
    high = max(np.nanmax(field) for *_, field in fields)
    for axis, (tag, x, y, field) in zip(axes, fields):
        image = axis.imshow(field, origin="lower", extent=(x[0], x[-1], y[0], y[-1]),
                            cmap=colormap("sequential"), vmin=low, vmax=high)
        axis.set_title(INTERFACES[tag][0], fontsize=9)
        axis.set_xlabel("x (nm)")
        axis.grid(False)
    axes[0].set_ylabel("y (nm)")
    fig.colorbar(image, ax=axes, shrink=0.8, label="interlayer spacing (Å)")
    fig.suptitle("Relaxed moiré at θ = 0.5°: triangular (parallel) vs hexagonal (antiparallel) domains\n"
                 "bilayer on SiNₓ (adhesion 0.2 J/m²); light = low-energy domains, dark = domain walls and high-energy spots",
                 fontsize=9)
    save(fig, out, "05_spacing_maps_0p5deg.png")


def buckling(roots, out):
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 4.6), layout="constrained")
    panels = [("anti_1p1_0p5deg", "free-standing"), ("anti_1p1_0p5deg_sub0p2", "on SiNₓ (0.2 J/m²)")]
    fields = []
    for name, label in panels:
        data = np.load(newest(roots, "groundtruth", name, "groundtruth.npz"))
        uz = data["field__displacement"][0, 2]
        fields.append((label, data["x"] / 10, data["y"] / 10, uz - np.nanmean(uz)))
    limit = max(np.nanmax(np.abs(field)) for *_, field in fields)
    for axis, (label, x, y, field) in zip(axes, fields):
        image = axis.imshow(field, origin="lower", extent=(x[0], x[-1], y[0], y[-1]),
                            cmap=colormap("diverging"), norm=TwoSlopeNorm(0.0, -limit, limit))
        axis.set_title(f"{label}: std {np.nanstd(field):.2f} Å", fontsize=9)
        axis.set_xlabel("x (nm)")
        axis.grid(False)
    axes[0].set_ylabel("y (nm)")
    fig.colorbar(image, ax=axes, shrink=0.8, label="out-of-plane displacement of the bottom layer (Å)")
    fig.suptitle("The SiNₓ membrane suppresses out-of-plane buckling of the domain walls\n"
                 "antiparallel bilayer, θ = 0.5°; in-plane reconstruction is unchanged (within ~2 %)",
                 fontsize=9)
    save(fig, out, "06_buckling_vs_substrate.png")


def forcefield(roots, out):
    from wse2_4dstem.relax.forcefields import load_forcefield
    from wse2_4dstem.relax.validation import compare_to_reference

    paths = [path for root in roots for path in
             glob.glob(os.path.join(root, "forcefield_check", "*", "forcefield_check.json"))]
    latest = max(paths, key=lambda path: os.path.basename(os.path.dirname(path)).rsplit("_", 1)[-1])
    with open(latest, encoding="utf-8") as handle:
        check = json.load(handle)
    for curve in check["curves"].values():
        curve.setdefault("n_formula_units", 2)
    reference = load_forcefield("swmod_ilp_wse2").validation
    table = compare_to_reference(check["curves"], reference, check["lattice"]["e_min_eV"])
    order = [("AA′ / 2H", "antiparallel_2H"), ("AB / 3R", "parallel_MX"), ("AB′ (M over M)", "antiparallel_MM"),
             ("A′B (X over X)", "antiparallel_XX"), ("AA", "parallel_AA")]

    fig, axis = new_figure(5.6, 3.4)
    x = np.arange(len(order))
    low = [table[name]["dE_range"][0] for _, name in order]
    high = [table[name]["dE_range"][1] for _, name in order]
    axis.vlines(x, low, high, color="#9ec5f4", linewidth=8, label="DFT range (RPA, DFT-D2, vdW-DF, PBEsol)")
    axis.plot(x, [table[name]["dE_reference"] for _, name in order], "o", color=PARALLEL_COLOUR,
              markersize=7, markeredgecolor="white", label="RPA")
    axis.plot(x, [table[name]["dE_forcefield"] for _, name in order], "D", color=ANTIPARALLEL_COLOUR,
              markersize=6, markeredgecolor="white", label="force field (sw/mod + ilp/tmd)")
    axis.set_xticks(x, [label for label, _ in order])
    axis.set_ylabel("energy relative to 2H (meV per formula unit)")
    axis.legend(loc="upper left")
    titles(fig, axis, "The force field's stacking energies are ~45–70 % of RPA",
           "bilayer WSe₂ at each stacking's equilibrium spacing; DFT values: He et al., PRB 89, 075409 (2014)")
    save(fig, out, "07_forcefield_vs_dft.png")


def layers(roots, out):
    from wse2_4dstem.structures.io import read_structure
    for tag in INTERFACES:
        atoms = read_structure(newest(roots, "relax", f"{tag}_6p6_1deg", "relaxed.extxyz"))
        layer_displacements(atoms, [6, 7, 9, 11], os.path.join(out, f"08_layers_inplane_{tag}_6p6_1deg.png"),
                            title=f"{INTERFACES[tag][0]} 6+6, θ = 0.99°: in-plane relaxation per layer (W atoms)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    parser.add_argument("--extra", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    roots = [args.data] + ([args.extra] if args.extra else [])
    os.makedirs(args.out, exist_ok=True)
    for make in (locality, thickness, onset, maps, buckling, forcefield, layers):
        make(roots, args.out)


if __name__ == "__main__":
    main()
