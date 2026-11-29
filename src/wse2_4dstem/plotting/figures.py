"""Standard figures for the drivers (kept out of the driver scripts, which stay thin)."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from wse2_4dstem.plotting.style import figure

if TYPE_CHECKING:
    from ase import Atoms

    from wse2_4dstem.groundtruth.fields import GroundTruthMaps
    from wse2_4dstem.runs import Run


def _close(fig, path) -> None:
    import matplotlib.pyplot as plt

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"  -> {path}")


def fourdstem_overview(patterns, images: dict[str, np.ndarray],
                       com: tuple[np.ndarray, np.ndarray], run: "Run") -> None:
    """Example diffraction patterns, virtual images and the centre-of-mass maps."""
    import matplotlib
    matplotlib.use("Agg")

    array = np.asarray(patterns.array)
    corner, centre = array[0, 0], array[array.shape[0] // 2, array.shape[1] // 2]

    panels = [("pattern at scan (0,0)", corner), ("pattern at scan centre", centre)]
    panels += [(f"virtual {name}", image) for name, image in images.items()]
    panels += [("CoM x (mrad)", com[0]), ("CoM y (mrad)", com[1])]

    columns = min(4, len(panels))
    rows = (len(panels) + columns - 1) // columns
    fig, axes = figure(width_frac=1.0, aspect=0.32 * rows, ncols=columns, nrows=rows, squeeze=False)
    for axis, (title, data) in zip(axes.flat, panels):
        image = np.log1p(data / max(data.max(), 1e-30) * 1e3) if "pattern" in title else data
        axis.imshow(np.asarray(image).T, origin="lower", cmap="inferno" if "pattern" in title else "viridis")
        axis.set_title(title)
        axis.set_xticks([])
        axis.set_yticks([])
    for axis in axes.flat[len(panels):]:
        axis.axis("off")
    _close(fig, run.path("overview.png"))


def bragg_overview(fit: dict[str, Any], run: "Run") -> None:
    """Bragg interferometry (4b): summed {1,0} disk intensity, fit residual, and the
    reconstruction part |U − rigid twist − mean| of the fit and of the 2c references, plus the
    error |U − U_2c| at the interface. Scan grid, x to the right."""
    import matplotlib
    matplotlib.use("Agg")

    def reconstruction(u: np.ndarray) -> np.ndarray:
        part = u - fit["u_rigid_structure"]
        part = part - part.reshape(2, -1).mean(axis=1)[:, None, None]
        return np.linalg.norm(part, axis=0)

    family = np.asarray(fit["family"]).astype(str)
    intensity = fit["intensity"][family == "10"]
    panels = [("{1,0} disks / mean", (intensity / intensity.mean(axis=(1, 2), keepdims=True)).mean(axis=0)),
              ("fit residual (rel.)", fit["residual"])]
    aligned_key = "u_aligned__interface"
    fitted = fit[aligned_key] if aligned_key in fit else fit["u_structure"]
    panels.append(("fit: |U − rigid| (Å)", reconstruction(fitted)))
    for name in ("interface", "block_mean"):
        if f"u_groundtruth__{name}" in fit:
            panels.append((f"2c {name}: |U − rigid| (Å)", reconstruction(fit[f"u_groundtruth__{name}"])))
    if aligned_key in fit:
        panels.append(("|U − U_2c interface| (Å)",
                       np.linalg.norm(fit[aligned_key] - fit["u_groundtruth__interface"], axis=0)))

    columns = min(3, len(panels))
    rows = (len(panels) + columns - 1) // columns
    fig, axes = figure(width_frac=1.0, aspect=0.33 * rows, ncols=columns, nrows=rows, squeeze=False)
    shared = [index for index, (title, _) in enumerate(panels) if "rigid" in title]
    vmax = max(float(np.nanmax(panels[index][1])) for index in shared) if shared else None
    for index, (axis, (title, data)) in enumerate(zip(axes.flat, panels)):
        limits = {"vmin": 0.0, "vmax": vmax} if index in shared else {}
        image = axis.imshow(np.asarray(data).T, origin="lower", cmap=colormap("sequential"), **limits)
        axis.set_title(title)
        axis.set_xticks([])
        axis.set_yticks([])
        fig.colorbar(image, ax=axis, fraction=0.046)
    for axis in axes.flat[len(panels):]:
        axis.axis("off")
    _close(fig, run.path("bragg_overview.png"))


def structure_topview(atoms: "Atoms", run: "Run", name: str = "structure_topview.png") -> None:
    """Top view of a (twisted) structure, metal atoms coloured by layer."""
    import matplotlib
    matplotlib.use("Agg")

    from wse2_4dstem.structures import LAYER, SUBLAYER, SUBLAYER_METAL

    positions = atoms.get_positions()
    layers = np.asarray(atoms.arrays[LAYER])
    metals = np.asarray(atoms.arrays[SUBLAYER]) == SUBLAYER_METAL

    fig, axis = figure(width_frac=0.6, aspect=1.0)
    for layer in sorted(set(layers.tolist())):
        mask = metals & (layers == layer)
        axis.plot(positions[mask, 0], positions[mask, 1], "o", markersize=1.2,
                  label=f"layer {layer}", alpha=0.8)
    axis.set_aspect("equal")
    axis.set_xlabel("x (Å)")
    axis.set_ylabel("y (Å)")
    axis.set_title(f"θ = {atoms.info.get('theta_actual', 0):.3f}°, {atoms.info.get('interface', '?')}")
    axis.legend(markerscale=4, ncol=2)
    _close(fig, run.path(name))


def groundtruth_overview(maps: "GroundTruthMaps", run: "Run") -> None:
    """Interlayer spacing, local twist and dilation at the twisted interface."""
    import matplotlib
    matplotlib.use("Agg")

    interface = maps.meta["summary"].get("twisted_interface")
    interfaces = maps.meta["interfaces"]
    index = interfaces.index(interface) if interface in interfaces else 0
    layer_index = maps.meta["layers"].index(interface) if interface in maps.meta["layers"] else 0

    panels = []
    if maps.fields["interlayer_spacing"].size:
        panels.append(("interlayer spacing (Å)", maps.fields["interlayer_spacing"][index]))
    panels.append(("local twist (°)", maps.fields["local_rotation"][layer_index]))
    panels.append(("dilation", maps.fields["dilation"][layer_index]))
    if maps.fields["stacking"].size:
        panels.append(("stacking (a1 fraction)", maps.fields["stacking"][index][0]))

    fig, axes = figure(width_frac=1.0, aspect=0.3, ncols=len(panels), squeeze=False)
    for axis, (title, data) in zip(axes.flat, panels):
        image = axis.imshow(np.asarray(data), origin="lower", cmap="RdBu_r",
                            extent=(maps.x[0], maps.x[-1], maps.y[0], maps.y[-1]))
        axis.set_title(title)
        axis.set_aspect("equal")
        fig.colorbar(image, ax=axis, fraction=0.046)
    _close(fig, run.path("groundtruth.png"))


def groundtruth_depth_profile(profile: dict, run: "Run") -> None:
    """``groundtruth_depth.png``: modulation vs position from the twisted interface (layer units).

    Left: local-twist spread per layer. Right: spacing spread per interface and vertical
    displacement spread per layer. Log y axis (the modulation decays roughly geometrically),
    dashed line at the twisted interface (position 0). `profile` is `depth_profile`'s output.
    """
    import matplotlib
    matplotlib.use("Agg")

    layers, interfaces = profile["layers"], profile["interfaces"]
    fig, axes = figure(width_frac=1.0, aspect=0.4, ncols=2, squeeze=False)
    left, right = axes[0]
    left.plot([row["position"] for row in layers], [row["local_rotation_std_deg"] for row in layers],
              "o-", markersize=4, linewidth=1.0)
    left.set_ylabel("local twist spread (°)")
    right.plot([row["position"] for row in interfaces], [row["spacing_std_A"] for row in interfaces],
               "o-", markersize=4, linewidth=1.0, label="interlayer spacing (interface)")
    right.plot([row["position"] for row in layers], [row["vertical_displacement_std_A"] for row in layers],
               "s--", markersize=3, linewidth=0.8, label="vertical displacement (layer)")
    right.set_ylabel("spread (Å)")
    right.legend(fontsize=6)
    for axis in (left, right):
        axis.set_yscale("log", nonpositive="mask")
        axis.axvline(0.0, color="k", linestyle="--", linewidth=0.8)
        axis.set_xlabel("layers from twisted interface")
    _close(fig, run.path("groundtruth_depth.png"))


def forcefield_check(lattice: dict, curves: dict[str, dict], run: "Run") -> None:
    """Monolayer energy vs a, and the interlayer binding curves per stacking."""
    import matplotlib
    matplotlib.use("Agg")

    fig, axes = figure(width_frac=1.0, aspect=0.45, ncols=2, squeeze=False)
    axes[0, 0].plot(lattice["a_scan_A"], lattice["energy_eV"], "o-", markersize=3, linewidth=1.0)
    axes[0, 0].axvline(lattice["a_min_A"], color="k", linestyle="--", linewidth=0.8)
    axes[0, 0].set_xlabel("a (Å)")
    axes[0, 0].set_ylabel("energy (eV)")
    axes[0, 0].set_title(f"monolayer minimum at {lattice['a_min_A']:.4f} Å")

    for name, curve in curves.items():
        axes[0, 1].plot(curve["spacing_A"], np.asarray(curve["energy_eV"]) - min(curve["energy_eV"]),
                        linewidth=1.0, label=f"{name} ({curve['d_min_A']:.2f} Å)")
    axes[0, 1].set_xlabel("interlayer distance (Å)")
    axes[0, 1].set_ylabel("energy above minimum (eV)")
    axes[0, 1].legend(fontsize=6)
    _close(fig, run.path("forcefield_check.png"))


# Palette (validated categorical slots and ramps; see the dataviz reference palette)
PARALLEL_COLOUR = "#2a78d6"      # blue: parallel (R-type) interfaces
ANTIPARALLEL_COLOUR = "#eb6834"  # orange: antiparallel (H-type) interfaces
SEQUENTIAL_STEPS = ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]   # blue, light → dark
ARROW_STEPS = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]   # same ramp without the near-white end
DIVERGING_STEPS = ["#184f95", "#6da7ec", "#f0efec", "#ef8e8d", "#b72c2c"]     # blue ↔ gray ↔ red


def colormap(kind: str):
    """'sequential' (one blue hue, light → dark) or 'diverging' (blue ↔ neutral gray ↔ red)."""
    from matplotlib.colors import LinearSegmentedColormap

    steps = SEQUENTIAL_STEPS if kind == "sequential" else DIVERGING_STEPS
    return LinearSegmentedColormap.from_list(kind, steps)


def layer_displacements(atoms: "Atoms", layers: list[int], path, *, kind: str = "inplane",
                        sublayer: int = 1, stride: int = 0, remove_mean: bool = True,
                        title: str | None = None) -> None:
    """How the atoms of individual layers moved during relaxation, one panel per layer.

    ``kind='inplane'``: arrows from the rigid position along the in-plane displacement,
    coloured by its magnitude, magnified by a common factor (stated in the title).
    ``kind='vertical'``: atoms coloured by their out-of-plane displacement.
    Every panel shares the arrow scale and the colour scale, so layers compare directly.
    `sublayer` picks the atoms (1 = metal), `stride` is the arrow spacing in Å (0 → 24 across), `remove_mean` subtracts each
    layer's average shift (a rigid slide is not reconstruction). The view is rotated so the moiré
    cell edge a1 lies along x and shows an L × L√3 window (two moiré cells), in nm.
    """
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm

    from wse2_4dstem.structures import LAYER, POSITIONS_RIGID, SUBLAYER
    from wse2_4dstem.structures.twisted import minimum_image_xy

    cell = np.asarray(atoms.cell)
    twisted = int(atoms.info["n_bottom"]) - 1
    # rotate so the moiré cell edge a1 lies along x, then show an L × L√3 window (two moiré
    # cells) filled from periodic images, one atom per grid bin so arrows are evenly spaced
    phi = np.arctan2(cell[0, 1], cell[0, 0])
    rotation = np.array([[np.cos(-phi), -np.sin(-phi)], [np.sin(-phi), np.cos(-phi)]])
    period = float(np.linalg.norm(cell[0, :2]))
    width, height = period, period * np.sqrt(3)
    images = np.array([i * cell[0, :2] + j * cell[1, :2] for i in range(-2, 3) for j in range(-2, 3)])
    bins = (24, int(round(24 * np.sqrt(3)))) if not stride else (int(period / stride), int(height / stride))

    data = []
    for layer in layers:
        mask = (np.asarray(atoms.arrays[LAYER]) == layer) & (np.asarray(atoms.arrays[SUBLAYER]) == sublayer)
        rigid = np.asarray(atoms.arrays[POSITIONS_RIGID])[mask]
        offset = atoms.get_positions()[mask] - rigid
        inplane = minimum_image_xy(offset[:, :2], cell)
        vertical = offset[:, 2]
        if remove_mean:
            inplane = inplane - inplane.mean(axis=0)
            vertical = vertical - vertical.mean()
        xy = ((rigid[:, None, :2] + images[None]) @ rotation.T).reshape(-1, 2)
        u = np.repeat((inplane @ rotation.T)[:, None], len(images), axis=1).reshape(-1, 2)
        uz = np.repeat(vertical[:, None], len(images), axis=1).ravel()
        inside = (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height)
        xy, u, uz = xy[inside], u[inside], uz[inside]
        cells = (np.floor(xy[:, 0] / width * bins[0]).astype(int) * bins[1]
                 + np.floor(xy[:, 1] / height * bins[1]).astype(int))
        _, first = np.unique(cells, return_index=True)
        data.append((layer, xy[first], u[first], uz[first]))

    if kind == "inplane":
        magnitudes = np.concatenate([np.linalg.norm(u, axis=1) for _, _, u, _ in data])
        top = float(np.percentile(magnitudes, 99))
        spacing = float(np.sqrt(width * height / len(data[0][1])))     # typical arrow spacing
        magnify = 1.5 * spacing / max(top, 1e-12)
        norm = Normalize(0.0, top)
    elif kind == "vertical":
        limit = float(np.percentile(np.abs(np.concatenate([v for *_, v in data])), 99))
        norm = TwoSlopeNorm(0.0, -limit, limit)
    else:
        raise ValueError(f"kind must be 'inplane' or 'vertical', got {kind!r}")

    import matplotlib.pyplot as plt

    from wse2_4dstem.plotting.style import apply_style

    apply_style()
    columns = 2 if len(layers) >= 4 else len(layers)
    rows = (len(layers) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(2.4 * columns + 1.3, 2.4 * np.sqrt(3) * rows + 0.7),
                             squeeze=False, sharex=True, sharey=True, layout="constrained")
    for axis, (layer, xy, inplane, vertical) in zip(axes.flat, data):
        if kind == "inplane":
            mappable = axis.quiver(xy[:, 0] / 10, xy[:, 1] / 10, inplane[:, 0] * magnify / 10,
                                   inplane[:, 1] * magnify / 10, np.linalg.norm(inplane, axis=1),
                                   cmap=LinearSegmentedColormap.from_list("arrows", ARROW_STEPS), norm=norm,
                                   angles="xy", scale_units="xy", scale=1, width=0.006, headwidth=3.5)
        else:
            mappable = axis.scatter(xy[:, 0] / 10, xy[:, 1] / 10, c=vertical, s=6,
                                    cmap=colormap("diverging"), norm=norm, linewidths=0)
        position = layer - twisted - 0.5
        axis.set_title(f"layer {layer}  ({position:+.1f} layers from the interface)", fontsize=8)
        axis.set_aspect("equal")
        axis.grid(False)
    for axis in axes[-1]:
        axis.set_xlabel("x along a₁ (nm)")
    for axis in axes[:, 0]:
        axis.set_ylabel("y (nm)")
    for axis in axes.flat[len(data):]:
        axis.axis("off")
    label = ("in-plane displacement |u| (Å)" if kind == "inplane" else "out-of-plane displacement u_z (Å)")
    fig.colorbar(mappable, ax=axes, shrink=0.8, label=label)
    if title is None:
        title = (f"{atoms.info.get('interface', '?')} {atoms.info.get('n_bottom')}+{atoms.info.get('n_top')}, "
                 f"θ = {atoms.info.get('theta_actual', 0):.2f}°")
    if kind == "inplane":
        title += f"\narrows magnified ×{magnify:.0f}, same scale in every panel"
    fig.suptitle(title)
    fig.savefig(path)
    plt.close(fig)
    print(f"  -> {path}")


def elastic_fits(result, run: "Run") -> None:
    """Task 5b: E(γ) − E(0) per atom for the xy (C66) and xz (C44) shears, with the harmonic
    term ½·C·V·γ² of the fit (the quartic fit's curvature) as a line."""
    import matplotlib
    matplotlib.use("Agg")
    from wse2_4dstem.relax.elastic import GPA_PER_EV_PER_A3

    strains = np.asarray(result.strains)
    dense = np.linspace(strains.min(), strains.max(), 200)
    fig, axes = figure(width_frac=1.0, aspect=0.45, ncols=2, squeeze=False)
    for axis, (kind, modulus, name) in zip(axes[0], (("xy", result.c66_GPa, "C66"), ("xz", result.c44_GPa, "C44"))):
        per_atom = 1e3 / result.n_atoms
        axis.plot(strains, np.asarray(result.energies_eV[kind]) * per_atom, "o", color=PARALLEL_COLOUR,
                  markersize=4, label="LAMMPS, ions relaxed")
        harmonic = 0.5 * modulus / GPA_PER_EV_PER_A3 * result.volume_A3 * dense ** 2 * per_atom
        axis.plot(dense, harmonic, color="k", linewidth=0.8, label=f"½·{name}·V·γ², {name} = {modulus:.3g} GPa")
        axis.set_xlabel(f"engineering shear γ ({kind})")
        axis.set_ylabel("E − E(0) per atom (meV)")
        axis.legend(fontsize=6)
    _close(fig, run.path("shear_fits.png"))


GROUP_COLOURS = ["#2a78d6", "#eb6834", "#1baf7a"]      # categorical slots 1–3, validated (light surface)
THETA_STEPS = ["#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"]   # ordinal blue ramp, validated


def _thickest_per_angle(cases: list[dict]) -> list[dict]:
    """One case per (group, θ): the one with the most layers per block (the deepest profile)."""
    best: dict[tuple[str, float], dict] = {}
    for case in cases:
        key = (case["group"], round(case["theta_deg"], 3))
        if key not in best or case["n_bottom"] > best[key]["n_bottom"]:
            best[key] = case
    return sorted(best.values(), key=lambda case: case["theta_deg"])


def vertical_depth(summary: dict, run: "Run") -> None:
    """Task 5e figure from `analysis.depth_comparison.compare` with ``vertical: true``:

    vertical_profiles.png   one column per group, colour by θ (the thickest stack per θ, as in
                            depth_profiles.png), depth in Å; measured as markers, model dashed.
                            Top row: w_z from the reference layer on (log), labelled with that
                            layer. Bottom row: rms z displacement in Å (linear). Blocks of 24 or
                            more layers get a marker on every (n // 12)-th layer only, so the
                            model line stays visible; the line covers every layer.

    Bottom block, except where it is the ``substrate_block`` (both blocks are then drawn, the
    one on the substrate with open markers and no model line). The legend is outside the axes,
    so it covers no data. The prediction with bending (task 5f) is dotted, where a case has it."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.lines import Line2D

    cases = summary["cases"]
    groups = list(dict.fromkeys(case["group"] for case in cases))
    thetas = sorted({round(case["theta_deg"], 3) for case in cases})
    ramp = THETA_STEPS if len(thetas) <= len(THETA_STEPS) else None
    colour_of_theta = {theta: (ramp[index] if ramp else matplotlib.colormaps["Blues"](0.35 + 0.65 * index / max(len(thetas) - 1, 1)))
                       for index, theta in enumerate(thetas)}
    reference = cases[0]["blocks"]["bottom"]["vertical"]["reference_layer"]
    ink = "#52514e"

    shown = _thickest_per_angle(cases)
    fig, axes = figure(width_frac=1.0, aspect=0.7, nrows=2, ncols=len(groups), squeeze=False, sharex="col", sharey="row")
    on_substrate = with_bending = False
    for column, group in enumerate(groups):
        for case in (c for c in shown if c["group"] == group):
            colour = colour_of_theta[round(case["theta_deg"], 3)]
            for name in (("bottom", "top") if case["substrate_block"] == "bottom" else ("bottom",)):
                block, held = case["blocks"][name], name == case["substrate_block"]
                on_substrate |= held
                vertical = block["vertical"]
                depth = np.asarray(block["depth_A"])
                marker = dict(marker="o", color=colour, markersize=3.5, linestyle="none", markeredgewidth=0.8,
                              markerfacecolor="white" if held else colour, markeredgecolor=colour if held else "white")
                every = max(1, len(depth) // 12)
                for row, key, first in ((0, "w_z", reference), (1, "rms_A", 0)):
                    axes[row, column].plot(depth[first:], np.asarray(vertical[key], float)[first:], zorder=3,
                                           markevery=every, **marker)
                    if vertical[f"predicted_{key}"] is not None:
                        axes[row, column].plot(depth[reference:], vertical[f"predicted_{key}"][reference:], "--",
                                               color=colour, linewidth=1.0, zorder=2)
                    if vertical.get(f"predicted_{key}_bending") is not None:
                        with_bending = True
                        axes[row, column].plot(depth[reference:], vertical[f"predicted_{key}_bending"][reference:], ":",
                                               color=colour, linewidth=1.4, zorder=2)
        axes[0, column].set_title(group)
        axes[1, column].set_xlabel("depth (Å)")
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_ylim(5e-3, 1.5)
    axes[0, 0].set_ylabel(f"w$_z$ (layer {reference} = 1)")
    axes[1, 0].set_ylim(bottom=0.0)
    axes[1, 0].set_ylabel("rms z displacement (Å)")

    handles = [Line2D([], [], marker="o", linestyle="none", markersize=5, color=colour_of_theta[theta], label=f"{theta:.2f}°")
               for theta in thetas]
    handles += [Line2D([], [], marker="o", linestyle="none", markersize=4, color=ink, label="relaxed"),
                Line2D([], [], linestyle="--", linewidth=1.0, color=ink, label="elastic model")]
    if with_bending:
        handles.append(Line2D([], [], linestyle=":", linewidth=1.4, color=ink, label="elastic model + bending"))
    if on_substrate:
        handles.append(Line2D([], [], marker="o", linestyle="none", markersize=4, color=ink, markerfacecolor="white",
                              label="relaxed, block on substrate"))
    fig.legend(handles=handles, fontsize=6, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("z displacement against depth below the interface layer", fontsize=7, color=ink)
    _close(fig, run.path("vertical_profiles.png"))


def depth_comparison(summary: dict, run: "Run") -> None:
    """Task 5c figures from `analysis.depth_comparison.compare` (bottom block of each case;
    the blocks of a free N+N stack of one material should be equal by symmetry, but 2c follows
    sublayer 1, which is not the matching atom in both blocks of graphite and diamond; there w1
    differs by up to 7 %, see `analysis.anisotropic_depth`):

    depth_profiles.png   w against depth in Å (top row) and in moiré periods z/L (bottom row),
                         one column per group, colour by θ (the thickest stack per θ);
                         measured as markers, prediction (spectral, else first harmonic) dashed;
                         task 5d prediction with C14 (predicted_anisotropic) dotted, where a case has it
    decay_vs_theta.png   fitted decay length (Å) against θ per group, with the semi-infinite
                         first-harmonic prediction as a line
    interface.png        interface rms reconstruction and local-twist spread / θ against θ
    """
    import matplotlib
    matplotlib.use("Agg")

    from wse2_4dstem.analysis.depth_comparison import chain_decay, moire_wavenumber

    cases = summary["cases"]
    groups = list(dict.fromkeys(case["group"] for case in cases))
    colour_of_group = {group: GROUP_COLOURS[index % len(GROUP_COLOURS)] for index, group in enumerate(groups)}
    thetas = sorted({round(case["theta_deg"], 3) for case in cases})
    ramp = THETA_STEPS if len(thetas) <= len(THETA_STEPS) else None
    colour_of_theta = {theta: (ramp[index] if ramp else matplotlib.colormaps["Blues"](0.35 + 0.65 * index / max(len(thetas) - 1, 1)))
                       for index, theta in enumerate(thetas)}

    # --- depth profiles
    shown = _thickest_per_angle(cases)
    fig, axes = figure(width_frac=1.0, aspect=0.62, nrows=2, ncols=len(groups), squeeze=False, sharey=True)
    for column, group in enumerate(groups):
        for row, key, label in ((0, "depth_A", "depth (Å)"), (1, "depth_over_L", "depth / moiré period L")):
            axis = axes[row, column]
            for case in (c for c in shown if c["group"] == group):
                block = case["blocks"]["bottom"]
                colour = colour_of_theta[round(case["theta_deg"], 3)]
                depth, w = np.asarray(block[key]), np.asarray(block["w"])
                positive = w > 0
                axis.plot(depth[positive], w[positive], "o-", color=colour, markersize=3.5, linewidth=1.0,
                          markeredgecolor="white", markeredgewidth=0.5, label=f"{case['theta_deg']:.2f}°")
                prediction = block.get("predicted_spectral") or block.get("predicted_first_harmonic")
                if prediction:
                    axis.plot(depth, prediction, "--", color=colour, linewidth=1.0)
                if block.get("predicted_anisotropic"):
                    axis.plot(depth, block["predicted_anisotropic"], ":", color=colour, linewidth=1.4)
            axis.set_yscale("log")
            axis.set_ylim(1e-3, 1.5)
            axis.set_xlabel(label)
            if row == 0:
                axis.set_title(group)
            if column == 0:
                axis.set_ylabel("w")
        axes[0, column].legend(fontsize=6, title="θ", title_fontsize=6)
    with_c14 = any(block.get("predicted_anisotropic") for case in shown for block in case["blocks"].values())
    fig.suptitle("depth below the interface layer: markers relaxed, dashed elastic prediction"
                 + (", dotted with C14" if with_c14 else ""), fontsize=7, color="#52514e")
    _close(fig, run.path("depth_profiles.png"))

    # --- decay length against θ: one-step −d/ln w₁, measured vs the same from the predicted
    # profile of the actual block (free surface included); line: semi-infinite block
    from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter

    def one_step_A(profile: list[float] | None, block: dict) -> float | None:
        if not profile or len(profile) < 2 or not 0 < profile[1] < 1:
            return None
        return -block["depth_A"][1] / np.log(profile[1])

    fig, axes = figure(width_frac=0.85, aspect=0.55, squeeze=False)
    axis = axes[0, 0]
    for group in groups:
        members = sorted((c for c in _thickest_per_angle(cases) if c["group"] == group), key=lambda c: c["theta_deg"])
        colour = colour_of_group[group]
        for key, marker in (("w", "o"), ("predicted", "s")):
            points = []
            for case in members:
                block = case["blocks"]["bottom"]
                profile = block["w"] if key == "w" else (block["predicted_spectral"] or block["predicted_first_harmonic"])
                value = one_step_A(profile, block)
                if value:
                    points.append((case["theta_deg"], value))
            if points:
                axis.plot(*zip(*points), marker, color=colour, markersize=5 if key == "w" else 7,
                          markerfacecolor=colour if key == "w" else "none", markeredgecolor="white" if key == "w" else colour,
                          markeredgewidth=0.6 if key == "w" else 1.0, linestyle="none", zorder=3 if key == "w" else 2)
        elastic = next((c["elastic"] for c in members if c["elastic"]), None)
        if elastic and members:
            theta = [c["theta_deg"] for c in members]
            dense = np.linspace(min(theta) * 0.8, max(theta) * 1.15, 200)
            a = elastic["a_A"]
            ratio, spacing = elastic["c66_GPa"] / elastic["c44_GPa"], elastic["d_A"]
            lengths = [-spacing / np.log(chain_decay(ratio * (moire_wavenumber(t, a) * spacing) ** 2)) for t in dense]
            axis.plot(dense, lengths, color=colour_of_group[group], linewidth=1.0)
    axis.set_xscale("log")
    axis.set_yscale("log")
    for scale in (axis.xaxis, axis.yaxis):
        scale.set_major_formatter(ScalarFormatter())
        scale.set_minor_formatter(NullFormatter())
    axis.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    axis.set_xticks(thetas)
    axis.set_xticklabels([f"{theta:g}" for theta in thetas])
    axis.set_xlabel("twist θ (°)")
    axis.set_ylabel("one-step decay length −d / ln w₁ (Å)")
    from matplotlib.lines import Line2D
    ink = "#52514e"
    handles = [Line2D([], [], color=colour_of_group[group], linewidth=4, label=group) for group in groups]
    handles += [Line2D([], [], marker="o", color=ink, linestyle="none", markersize=5, label="relaxed"),
                Line2D([], [], marker="s", color=ink, markerfacecolor="none", linestyle="none", markersize=7,
                       label="elastic chain, this block"),
                Line2D([], [], color=ink, linewidth=1.0, label="elastic chain, semi-infinite")]
    axis.legend(handles=handles, fontsize=6, loc="center left", bbox_to_anchor=(1.02, 0.5))
    _close(fig, run.path("decay_vs_theta.png"))

    # --- interface strength against θ
    fig, axes = figure(width_frac=1.0, aspect=0.42, ncols=2, squeeze=False)
    for group in groups:
        members = sorted((c for c in _thickest_per_angle(cases) if c["group"] == group), key=lambda c: c["theta_deg"])
        theta = np.array([c["theta_deg"] for c in members])
        rms = [c["blocks"]["bottom"]["interface_rms_A"] for c in members]
        twist = [(c["blocks"]["bottom"]["interface_twist_std_deg"] or np.nan) / c["theta_deg"] for c in members]
        style = dict(color=colour_of_group[group], markersize=4.5, linewidth=1.0, markeredgecolor="white",
                     markeredgewidth=0.6, label=group)
        axes[0, 0].plot(theta, rms, "o-", **style)
        axes[0, 1].plot(theta, twist, "o-", **style)
    axes[0, 0].set_ylabel("interface rms reconstruction (Å)")
    axes[0, 1].set_ylabel("interface local-twist spread / θ")
    for axis in axes[0]:
        axis.set_xlabel("twist θ (°)")
        axis.legend(fontsize=6)
    _close(fig, run.path("interface.png"))
