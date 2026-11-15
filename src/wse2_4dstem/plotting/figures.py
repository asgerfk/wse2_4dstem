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
