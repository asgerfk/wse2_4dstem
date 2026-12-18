"""Explanatory figures for the presentation (schematics built from the project's own structures).

    python scripts/plot_explainers.py --out figures/powerpoint

Fig. 1 (`explainer_1_wse2_structure.png`): one WSe₂ layer seen from above, a 2H bilayer seen
from the side, and the 180° rotation between neighbouring layers. Geometry from
`configs/materials/wse2.yaml` (bulk values, not the force field's).
Fig. 2 (`explainer_2_sample_making.png`): 2H flake → lift → twist → put back (antiparallel).
Fig. 3 (`explainer_3_moire.png`): rigid moiré (atoms, θ exaggerated) and the relaxed antiparallel
6+6 at 1° from `--data` (groundtruth maps): in-plane twist and displacement, gap, side cut.
Fig. 4 (`explainer_4_fourdstem.png`): 4D-STEM setup, the small-α pattern with paired disks, what
the disk overlap measures (Bragg interferometry), and one simulated overlap map from `--data`.
Fig. 5 (`explainer_5_pipeline.png`): the method as a pipeline, with a thumbnail from the real runs per step.
Fig. 6 (`explainer_6_carbon_structures.png`): graphite and diamond (111) from the side at the same scale
(6 layers, untwisted, no H caps), built from `configs/materials/{graphite,diamond}.yaml`.
"""
from __future__ import annotations

import argparse
import os

import numpy as np

from wse2_4dstem.materials import load_material
from wse2_4dstem.structures.layers import build_monolayer
from wse2_4dstem.structures.stacks import build_2h_stack

W_COLOUR = "#3b4a8f"
SE_COLOUR = "#f0a030"
BOND_COLOUR = "#9a9a9a"
W_SIZE = 260
SE_SIZE = 150


def patch(atoms, n: int = 10):
    """Positions, symbols and layer index of an n×n repeat, centred on a metal atom."""
    big = atoms.repeat((n, n, 1))
    pos = big.positions.copy()
    sym = np.array(big.get_chemical_symbols())
    layer = big.arrays["layer"]
    metals = np.flatnonzero((sym == "W") & (layer == 0))
    centre_xy = pos[:, :2].mean(axis=0)
    origin = pos[metals[np.argmin(np.linalg.norm(pos[metals, :2] - centre_xy, axis=1))]]
    pos[:, :2] -= origin[:2]
    pos[:, 2] -= origin[2]
    return pos, sym, layer


def bonds(pos, sym, layer, cutoff: float = 2.8):
    """W–Se pairs within one layer closer than `cutoff` (Å)."""
    w = np.flatnonzero(sym == "W")
    se = np.flatnonzero(sym == "Se")
    pairs = []
    for i in w:
        d = np.linalg.norm(pos[se] - pos[i], axis=1)
        for j in se[(d < cutoff) & (layer[se] == layer[i])]:
            pairs.append((i, j))
    return pairs


def draw(ax, pos, sym, layer, axes: tuple[int, int], window, order_axis: int, alpha=1.0,
         margin: float = 1.5, clip_bonds: bool = False):
    """Atoms and bonds projected on `axes`, drawn back to front along `order_axis`.

    Atoms up to `margin` outside the window are drawn; `clip_bonds` cuts bonds at the window edge."""
    (x0, x1), (y0, y1) = window
    h, v = axes
    inside = ((pos[:, h] > x0 - margin) & (pos[:, h] < x1 + margin)
              & (pos[:, v] > y0 - margin) & (pos[:, v] < y1 + margin))
    from matplotlib.patches import Rectangle
    clip = Rectangle((x0, y0), x1 - x0, y1 - y0, transform=ax.transData, visible=False)
    ax.add_patch(clip)
    for i, j in bonds(pos, sym, layer):
        if inside[i] or inside[j]:
            line, = ax.plot(pos[[i, j], h], pos[[i, j], v], color=BOND_COLOUR, lw=1.6, zorder=1,
                            alpha=alpha)
            if clip_bonds:
                line.set_clip_path(clip)
    idx = np.flatnonzero(inside)
    idx = idx[np.argsort(pos[idx, order_axis])]
    for i in idx:
        is_w = sym[i] == "W"
        ax.scatter(pos[i, h], pos[i, v], s=W_SIZE if is_w else SE_SIZE,
                   color=W_COLOUR if is_w else SE_COLOUR, edgecolor="k", lw=0.7,
                   zorder=2 + 0.001 * pos[i, order_axis], alpha=alpha)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.axis("off")


def explainer_structure(out: str) -> str:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch, Polygon

    mat = load_material("wse2")
    a, d, h = mat.a_A, mat.d_interlayer_A, mat.chalcogen_height_A
    a1 = np.array([a, 0.0])
    a2 = np.array([a / 2, a * np.sqrt(3) / 2])

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 13})
    fig = plt.figure(figsize=(15, 5.6))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.1, 1.45, 0.62], wspace=0.08, hspace=0.3)
    ax_top = fig.add_subplot(gs[:, 0])
    ax_side = fig.add_subplot(gs[:, 1])
    ax_or0 = fig.add_subplot(gs[0, 2])
    ax_or1 = fig.add_subplot(gs[1, 2])

    # (a) one layer from above. Both Se of a site sit on top of each other in this view.
    pos, sym, layer = patch(build_monolayer(mat))
    draw(ax_top, pos, sym, layer, (0, 1), ((-6.5, 9.5), (-6.5, 8.0)), order_axis=2)
    cell = np.array([[0, 0], a1, a1 + a2, a2])
    ax_top.add_patch(Polygon(cell, closed=True, fill=False, ls="--", lw=2, ec="k", zorder=5))
    for vec, name, off in ((a1, r"$\mathbf{a}_1$", (0.1, -0.75)), (a2, r"$\mathbf{a}_2$", (-0.95, 0.1))):
        ax_top.add_patch(FancyArrowPatch((0, 0), tuple(vec), arrowstyle="-|>", mutation_scale=20,
                                         lw=2.5, color="crimson", zorder=6))
        ax_top.text(*(vec / 2 + np.array(off)), name, color="crimson", fontsize=15, zorder=6)
    ax_top.text(1.5, -7.0, f"|a$_1$| = |a$_2$| = a = {a:.2f} Å.  Each orange site is two Se atoms,\n"
                "one above and one below the W plane",
                fontsize=11, ha="center", va="top", color="k")

    # (b) 2H bilayer from the side (looking along x, so the y–z plane is shown).
    pos, sym, layer = patch(build_2h_stack(2, mat))
    window = ((-4.6, 6.4), (-2.9, d + 2.9))
    draw(ax_side, pos, sym, layer, (1, 2), window, order_axis=0, margin=0.3, clip_bonds=True)
    xr = window[0][1] - 0.4
    for z in (0.0, d):
        ax_side.axhline(z, color="0.85", lw=0.8, zorder=0)
    ax_side.annotate("", xy=(xr, d), xytext=(xr, 0),
                     arrowprops=dict(arrowstyle="<->", lw=1.8, color="k"))
    ax_side.text(xr - 0.25, d / 2, f"{d:.2f} Å", ha="right", va="center", fontsize=12,
                 bbox=dict(fc="white", ec="none", alpha=0.9, pad=1.5))
    xl = window[0][0] - 0.45
    ax_side.annotate("", xy=(xl, h), xytext=(xl, -h),
                     arrowprops=dict(arrowstyle="<->", lw=1.5, color="k"))
    ax_side.text(xl - 0.25, 0, f"{2 * h:.2f} Å", ha="right", va="center", fontsize=12)
    ax_side.text(xl - 0.25, d, "layer 2\n(rotated 180°)", ha="right", va="center", fontsize=13)
    ax_side.text(xl - 0.25, -h - 0.75, "layer 1", ha="right", va="center", fontsize=13)
    ax_side.text(np.mean(window[0]), window[1][0] - 0.25,
                 "Se–W–Se sandwich; W of layer 2 sits above Se of layer 1",
                 ha="center", va="top", fontsize=11, color="k")
    ax_side.set_ylim(window[1][0] - 1.2, window[1][1])
    ax_side.set_xlim(window[0][0] - 4.6, window[0][1] + 0.3)

    # (c) the 180° rotation: Se triangle around one W points down in layer 1, up in layer 2.
    for ax, orientation, name in ((ax_or0, 0, "layer 1"), (ax_or1, 180, "layer 2 (rotated 180°)")):
        pos, sym, layer = patch(build_monolayer(mat, orientation=orientation))
        win = ((-3.6, 3.6), (-3.3, 3.3))
        draw(ax, pos, sym, layer, (0, 1), win, order_axis=2, alpha=0.9)
        se = np.flatnonzero(sym == "Se")
        dist = np.linalg.norm(pos[se, :2], axis=1)
        tri = pos[se[np.argsort(dist)[:6:2]], :2]   # 3 nearest Se sites (pairs overlap in z)
        ax.add_patch(Polygon(tri, closed=True, fc="crimson", alpha=0.25, ec="crimson", lw=2, zorder=0.5))
        ax.text(0, -3.45, name, fontsize=13, ha="center", va="top")
    for ax, title in ((ax_top, "(a) One layer, seen from above"),
                      (ax_side, "(b) Two layers (2H), seen from the side"),
                      (ax_or0, "(c) Neighbouring layers\npoint opposite ways")):
        box = ax.get_position()
        fig.text(box.x0, 0.97, title, fontsize=15, ha="left", va="bottom")

    legend = [Line2D([], [], marker="o", ls="", ms=13, mfc=W_COLOUR, mec="k", label="W"),
              Line2D([], [], marker="o", ls="", ms=10, mfc=SE_COLOUR, mec="k", label="Se")]
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(ax_top.get_position().x0, 0.06), ncol=2,
               frameon=False, fontsize=13)

    path = os.path.join(out, "explainer_1_wse2_structure.png")
    fig.savefig(path, dpi=250, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


BOTTOM_FACE, BOTTOM_EDGE = "#c9d4ee", W_COLOUR
TOP_FACE, TOP_EDGE = "#f7dcaa", "#b8730c"
INTERFACE_COLOUR = "crimson"


def triangle(ax, centre, size, angle_deg, colour, *, filled=True, lw=1.5, alpha=1.0, zorder=4):
    """Orientation marker as in Fig. 1c: angle 0 points down (layer orientation 0)."""
    from matplotlib.patches import Polygon

    phis = np.deg2rad(-90 + angle_deg + np.array([0, 120, 240]))
    pts = np.asarray(centre) + size * np.c_[np.cos(phis), np.sin(phis)]
    ax.add_patch(Polygon(pts, closed=True, fc=colour if filled else "none", ec=colour, lw=lw,
                         alpha=alpha, zorder=zorder))


def slab_stack(ax, x, y0, orientations, *, twist_deg=0.0, top_block_from=None, lift=0.0,
               highlight=(), width=2.6, height=0.36, pitch=0.56):
    """Side view of a stack: one slab per layer with its orientation marker. Returns slab centres."""
    from matplotlib.patches import FancyBboxPatch

    centres = []
    for i, orientation in enumerate(orientations):
        top = top_block_from is not None and i >= top_block_from
        y = y0 + i * pitch + (lift if top else 0.0)
        face, edge = (TOP_FACE, TOP_EDGE) if top else (BOTTOM_FACE, BOTTOM_EDGE)
        hl = i in highlight
        ax.add_patch(FancyBboxPatch((x - width / 2, y - height / 2), width, height,
                                    boxstyle="round,pad=0,rounding_size=0.06", fc=face,
                                    ec=INTERFACE_COLOUR if hl else edge, lw=3 if hl else 1.2, zorder=2))
        angle = orientation + (twist_deg if top else 0.0)
        triangle(ax, (x, y), 0.13, angle, edge, zorder=3)
        centres.append((x, y))
    return centres


def explainer_samples(out: str, n_half: int = 3, theta_draw_deg: float = 15.0) -> str:
    """How the samples are made: 2H flake → lift → twist by θ → put back (antiparallel interface)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 13})
    fig, ax = plt.subplots(figsize=(15, 5.4))
    orientations = [0 if i % 2 == 0 else 180 for i in range(2 * n_half)]   # 2H: alternate
    xs = [0.0, 4.0, 8.0, 12.0]
    y0, lift = 0.0, 1.0
    top_y = y0 + (2 * n_half - 1) * 0.56

    slab_stack(ax, xs[0], y0, orientations)
    slab_stack(ax, xs[1], y0, orientations, top_block_from=n_half, lift=lift)
    slab_stack(ax, xs[2], y0, orientations, top_block_from=n_half, lift=lift, twist_deg=theta_draw_deg)
    slab_stack(ax, xs[3], y0, orientations, top_block_from=n_half, twist_deg=theta_draw_deg,
               highlight=(n_half - 1, n_half))

    # lift arrow and twist arrow
    ax.add_patch(FancyArrowPatch((xs[1] + 1.6, top_y - 0.6), (xs[1] + 1.6, top_y + lift - 0.2),
                                 arrowstyle="-|>", mutation_scale=22, lw=2.5, color="0.2"))
    ax.add_patch(FancyArrowPatch((xs[2] - 1.0, top_y + lift + 0.8), (xs[2] + 1.0, top_y + lift + 0.8),
                                 connectionstyle="arc3,rad=0.35", arrowstyle="-|>", mutation_scale=22,
                                 lw=2.5, color="0.2"))
    ax.text(xs[2], top_y + lift + 1.25, "rotate by θ", ha="center", va="bottom", fontsize=13)
    ax.add_patch(FancyArrowPatch((xs[3] + 1.6, top_y + 0.6), (xs[3] + 1.6, top_y - 0.1),
                                 arrowstyle="-|>", mutation_scale=22, lw=2.5, color="0.2"))

    # arrows between steps and step labels
    for xa, xb in zip(xs[:-1], xs[1:]):
        ax.add_patch(FancyArrowPatch((xa + 1.45, top_y / 2), (xb - 1.45, top_y / 2), arrowstyle="simple",
                                     mutation_scale=28, color="0.75", lw=0))
    labels = ["1. 2H flake", "2. Lift off\nthe top layers", "3. Twist by θ", "4. Put back"]
    for x, text in zip(xs, labels):
        ax.text(x, y0 - 0.55, text, ha="center", va="top", fontsize=14)

    # the interface, from above
    xi, yi = 16.6, top_y / 2 + 0.1
    triangle(ax, (xi, yi), 0.75, 0.0, BOTTOM_EDGE, filled=False, lw=3.5, zorder=4)
    triangle(ax, (xi, yi), 0.75, 180.0 + theta_draw_deg, TOP_EDGE, filled=False, lw=3.5, zorder=5)
    ax.add_patch(FancyArrowPatch((xs[3] + 1.4, y0 + (n_half - 0.5) * 0.56), (xi - 1.05, yi),
                                 connectionstyle="arc3,rad=-0.15", arrowstyle="-|>", mutation_scale=18,
                                 lw=1.8, color=INTERFACE_COLOUR, ls="--"))
    ax.text(xi, yi + 1.75, "The twisted interface,\nseen from above", ha="center", va="bottom", fontsize=14)
    # θ: the upper layer's tip against the direction opposite the lower layer's tip (straight up)
    from matplotlib.patches import Arc
    r = 1.15
    for ang, col in ((90.0, BOTTOM_EDGE), (90.0 + theta_draw_deg, TOP_EDGE)):
        phi = np.deg2rad(ang)
        ax.plot([xi, xi + r * np.cos(phi)], [yi, yi + r * np.sin(phi)], ls=":", lw=2, color=col, zorder=3)
    ax.add_patch(Arc((xi, yi), 2.1, 2.1, theta1=90, theta2=90 + theta_draw_deg, lw=2, color="k", zorder=6))
    ax.text(xi - 0.3, yi + 1.15, "θ", fontsize=15, ha="center", va="bottom", zorder=6)
    ax.text(xi, yi - 0.92, "lower layer: 0°\nupper layer: 180° + θ", ha="center", va="top", fontsize=13)
    ax.text(xi, yi - 1.72, "→ antiparallel (H-type)", ha="center", va="top", fontsize=14,
            fontweight="bold")

    ax.set_xlim(-1.6, 18.6)
    ax.set_ylim(y0 - 1.6, top_y + 2.7)
    ax.set_aspect("equal")
    ax.axis("off")
    path = os.path.join(out, "explainer_2_sample_making.png")
    fig.savefig(path, dpi=250, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


STACKING_SITES = {"AB′": (0.0, 0.0), "2H": (1 / 3, 1 / 3), "A′B": (2 / 3, 2 / 3)}  # upper W rel. lower W
SITE_STYLE = {"A′B": dict(marker="o"), "2H": dict(marker="s"), "AB′": dict(marker="^")}


def rigid_moire_sites(a: float, theta_deg: float, window: float) -> dict[str, np.ndarray]:
    """Where a rigid antiparallel twist (both W at the origin) has each stacking.

    The upper lattice is R·L, so at r its W sits at offset (1 − R⁻¹)·r from the lower lattice
    (mod lattice vectors). Solving (1 − R⁻¹)·r = s + n gives the sites s for every lattice n."""
    from wse2_4dstem.structures.twisted import rotation_matrix

    basis = np.array([[a, 0.0], [a / 2, a * np.sqrt(3) / 2]])
    inv = np.linalg.inv(np.eye(2) - np.linalg.inv(rotation_matrix(np.deg2rad(theta_deg))))
    out = {}
    n = np.array([(i, j) for i in range(-6, 7) for j in range(-6, 7)], dtype=float)
    for name, frac in STACKING_SITES.items():
        r = ((np.asarray(frac) + n) @ basis) @ inv.T
        out[name] = r[np.all(np.abs(r) < window, axis=1)]
    return out


def periodic_lookup(values: np.ndarray, x: np.ndarray, y: np.ndarray, cell: np.ndarray,
                    X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Sample a periodic field stored on the cell's bounding-box grid at any points (nearest grid point)."""
    pts = np.stack([X, Y], axis=-1)
    frac = np.mod(pts @ np.linalg.inv(cell), 1.0)
    cart = frac @ cell
    ix = np.clip(np.rint((cart[..., 0] - x[0]) / (x[1] - x[0])).astype(int), 0, len(x) - 1)
    iy = np.clip(np.rint((cart[..., 1] - y[0]) / (y[1] - y[0])).astype(int), 0, len(y) - 1)
    return values[..., iy, ix]


def stacking_distance(stacking: np.ndarray, a: float) -> dict[str, np.ndarray]:
    """Distance (Å) from the local registry to each high-symmetry stacking, per grid point."""
    basis = np.array([[a, 0.0], [a / 2, a * np.sqrt(3) / 2]])
    frac = np.moveaxis(stacking, 0, -1)
    out = {}
    for name, site in STACKING_SITES.items():
        best = np.full(frac.shape[:-1], np.inf)
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                best = np.minimum(best, np.linalg.norm((frac - np.asarray(site) - (i, j)) @ basis, axis=-1))
        out[name] = best
    return out


def explainer_moire(out: str, data: str, run: str = "anti_6p6_1deg", theta_rigid_draw: float = 4.0,
                    exaggerate: float = 10.0) -> str:
    """(a) rigid moiré of atoms; (b)–(d) the relaxed antiparallel 6+6 at 1°, from the groundtruth maps."""
    import glob
    import json

    import matplotlib.pyplot as plt
    from scipy import ndimage

    from wse2_4dstem.groundtruth.fields import load_maps
    from wse2_4dstem.structures.twisted import rotation_matrix

    folder = sorted(glob.glob(os.path.join(data, "groundtruth", f"{run}_2026*")))[-1]
    maps = load_maps(os.path.join(folder, "groundtruth.npz"))
    with open(os.path.join(folder, "summary.json"), encoding="utf-8") as handle:
        summary = json.load(handle)
    info = summary["structure_info"]
    theta, a = info["theta_actual"], info["a_used"]
    cell = np.asarray(summary["cell_xy_A"])
    lo = summary["summary"]["twisted_interface"]          # interface between layers lo and lo+1
    up = lo + 1
    f, x, y = maps.fields, maps.x, maps.y

    twist = theta + f["local_rotation"][up] - f["local_rotation"][lo]
    gap = f["interlayer_spacing"][lo]
    dist = stacking_distance(f["stacking"][lo], a)
    # The registry → stacking mapping depends on the lower layer's orientation: if it is rotated
    # 180°, the (1/3, 1/3) and (2/3, 2/3) sites swap. Decide from the gap (2H smallest, A′B largest).
    gap_at = {name: float(np.mean(gap[d < 0.3])) for name, d in dist.items()}
    if gap_at["2H"] > gap_at["A′B"]:
        dist["2H"], dist["A′B"] = dist["A′B"], dist["2H"]
        gap_at["2H"], gap_at["A′B"] = gap_at["A′B"], gap_at["2H"]
    assert gap_at["2H"] < gap_at["AB′"] < gap_at["A′B"], gap_at

    def minima(values: np.ndarray, X: np.ndarray, Y: np.ndarray, size: int = 25, below: float = 0.3):
        """Points where `values` has a local minimum below `below` (one per stacking site)."""
        is_min = (values == ndimage.minimum_filter(values, size=size, mode="nearest")) & (values < below)
        return np.c_[X[is_min], Y[is_min]]

    # sites on a large periodic patch, to find the long diagonal A′B → 2H → AB′ → A′B
    big = np.arange(-400.0, 400.5, 1.0)
    BX, BY = np.meshgrid(big, big)
    big_sites = {name: minima(periodic_lookup(d, x, y, cell, BX, BY), BX, BY) for name, d in dist.items()}
    p0 = big_sites["A′B"][np.argmin(np.linalg.norm(big_sites["A′B"], axis=1))]
    rel = big_sites["2H"] - p0
    v = rel[np.argmin(np.linalg.norm(rel, axis=1))]
    p_end = p0 + 3 * v
    centre = p0 + 1.5 * v
    half = 0.5 * np.linalg.norm(3 * v) + 15
    step = 1.0
    gx = np.arange(-half, half + step / 2, step)
    X, Y = np.meshgrid(gx + centre[0], gx + centre[1])
    look = lambda field: periodic_lookup(field, x, y, cell, X, Y)
    twist_w, gap_w = look(twist), look(gap)
    ux_w, uy_w = look(f["displacement"][up, 0]), look(f["displacement"][up, 1])
    sites = {}
    for name, d in dist.items():
        pts = minima(look(d), X - centre[0], Y - centre[1])
        sites[name] = pts[np.all(np.abs(pts) < half - 15, axis=1)]

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 13})
    fig = plt.figure(figsize=(19, 6.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.045], width_ratios=[1, 1, 1, 1.15],
                          wspace=0.2, hspace=0.3)
    ax_a, ax_b, ax_c, ax_d = (fig.add_subplot(gs[0, i]) for i in range(4))
    cax_b, cax_c = fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2])

    def label_sites(ax, pts_by_name, fontsize=12):
        for name, pts in pts_by_name.items():
            for px, py in pts:
                ax.text(px, py, name, ha="center", va="center", fontsize=fontsize, fontweight="bold",
                        color="k", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
                        zorder=10)

    # (a) rigid twist, W only, drawn at a larger angle so a few moiré cells fit
    win = 70.0
    basis = np.array([[a, 0.0], [a / 2, a * np.sqrt(3) / 2]])
    n = np.array([(i, j) for i in range(-60, 61) for j in range(-60, 61)], dtype=float)
    rot = rotation_matrix(np.deg2rad(theta_rigid_draw))
    for pts, colour in ((n @ basis, BOTTOM_EDGE), ((n @ basis) @ rot.T, TOP_EDGE)):
        keep = np.all(np.abs(pts) < win + 3, axis=1)
        ax_a.scatter(pts[keep, 0], pts[keep, 1], s=7, color=colour, lw=0, alpha=0.9)
    rigid = rigid_moire_sites(a, theta_rigid_draw, win)
    rigid = {k: v[np.linalg.norm(v, axis=1) < 0.62 * win] for k, v in rigid.items()}
    label_sites(ax_a, rigid)
    ax_a.set_xlim(-win, win)
    ax_a.set_ylim(-win, win)
    ax_a.set_title(f"(a) Rigid twist (drawn at {theta_rigid_draw:.0f}°)", loc="left", fontsize=15)
    ax_a.text(0, -win - 5, "W atoms; blue: lower layer,\norange: upper layer", ha="center", va="top", fontsize=12)

    # (b) relaxed: local twist between the interface layers + the upper layer's in-plane movement
    extent = (-half, half, -half, half)
    im = ax_b.imshow(twist_w, origin="lower", extent=extent, cmap="YlOrRd", vmin=0, vmax=2.5)
    q = 16
    sl = (slice(q // 2, None, q), slice(q // 2, None, q))
    umax = float(np.hypot(ux_w, uy_w).max())
    ax_b.quiver(X[sl] - centre[0], Y[sl] - centre[1], ux_w[sl], uy_w[sl], angles="xy",
                scale_units="xy", scale=umax / (0.9 * q), width=0.006, color="k", zorder=5)
    label_sites(ax_b, sites)
    cb = fig.colorbar(im, cax=cax_b, orientation="horizontal")
    cb.set_label(f"local twist between the two layers (°); rigid: {theta:.0f}°")
    ax_b.set_title(f"(b) Relaxed {theta:.0f}°: in-plane", loc="left", fontsize=15)
    ax_b.text(0.5, -0.02, f"arrows: in-plane movement of the upper layer\n(longest {umax:.2f} Å)",
              transform=ax_b.transAxes, ha="center", va="top", fontsize=12)

    # (c) out of plane: the gap between the interface layers
    im = ax_c.imshow(gap_w, origin="lower", extent=extent, cmap="Purples", vmin=6.6, vmax=7.2)
    label_sites(ax_c, sites)
    cb = fig.colorbar(im, cax=cax_c, orientation="horizontal")
    cb.set_label("gap between the W planes (Å)")
    ax_c.set_title(f"(c) Relaxed {theta:.0f}°: out-of-plane", loc="left", fontsize=15)

    a_rel, b_rel = p0 - centre, p_end - centre
    for ax in (ax_b, ax_c):
        ax.plot([a_rel[0], b_rel[0]], [a_rel[1], b_rel[1]], ls="--", lw=2, color="k", zorder=9)
        ax.set_xlim(-half, half)
        ax.set_ylim(-half, half)

    # (d) side cut along the line, heights exaggerated
    s_frac = np.linspace(0, 1, 500)
    path = p0 + s_frac[:, None] * (p_end - p0)
    d0 = float(np.mean(gap))
    for layer in range(lo - 2, up + 3):
        uz = periodic_lookup(f["displacement"][layer, 2], x, y, cell, path[:, 0], path[:, 1])
        z0 = (layer - (lo + up) / 2) * d0
        colour = TOP_EDGE if layer >= up else BOTTOM_EDGE
        ax_d.plot(s_frac, z0 + exaggerate * (uz - uz.mean()), color=colour,
                  lw=4 if layer in (lo, up) else 2)
    ax_d.set_xticks([0, 1 / 3, 2 / 3, 1], ["A′B", "2H", "AB′", "A′B"])
    ax_d.set_yticks([])
    for side in ("left", "right", "top"):
        ax_d.spines[side].set_visible(False)
    ax_d.grid(False)
    for xv in (0, 1 / 3, 2 / 3, 1):
        ax_d.axvline(xv, color="0.85", lw=1, zorder=0)
    ax_d.set_xlim(-0.03, 1.03)
    ax_d.set_title("(d) Side cut along the dashed line", loc="left", fontsize=15, pad=26)
    ax_d.text(0, 1.01, f"heights ×{exaggerate:.0f}; line {np.linalg.norm(p_end - p0):.0f} Å long; "
              f"3 of the {info['n_bottom']}+{info['n_top']} layers per side", transform=ax_d.transAxes,
              ha="left", va="bottom", fontsize=12)

    for ax in (ax_a, ax_b, ax_c):
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    path_out = os.path.join(out, "explainer_3_moire.png")
    fig.savefig(path_out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("gap at sites:", {k: round(v, 3) for k, v in gap_at.items()})
    return path_out


def explainer_fourdstem(out: str, data: str, run: str = "par_6p6_2deg_sub0p2_a2_libheights",
                        twist_draw_deg: float = 7.0) -> str:
    """(a) scan + pattern per point; (b) small-α pattern, each reflection a pair of disks;
    (c) the overlap's brightness depends on g·U; (d) one simulated overlap map (from `--data`)."""
    import glob
    import json

    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle

    from wse2_4dstem.structures.twisted import rotation_matrix

    folder = sorted(glob.glob(os.path.join(data, "bragg", f"{run}_2026*")))[-1]
    fit = np.load(os.path.join(folder, "bragg_fit.npz"), allow_pickle=True)
    with open(os.path.join(folder, "summary.json"), encoding="utf-8") as handle:
        summary = json.load(handle)
    alpha = float(summary["semiangle_mrad"])
    theta = float(summary["theta_deg"])

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 13})
    fig = plt.figure(figsize=(20, 6.0))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.1, 1, 0.8, 0.95], wspace=0.28)
    ax_a, ax_b, ax_c, ax_d = (fig.add_subplot(gs[0, i]) for i in range(4))

    # (a) the experiment: a focused probe scanned over the sample, a pattern recorded at each point
    def plane(u, v, z):                                   # oblique view of a horizontal plane
        return np.array([u + 0.55 * v, 0.32 * v + z])

    def quad(z, w, colour, ec, alpha_=1.0, zorder=1):
        pts = [plane(-w, -w, z), plane(w, -w, z), plane(w, w, z), plane(-w, w, z)]
        ax_a.add_patch(Polygon(pts, closed=True, fc=colour, ec=ec, lw=1.2, alpha=alpha_, zorder=zorder))

    z_sample, z_det, z_src = 0.0, -6.2, 5.2
    # sample: SiNx, then 6 + 6 layers (bottom blue, top orange), drawn as thin plates
    quad(z_sample - 0.55, 2.2, "0.82", "0.5", zorder=1)
    for i in range(12):
        top = i >= 6
        quad(z_sample - 0.42 + 0.07 * i, 2.2, TOP_FACE if top else BOTTOM_FACE, TOP_EDGE if top else BOTTOM_EDGE,
             zorder=2 + i)
    grid = np.linspace(-1.6, 1.6, 6)
    for u in grid:
        for v in grid:
            ax_a.plot(*plane(u, v, z_sample + 0.43), "o", ms=3, color="k", zorder=20)
    hit = plane(grid[3], grid[2], z_sample + 0.43)
    ax_a.plot(*hit, "o", ms=7, color="crimson", zorder=21)
    # probe cone from above, and the transmitted cone to the detector
    ax_a.add_patch(Polygon([hit + (-0.9, z_src), hit + (0.9, z_src), hit], closed=True, fc="crimson",
                           alpha=0.18, ec="crimson", lw=1.5, zorder=19))
    ax_a.add_patch(Polygon([hit, hit + (-2.0, z_det), hit + (2.0, z_det)], closed=True, fc="crimson",
                           alpha=0.07, ec="crimson", lw=1.0, ls="--", zorder=0))
    # detector with a small pattern
    det_c = hit + (0, z_det)
    w = 2.6
    det = [det_c + plane(-w, -w, 0) - plane(0, 0, 0), det_c + plane(w, -w, 0) - plane(0, 0, 0),
           det_c + plane(w, w, 0) - plane(0, 0, 0), det_c + plane(-w, w, 0) - plane(0, 0, 0)]
    ax_a.add_patch(Polygon(det, closed=True, fc="#20242c", ec="k", zorder=1))
    for k in range(7):
        if k == 0:
            off = np.zeros(2)
        else:
            phi = np.deg2rad(60 * k)
            off = plane(1.55 * np.cos(phi), 1.55 * np.sin(phi), 0) - plane(0, 0, 0)
        from matplotlib.patches import Ellipse
        ax_a.add_patch(Ellipse(det_c + off, 0.62, 0.62 * 0.32 * 1.4, fc="white", ec="none",
                               alpha=1.0 if k == 0 else 0.75, zorder=2))
    ax_a.text(hit[0] + 1.0, hit[1] + 3.8, "focused probe\n(convergence semi-angle α)", fontsize=12,
              ha="left", va="center")
    ax_a.text(-3.9, z_sample + 1.15, "scan grid (x, y)", fontsize=12, ha="left")
    ax_a.text(4.0, z_sample - 0.25, "6 + 6 WSe₂\non 20 nm SiNx", fontsize=12, ha="left", va="center")
    ax_a.text(det_c[0] + 4.4, det_c[1], "detector:\none diffraction\npattern (kx, ky)\nper scan point",
              fontsize=12, ha="left", va="center")
    ax_a.set_xlim(-4.2, 9.6)
    ax_a.set_ylim(z_det - 1.6, z_src + 0.4)
    ax_a.set_aspect("equal")
    ax_a.axis("off")

    # (b) the pattern at small α: every reflection is a pair of disks, one per block
    rot = rotation_matrix(np.deg2rad(twist_draw_deg / 2))
    g_bottom, g_top = np.asarray(fit["g_bottom"]), np.asarray(fit["g_bottom"])
    lam = 0.04176                                          # Å at 80 kV (relativistic)
    scale = lam * 1e3                                      # 1/Å → mrad
    ax_b.add_patch(Circle((0, 0), alpha, fc="0.55", ec="k", lw=1.2, zorder=2))
    for gb in g_bottom:
        pb, pt = (gb @ rot.T) * scale, (gb @ rot) * scale      # ± half the (exaggerated) twist
        ax_b.add_patch(Circle(pb, alpha, fc=BOTTOM_FACE, ec=BOTTOM_EDGE, lw=1.5, alpha=0.8, zorder=2))
        ax_b.add_patch(Circle(pt, alpha, fc=TOP_FACE, ec=TOP_EDGE, lw=1.5, alpha=0.6, zorder=3))
    g0 = g_bottom[0]
    centre0 = g0 * scale
    ax_b.add_patch(Rectangle(centre0 - (3.3, 3.3), 6.6, 6.6, fill=False, ec="k", lw=2, ls="--", zorder=5))
    lim = 28
    ax_b.set_xlim(-lim, lim)
    ax_b.set_ylim(-lim, lim)
    ax_b.set_aspect("equal")
    ax_b.set_xlabel("scattering angle (mrad)")
    ax_b.grid(False)
    ax_b.text(0.5, -0.2, f"blue: lower block, orange: upper block\n(twist drawn as {twist_draw_deg:.0f}°, "
              f"simulated {theta:.0f}°)", transform=ax_b.transAxes, ha="center", va="top", fontsize=12)
    ax_b.text(centre0[0], centre0[1] + 4.3, "(c)", ha="center", va="bottom", fontsize=13, fontweight="bold")

    # (c) the overlap of a pair: its brightness depends on the local shift U between the blocks
    sep = 1.1
    for row, (phase, name) in enumerate(((0.0, "g·U = 0"), (0.25, "g·U = ¼"), (0.5, "g·U = ½"))):
        y = -row * 5.0
        cb, ct = np.array([-sep / 2, y]), np.array([sep / 2, y])
        bright = np.cos(np.pi * phase) ** 2
        ax_c.add_patch(Circle(cb, 2.0, fc=BOTTOM_FACE, ec=BOTTOM_EDGE, lw=1.5, zorder=2))
        ax_c.add_patch(Circle(ct, 2.0, fc=TOP_FACE, ec=TOP_EDGE, lw=1.5, zorder=2))
        lens_b = Circle(cb, 2.0, transform=ax_c.transData)
        overlap = Circle(ct, 2.0, fc=str(0.08 + 0.9 * bright), ec="none", zorder=3)
        ax_c.add_patch(overlap)
        overlap.set_clip_path(lens_b)
        ax_c.text(3.0, y, f"{name}\n→ {'bright' if bright > 0.9 else 'dark' if bright < 0.1 else 'half'}",
                  ha="left", va="center", fontsize=13)
    ax_c.set_xlim(-3, 8.5)
    ax_c.set_ylim(-13, 3.2)
    ax_c.set_aspect("equal")
    ax_c.axis("off")
    ax_c.text(-2.9, -12.4, "The two waves interfere where\nthe disks overlap. Simplest model:\n"
              "I ≈ A + B·cos(2π g·U + φ),\nU = local shift of the upper\nblock relative to the lower",
              ha="left", va="top", fontsize=12)

    # (d) the measured quantity: one reflection's overlap intensity across the scan
    x, y = np.asarray(fit["x"]), np.asarray(fit["y"])
    inten = np.asarray(fit["intensity"])[0]
    im = ax_d.imshow(inten.T / inten.mean(), origin="lower", extent=(x[0], x[-1], y[0], y[-1]), cmap="magma")
    cbar = fig.colorbar(im, ax=ax_d, fraction=0.046, pad=0.03)
    cbar.set_label("overlap intensity / mean")
    ax_d.set_xlabel("scan x (Å)")
    ax_d.set_ylabel("scan y (Å)")
    ax_d.grid(False)
    ax_d.text(0.5, -0.24, f"one {{1,0}} overlap; parallel 6+6, {theta:.0f}°,\n80 kV, α = {alpha:.0f} mrad, "
              "20 nm SiNx.\n12 such maps → fit U at every point", transform=ax_d.transAxes,
              ha="center", va="top", fontsize=12)

    fig.canvas.draw()
    for ax, title in ((ax_a, "(a) 4D-STEM: a pattern per scan point"), (ax_b, "(b) One pattern (small α)"),
                      (ax_c, "(c) What the overlap measures"), (ax_d, "(d) Simulated overlap map")):
        top = max(a.get_position().y1 for a in (ax_b, ax_c, ax_d)) + 0.03
        fig.text(ax.get_position().x0, top, title, fontsize=15, ha="left", va="bottom")
    path = os.path.join(out, "explainer_4_fourdstem.png")
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def explainer_pipeline(out: str, data: str, relax_run: str = "anti_6p6_1deg",
                       bragg_run: str = "par_6p6_2deg_sub0p2_a2_libheights") -> str:
    """Build → relax → simulate 4D-STEM → fit U → score, with the known structure used only for scoring."""
    import glob
    import json

    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

    from wse2_4dstem.groundtruth.fields import load_maps
    from wse2_4dstem.structures.twisted import rotation_matrix

    gt_dir = sorted(glob.glob(os.path.join(data, "groundtruth", f"{relax_run}_2026*")))[-1]
    maps = load_maps(os.path.join(gt_dir, "groundtruth.npz"))
    with open(os.path.join(gt_dir, "summary.json"), encoding="utf-8") as handle:
        gt_summary = json.load(handle)
    br_dir = sorted(glob.glob(os.path.join(data, "bragg", f"{bragg_run}_2026*")))[-1]
    fit = np.load(os.path.join(br_dir, "bragg_fit.npz"), allow_pickle=True)
    with open(os.path.join(br_dir, "summary.json"), encoding="utf-8") as handle:
        br_summary = json.load(handle)
    score = br_summary["comparison"]["interface"]["error_over_reconstruction"]

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 13})
    fig = plt.figure(figsize=(20, 7.6))
    W, H, gap = 0.165, 0.46, 0.0335
    xs = [0.01 + i * (W + gap) for i in range(5)]
    y_top, y_bot = 0.53, 0.0
    KNOWN_FACE, KNOWN_EDGE = "#dce8fa", "#3b6fc4"

    def box(x, y, title, text, known=False):
        fig.add_artist(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0,rounding_size=0.012",
                                      transform=fig.transFigure, fc=KNOWN_FACE if known else "#f4f3ef",
                                      ec=KNOWN_EDGE if known else "0.45", lw=1.8, zorder=-5))
        fig.text(x + W / 2, y + H - 0.025, title, ha="center", va="top", fontsize=16, fontweight="bold")
        fig.text(x + W / 2, y + 0.02, text, ha="center", va="bottom", fontsize=12.5)
        ax = fig.add_axes([x + 0.02, y + 0.13, W - 0.04, H - 0.215])
        ax.patch.set_alpha(0)
        return ax

    steps = [("1. Build", "twisted N+N WSe₂\n0.5–3°, antiparallel and parallel"),
             ("2. Relax", "LAMMPS force field\nfree-standing or on SiNx"),
             ("3. Simulate 4D-STEM", "abTEM multislice\n80 / 200 kV, 20 nm SiNx"),
             ("4. Fit", "U from the disk overlaps\n(library of simulated intensities)"),
             ("5. Score", "error / relaxation\n0 = perfect, 1 = rigid twist")]
    axes = [box(x, y_top, *step) for x, step in zip(xs, steps)]
    ax_known = box(xs[1], y_bot, "Known structure", "maps from the relaxed atoms:\nmovement, twist, gap",
                   known=True)

    # 1. rigid twisted lattices (W only)
    a = 3.2889
    basis = np.array([[a, 0.0], [a / 2, a * np.sqrt(3) / 2]])
    n = np.array([(i, j) for i in range(-25, 26) for j in range(-25, 26)], dtype=float)
    rot = rotation_matrix(np.deg2rad(6.0))
    for pts, colour in ((n @ basis, BOTTOM_EDGE), ((n @ basis) @ rot.T, TOP_EDGE)):
        keep = np.all(np.abs(pts) < 34, axis=1)
        axes[0].scatter(pts[keep, 0], pts[keep, 1], s=3, color=colour, lw=0)
    axes[0].set_xlim(-32, 32)
    axes[0].set_ylim(-32, 32)

    # 2. side cut through the relaxed stack (heights ×10)
    f, x, y = maps.fields, maps.x, maps.y
    cell = np.asarray(gt_summary["cell_xy_A"])
    lo = gt_summary["summary"]["twisted_interface"]
    t = np.linspace(0, 1, 300)
    line = np.outer(t, cell[0] + cell[1])                      # along the long diagonal of the cell
    for layer in range(lo - 2, lo + 4):
        uz = periodic_lookup(f["displacement"][layer, 2], x, y, cell, line[:, 0], line[:, 1])
        axes[1].plot(t, (layer - lo - 0.5) * 6.6 + 10 * (uz - uz.mean()),
                     color=TOP_EDGE if layer > lo else BOTTOM_EDGE, lw=3 if layer in (lo, lo + 1) else 1.8)
    axes[1].set_ylim(-20, 20)

    # 3. a small-α pattern: pairs of disks
    g = np.asarray(fit["g_bottom"]) * 41.76
    r_half = rotation_matrix(np.deg2rad(3.5))
    axes[2].add_patch(Circle((0, 0), 2, fc="0.55", ec="k"))
    for gb in g:
        axes[2].add_patch(Circle(gb @ r_half.T, 2, fc=BOTTOM_FACE, ec=BOTTOM_EDGE, alpha=0.85))
        axes[2].add_patch(Circle(gb @ r_half, 2, fc=TOP_FACE, ec=TOP_EDGE, alpha=0.65))
    axes[2].set_xlim(-29, 29)
    axes[2].set_ylim(-29, 29)

    # 4. one overlap map over the scan
    inten = np.asarray(fit["intensity"])[0]
    axes[3].imshow(inten.T, origin="lower", cmap="magma", aspect="equal")

    # 5. known and fitted |U| side by side
    rigid = np.asarray(fit["u_rigid_structure"])                    # relaxation = U − rigid twist
    known = np.hypot(*(np.asarray(fit["u_groundtruth__interface"]) - rigid))
    fitted = np.hypot(*(np.asarray(fit["u_aligned__interface"]) - rigid))
    both = np.concatenate([known.T, np.full((known.shape[1], 3), np.nan), fitted.T], axis=1)
    axes[4].imshow(both, origin="lower", cmap="viridis", aspect="equal", vmin=0, vmax=max(np.nanmax(known), np.nanmax(fitted)))
    axes[4].text(0.25, 1.02, "known", transform=axes[4].transAxes, ha="center", va="bottom", fontsize=12)
    axes[4].text(0.75, 1.02, "fitted", transform=axes[4].transAxes, ha="center", va="bottom", fontsize=12)
    axes[4].text(0.5, -0.04, f"in-plane relaxation |U − U_rigid|\n6+6 on SiNx, 2 mrad: error {score:.2f}",
                 transform=axes[4].transAxes, ha="center", va="top", fontsize=12)

    # known structure (relaxed 6+6 at 1°): local twist between the interface layers
    twist = gt_summary["structure_info"]["theta_actual"] + f["local_rotation"][lo + 1] - f["local_rotation"][lo]
    gx = np.arange(0.0, 330.0, 1.5)
    KX, KY = np.meshgrid(gx, gx)
    ax_known.imshow(periodic_lookup(twist, x, y, cell, KX, KY), origin="lower", cmap="YlOrRd", vmin=0, vmax=2.5,
                    aspect="equal")

    for ax in axes + [ax_known]:
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(ax in (axes[3], axes[4], ax_known))
    axes[1].set_aspect("auto")

    # arrows: the chain, relax → known, known → score (dashed)
    def arrow(p0, p1, dashed=False, colour="0.25", rad=0.0):
        fig.add_artist(FancyArrowPatch(p0, p1, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=24,
                                       lw=2.5, color=colour, ls="--" if dashed else "-",
                                       connectionstyle=f"arc3,rad={rad}"))
    mid = y_top + H / 2
    for x0, x1 in zip(xs[:-1], xs[1:]):
        arrow((x0 + W + 0.003, mid), (x1 - 0.003, mid))
    arrow((xs[1] + W / 2, y_top - 0.003), (xs[1] + W / 2, y_bot + H + 0.003), colour=KNOWN_EDGE)
    arrow((xs[1] + W + 0.003, y_bot + H / 2), (xs[4] + W / 2, y_top - 0.003), dashed=True, colour=KNOWN_EDGE,
          rad=0.12)
    fig.text(0.6, 0.17, "known answer: used only to score the fit", ha="center", va="center", fontsize=14,
             color=KNOWN_EDGE, fontweight="bold")

    path = os.path.join(out, "explainer_5_pipeline.png")
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def carbon_side_view(name: str, n_half: int = 3, n_cells: int = 8):
    """Side view of an n_half + n_half carbon stack built from `configs/materials/<name>.yaml`
    (basis, stacking and termination as the structure builders use them), untwisted.

    Seen along a2 − a1, so the horizontal axis is the (a1 + a2) direction, along which the
    stacking shifts lie. Returns projected atoms (x, z, element, block) and bonds (pairs of
    (x, z)), with atoms and bonds that overlap in this view kept once."""
    from wse2_4dstem.structures.layers import CHALCOGEN_OFFSET, lattice_vectors

    mat = load_material(name)
    basis, period = mat.layer_basis(), mat.stacking_period()
    cell = lattice_vectors(mat.a_A)
    grid = np.array([(i, j) for i in range(-n_cells, n_cells + 1) for j in range(-n_cells, n_cells + 1)], float)
    atoms = []                                            # (x, y, z, element, block)
    for layer in range(2 * n_half):
        step = period[layer % len(period)]
        shift = step.shift_thirds / 3 * np.ones(2)
        for atom in basis:
            offset = np.asarray(CHALCOGEN_OFFSET[step.orientation]) if atom.site == "offset" else np.zeros(2)
            xy = (grid + shift + offset) @ cell
            z = layer * mat.d_interlayer_A + atom.z_A
            atoms += [(x, y, z, atom.element, int(layer >= n_half)) for x, y in xy]
    if mat.termination is not None:                       # H straight below / above the outer atoms
        heights = np.array([a[2] for a in atoms])
        for z_out, sign, block in ((heights.min(), -1, 0), (heights.max(), 1, 1)):
            outer = [a for a in atoms if abs(a[2] - z_out) < 1e-6]
            atoms += [(a[0], a[1], z_out + sign * mat.termination.bond_A, mat.termination.element, block)
                      for a in outer]
    xyz = np.array([a[:3] for a in atoms])
    element = np.array([a[3] for a in atoms])
    block = np.array([a[4] for a in atoms])
    along = np.array([np.sqrt(3) / 2, 0.5])               # unit vector along a1 + a2
    x = xyz[:, :2] @ along
    bonds = set()
    for i in range(len(xyz)):
        near = np.flatnonzero(np.linalg.norm(xyz - xyz[i], axis=1) < 1.7)
        for j in near[near > i]:
            if "H" in (element[i], element[j]) or (element[i] == element[j] == "C"):
                bonds.add(tuple(sorted([(round(x[i], 2), round(xyz[i, 2], 2)), (round(x[j], 2), round(xyz[j, 2], 2))])))
    seen, keep = set(), []
    for i in np.argsort(xyz[:, :2] @ np.array([-0.5, np.sqrt(3) / 2])):
        key = (round(x[i], 2), round(xyz[i, 2], 2))
        if key not in seen:
            seen.add(key)
            keep.append(i)
    keep = np.array(keep)
    return dict(x=x[keep], z=xyz[keep, 2], element=element[keep], block=block[keep], bonds=sorted(bonds),
                d=mat.d_interlayer_A, a=mat.a_A, n_half=n_half)


def explainer_carbon(out: str, n_layers: int = 6, width: float = 9.0, compact: bool = False) -> str:
    """Graphite and diamond (111) seen from the side at the same scale: just the structures
    (n_layers graphene sheets, or (111) bilayers), with the layer spacing. `compact`: a small version
    (fewer layers, a narrower strip, one-line titles) saved as explainer_6_carbon_structures_small.png."""
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 14})
    views = {"graphite": carbon_side_view("graphite", n_layers // 2),
             "diamond": carbon_side_view("diamond", n_layers // 2)}
    carbon_face, carbon_edge = "#9aa3b5", "#2f3440"
    heights = {}
    for name, v in views.items():
        c = v["element"] == "C"
        heights[name] = (v["z"][c].min() - 1.2, v["z"][c].max() + 1.2)
    tallest = max(h1 - h0 for h0, h1 in heights.values())
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.6) if compact else (12, 6.4), layout="constrained")
    if compact:
        fig.get_layout_engine().set(w_pad=0.0, wspace=0.0)
    for ax, (name, v) in zip(axes, views.items()):
        window = (-0.05, width + 0.05)
        carbon = v["element"] == "C"
        inside = (v["x"] >= window[0]) & (v["x"] <= window[1]) & carbon
        drawn = {(round(x, 2), round(z, 2)) for x, z in zip(v["x"][inside], v["z"][inside])}
        for (p, q) in v["bonds"]:
            if p in drawn and q in drawn:                      # C–C bonds only (no H caps)
                ax.plot([p[0], q[0]], [p[1], q[1]], color=BOND_COLOUR, lw=2.4, zorder=1)
        ax.scatter(v["x"][inside], v["z"][inside], s=120 if compact else 190, color=carbon_face, edgecolor=carbon_edge, lw=1.4,
                   zorder=3)
        xa = -0.8
        ax.annotate("", xy=(xa, v["d"]), xytext=(xa, 0), arrowprops=dict(arrowstyle="<->", lw=1.8))
        ax.text(xa - 0.25, v["d"] / 2, f"{v['d']:.2f} Å", ha="right", va="center", fontsize=14)
        h0, h1 = heights[name]
        centre = (h0 + h1) / 2
        ax.set_ylim(centre - tallest / 2, centre + tallest / 2)
        ax.set_xlim(-3.4, width + 0.6)
        ax.set_aspect("equal")
        ax.axis("off")
    ax = axes[1]                                          # x-z axes in the empty lower left of diamond
    x0, z0, length = -3.0, ax.get_ylim()[0] + 0.3, 1.3
    for dx, dz, label, offset in ((length, 0, "x", (0.2, 0)), (0, length, "z", (0, 0.2))):
        ax.annotate("", xy=(x0 + dx, z0 + dz), xytext=(x0, z0),
                    arrowprops=dict(arrowstyle="-|>", lw=1.6, color="black", mutation_scale=14))
        ax.text(x0 + dx + offset[0], z0 + dz + offset[1], label, ha="left" if dx else "center",
                va="center" if dx else "bottom", fontsize=14, fontstyle="italic")
    if compact:
        axes[0].set_title("Graphite", fontsize=16, fontweight="bold")
        axes[1].set_title("Diamond (111)", fontsize=16, fontweight="bold")
    else:
        axes[0].set_title("Graphite\nflat sheets, van der Waals between them", fontsize=16)
        axes[1].set_title("Diamond (111)\nbilayers, covalent bonds between them", fontsize=16)
    path = os.path.join(out, "explainer_6_carbon_structures_small.png" if compact
                        else "explainer_6_carbon_structures.png")
    fig.savefig(path, dpi=250, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="figures/powerpoint")
    parser.add_argument("--only", type=int, help="make only this figure number")
    parser.add_argument("--data", default="../wse2_data", help="HPC results (for Fig. 3)")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    figures = {1: explainer_structure, 2: explainer_samples,
               3: lambda out: explainer_moire(out, args.data),
               4: lambda out: explainer_fourdstem(out, args.data),
               5: lambda out: explainer_pipeline(out, args.data),
               6: lambda out: [explainer_carbon(out),
                               explainer_carbon(out, n_layers=4, width=6.0, compact=True)]}
    for number, make in figures.items():
        if args.only in (None, number):
            print(make(args.out))


if __name__ == "__main__":
    main()
