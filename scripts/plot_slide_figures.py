"""Slide versions of figures from notebooks/project_figures.ipynb (larger text, no references to
other figure numbers).

    python scripts/plot_slide_figures.py --out figures/powerpoint

The notebook's setup cells (imports, SOURCES and the helpers) are run first, so the data and the
numbers are exactly those of the notebook; only the drawing differs.

Fig. 4a (`slide_fig4a_depth.png`): antiparallel 6+6: in-plane movement against depth with the elastic
prediction (parallel stacks as thin lines), and the difference.
Fig. 4c (`slide_fig4c_thickness.png`): antiparallel 1+1 to 10+10 at 1°: in-plane movement and bend per
layer, and the interface layer against thickness.
Fig. 4d (`slide_fig4d_elastic_prediction.png`): parallel 6+6: in-plane movement against depth with the
elastic prediction, and the difference.
Fig. 5a (`slide_fig5a_interface_gap.png`): the interface gap in antiparallel 6+6 (free-standing):
map at 2° with the line A′B → 2H → AB′ → A′B, and the gap along it at 1, 2 and 3°.
Fig. 5b (`slide_fig5b_cross_sections.png`): side view of all 12 layers along that line, free-standing
and on the SiNx wall, at 1, 2 and 3°.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "project_figures.ipynb"
SETUP_CELLS = (1, 2, 3)          # setup, SOURCES, helpers


def notebook_namespace() -> dict:
    """Run the notebook's setup cells and return their names."""
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    namespace: dict = {}
    for index in SETUP_CELLS:
        source = "".join(cells[index]["source"])
        if not source.startswith(("# Setup", "# Data for each figure", "# Helpers")):
            raise RuntimeError(f"notebook cell {index} is not a setup cell any more: {source[:60]!r}")
        exec(compile(source, f"{NOTEBOOK.name}[{index}]", "exec"), namespace)
    return namespace


def slide_fig5a(out: str, ns: dict) -> str:
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15,
                         "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 14})
    source, load_maps, SOURCES = ns["source"], ns["load_maps"], ns["SOURCES"]
    anti = {label: load_maps(source("anti-supports", label)) for label in SOURCES["anti-supports"]
            if "free-standing" in label}
    bilayer = json.loads(source("isolated bilayers", "relaxed layers").read_text(encoding="utf-8"))["stackings"]
    for label, maps in anti.items():
        assert ns["anti_points"](maps) == (1 / 3, 2 / 3), label

    example = anti["2° | free-standing"]
    n = int(example.meta["structure_info"]["n_bottom"])
    fig, (left, right) = plt.subplots(1, 2, figsize=(15, 5.8), width_ratios=(1, 1.45), layout="constrained")

    gap, width, height = ns["repeated"](example, example.fields["interlayer_spacing"][n - 1], width=2.6, height=2.6)
    lo, hi = ns["GAP_LIMITS"]
    image = left.imshow(gap, origin="lower", cmap=ns["colormap"]("sequential"), vmin=lo, vmax=hi,
                        extent=(0, width, 0, height))
    cell_nm = np.array(example.meta["cell_xy_A"]) / 10
    step = cell_nm[0] + cell_nm[1]
    start = ns["ANTI_START"] * step
    left.plot(*zip(start, start + step), color=ns["INK"], linewidth=2)
    for name, places in ns["ANTI_POINTS"].items():
        for f in places:
            x, y = start + f * step
            left.plot(x, y, "o", color="white", markeredgecolor=ns["INK"], markersize=9)
            left.annotate(name, (x, y), xytext=(-10, -4) if name == "A′B" else (10, -4),
                          ha="right" if name == "A′B" else "left", textcoords="offset points", fontsize=15,
                          fontweight="bold", color=ns["INK"],
                          bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.0})
    margin = 0.3 * np.linalg.norm(cell_nm[0])
    left.set(title="Interface gap at 2°", xlim=(start[0] - margin, start[0] + step[0] + margin),
             ylim=(start[1] - margin, start[1] + step[1] + margin))
    left.axis("off")
    bar = 10                                                                       # nm
    x0, y0 = start[0] - margin + 0.5, start[1] - margin + 0.6
    left.plot([x0, x0 + bar], [y0, y0], color="white", linewidth=4, solid_capstyle="butt")
    left.text(x0 + bar / 2, y0 + 0.5, f"{bar} nm", color="white", ha="center", va="bottom", fontsize=14,
              fontweight="bold")
    fig.colorbar(image, ax=left, shrink=0.85, extend="max", label="gap, W–W (Å)")

    t = ns["t"]
    for angle, colour in ns["ANGLE_COLOURS"].items():
        maps = anti[f"{angle} | free-standing"]
        right.plot(t, ns["along_path"](maps, maps.fields["interlayer_spacing"][n - 1], t, ns["ANTI_START"]),
                   color=colour, linewidth=3, label=angle)
    for stacking, text, side, x_text in (("antiparallel_XX", "isolated A′B bilayer", "bottom", 0.015),
                                         ("antiparallel_MM", "isolated AB′", "top", 0.985),
                                         ("antiparallel_2H", "isolated 2H", "top", 0.015)):
        level = bilayer[stacking]["d_relaxed_A"]
        right.axhline(level, color=ns["SECONDARY"], linewidth=1.3, linestyle="--", zorder=0)
        right.text(x_text, level + (0.01 if side == "bottom" else -0.01), f"{text}: {level:.2f} Å",
                   fontsize=13, color=ns["SECONDARY"], ha="left" if x_text < 0.5 else "right", va=side)
    ns["mark_path"](right, ns["ANTI_POINTS"])
    right.set_xticks(right.get_xticks(), [tick.get_text() for tick in right.get_xticklabels()], fontsize=15)
    right.set(ylabel="interface gap, W–W (Å)", title="Gap along the line (6+6, free-standing)",
              xlim=(0, 1), ylim=(6.55, 7.4))
    right.legend(loc="center", bbox_to_anchor=(0.5, 0.6), title="twist")

    path = os.path.join(out, "slide_fig5a_interface_gap.png")
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    return path


def slide_fig5b(out: str, ns: dict) -> str:
    """Antiparallel 6+6 cross-sections along A′B → 2H → AB′ → A′B: free-standing (top row) and on
    the SiNx wall (bottom row), 1–3°. Heights relative to the 2H point, enlarged × 10 (as the notebook)."""
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15,
                         "xtick.labelsize": 14, "ytick.labelsize": 13})
    scale, spacing = 10, 6.62
    supports = ("free-standing", "SiNx wall")
    source, load_maps, t = ns["source"], ns["load_maps"], ns["t"]
    along, start, points = ns["along_path"], ns["ANTI_START"], ns["ANTI_POINTS"]
    anti = {label: load_maps(source("anti-supports", label)) for label in ns["SOURCES"]["anti-supports"]}
    for label, maps in anti.items():
        assert ns["anti_points"](maps) == (1 / 3, 2 / 3), label

    fig, axes = plt.subplots(2, 3, figsize=(15, 10), sharey=True, layout="constrained")
    for row, support in zip(axes, supports):
        for axis, (angle, colour) in zip(row, ns["ANGLE_COLOURS"].items()):
            maps = anti[f"{angle} | {support}"]
            n = int(maps.meta["structure_info"]["n_bottom"])
            for layer, displacement in enumerate(maps.fields["displacement"]):
                height = along(maps, displacement[2], t, start)
                reference = along(maps, displacement[2], points["2H"], start).mean()
                facing = layer in (n - 1, n)
                axis.plot(t, (layer - n + 0.5) * spacing + scale * (height - reference),
                          color=colour if facing else ns["SECONDARY"], linewidth=3.2 if facing else 1.6)
            if support == "SiNx wall":
                wall = -(n - 0.5) * spacing - 0.6 * spacing
                axis.axhline(wall, color=ns["INK"], linewidth=4)
                axis.text(0.02, wall - 0.12 * spacing, "SiNx", ha="left", va="top", fontsize=13,
                          fontweight="bold", color=ns["INK"])
            ns["mark_path"](axis, points)
            axis.set_xticks(axis.get_xticks(), [tick.get_text() for tick in axis.get_xticklabels()], fontsize=14)
            axis.set(title=f"{angle}, {support}", xlim=(0, 1),
                     ylim=(-(n + 1.6) * spacing, (n + 0.9) * spacing))
        row[0].set_yticks([(layer - n + 0.5) * spacing for layer in range(2 * n)],
                          [f"{n - 1 - layer}" for layer in range(n)] + [f"{j}" for j in range(n)])
        row[0].set_ylabel("layer (0 = interface)")
        for text, y in (("top block", 0.985), ("bottom block", 0.015)):
            axes[0, 0].text(0.985, y, text, transform=axes[0, 0].transAxes, ha="right", va="top" if y > 0.5 else "bottom",
                        fontsize=13, color=ns["SECONDARY"], fontstyle="italic")
    fig.suptitle("Antiparallel 6+6: side view along A′B → 2H → AB′ → A′B (height changes × 10)", fontsize=17)

    path = os.path.join(out, "slide_fig5b_cross_sections.png")
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    return path


SAMPLE_13DEG = "groundtruth/anti_1p1_13p3deg_fine_20261217-134736/groundtruth.npz"   # under LOCAL; 13.17°, 0.25 Å grid


def slide_fig3b_13deg(out: str, ns: dict) -> str:
    """Fig. 3b (antiparallel 1+1, gap maps at 0.5–3°) with a fifth panel: the 13.3° sample, relaxed at the
    nearest commensurate angle 13.17°. Same colours and the same "twist removed" as the notebook."""
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 15, "axes.titlesize": 15, "axes.labelsize": 15, "ytick.labelsize": 14})
    load_maps, ink = ns["load_maps"], ns["INK"]
    cases = {label: ns["source"]("fig-03b", label) for label in ns["SOURCES"]["fig-03b"]}
    cases["13.3° sample"] = ns["LOCAL"] / SAMPLE_13DEG
    lo, hi = ns["GAP_LIMITS"]
    fig, axes = plt.subplots(1, len(cases), figsize=(19, 5.4), layout="constrained")
    for axis, (label, path) in zip(axes, cases.items()):
        maps = load_maps(path)
        info = maps.meta["structure_info"]
        gap, width, height = ns["repeated"](maps, maps.fields["interlayer_spacing"][0])
        image = axis.imshow(gap, origin="lower", cmap=ns["colormap"]("sequential"), interpolation="none",
                            vmin=lo, vmax=hi, extent=(0, width, 0, height))
        period = info["moire_period_A"] / 10
        axis.set_title(f"θ = {info['theta_actual']:.2f}°, L = {period:.1f} nm\n"
                       f"twist removed: {ns['twist_removed'](maps):.0f} %")
        x0, x1, y0, y1 = image.get_extent()
        bar = 20 if period > 30 else 10 if period > 15 else 5 if period > 4 else 1        # nm
        left, bottom = x0 + 0.06 * (x1 - x0), y0 - 0.05 * (y1 - y0)
        axis.plot([left, left + bar], [bottom] * 2, color=ink, linewidth=3, solid_capstyle="butt", clip_on=False)
        axis.text(left + bar + 0.04 * (x1 - x0), bottom, f"{bar} nm", fontsize=14, va="center", color=ink)
        axis.set(xlim=(x0, x1), ylim=(y0, y1))
        axis.axis("off")
    axes[-1].text(0.5, -0.1, "relaxed at 13.17°, the nearest\nrepeating cell", transform=axes[-1].transAxes,
                  ha="center", va="top", fontsize=13, color=ns["SECONDARY"])
    fig.colorbar(image, ax=axes, shrink=0.8, extend="max", label="gap: W–W spacing (Å)")

    path = os.path.join(out, "slide_fig3b_domains_13deg.png")
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    return path


def slide_6p6_one_piece(out: str, ns: dict) -> str:
    """6+6 fitted with the 1+1 method (rigid library: each block moves as one piece), 80 kV, 2°, 2 mrad:
    known relaxation next to the fits without and with SiNx, on one colour scale (the notebook's Fig. 9 fits)."""
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15,
                         "xtick.labelsize": 13, "ytick.labelsize": 13})
    bi, findings = ns["bi"], ns["findings"]
    fits = {"no SiNx": bi.load_fit(ns["source"]("fig-09a", "6+6 | rigid library | 2 mrad")),
            "on 20 nm SiNx": bi.load_fit(ns["source"]("fig-09b", "6+6 | rigid library | 2 mrad"))}
    first = fits["no SiNx"]
    a, theta = float(first["meta"]["a_A"]), float(first["meta"]["theta_deg"])

    def size(fit, u):
        return np.linalg.norm(findings.reconstruction_part(u, fit["u_rigid_structure"], a, theta), axis=0)

    panels = [("known structure", size(first, first["u_groundtruth__interface"]), None)]
    for label, fit in fits.items():
        assert np.allclose(fit["u_groundtruth__interface"], first["u_groundtruth__interface"])
        numbers = ns["fit_numbers"](fit)
        panels.append((f"fitted, {label}", size(fit, ns["fitted"](fit)[0]), numbers))
    largest = panels[0][1].max()
    x, y = first["x"] / 10, first["y"] / 10
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.9), sharey=True, layout="constrained")
    for axis, (title, values, numbers) in zip(axes, panels):
        image = axis.imshow(values.T, origin="lower", cmap=ns["colormap"]("sequential"), vmin=0, vmax=largest,
                            interpolation="none", extent=(x[0], x[-1], y[0], y[-1]))
        axis.set_title(title)
        axis.set_xlabel("x (nm)")
        axis.grid(False)
        if numbers is not None:
            axis.text(0.5, -0.2, f"size found: {100 * numbers['slope']:.0f} % of the true size\n"
                                 f"error/relaxation: {numbers['error_over_reconstruction']:.2f}",
                      transform=axis.transAxes, ha="center", va="top", fontsize=14)
    axes[0].set_ylabel("y (nm)")
    fig.colorbar(image, ax=axes, shrink=0.85, label="in-plane relaxation (Å)")
    fig.suptitle("6+6 fitted as in 1+1: each block assumed to move as one piece (80 kV, 2°, α = 2 mrad)",
                 fontsize=17)

    path = os.path.join(out, "slide_6p6_one_piece.png")
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    return path


def slide_depth_explainer(out: str, ns: dict) -> str:
    """Why a block-as-one-piece fit finds the 6+6 relaxation too small: side views of 1+1 and 6+6 with each
    layer's in-plane movement (parallel 6+6 at 2°, the depth profile of the 4D-STEM structures), and the block
    average the disks see. Plain average over layers: a simplification (the scattering weights layers unevenly)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, Rectangle
    import numpy as np

    cases = json.loads(ns["source"]("parallel-depth", "in-plane depth profiles and predictions")
                       .read_text(encoding="utf-8"))["cases"]
    w = np.array(next(case for case in cases if case["label"] == "WSe2 6+6 2°")["blocks"]["bottom"]["w"])
    average = w.mean()
    ink, secondary = ns["INK"], ns["SECONDARY"]
    bottom_face, top_face = "#c9d4ee", "#f7dcaa"
    bottom_edge, top_edge = "#3b4a8f", "#b8730c"
    accent = "crimson"
    L = 2.2                                                  # arrow length for w = 1

    def arrow(axis, x, y, length, colour, width=3.0):
        if abs(length) < 0.12:                       # too short for an arrow: a dot
            axis.plot(x, y, "o", color=colour, markersize=4)
            return
        head = min(18.0, 40.0 * abs(length))          # head no longer than the arrow
        axis.add_patch(FancyArrowPatch((x, y), (x + length, y), arrowstyle="-|>", mutation_scale=head,
                                       shrinkA=0, shrinkB=0, color=colour, linewidth=width))

    def stack(axis, weights, x0=0.0):
        """Bottom block below y = 0, top block above; layer 0 next to the interface. Top moves right, bottom left."""
        n = len(weights)
        for j, wj in enumerate(weights):
            for side, face, edge, sign in ((1, top_face, top_edge, 1), (-1, bottom_face, bottom_edge, -1)):
                yc = side * (0.5 + j)
                axis.add_patch(Rectangle((x0 - 1.6, yc - 0.32), 3.2, 0.64, facecolor=face, edgecolor=edge,
                                         linewidth=2.2 if j == 0 else 1.0))
                arrow(axis, x0, yc, sign * L * wj, accent if j == 0 else ink)
        axis.axhline(0, color=secondary, linewidth=1, linestyle=":", xmin=0.02, xmax=0.98)
        return n

    spans = (6.4, 9.0, 8.2)                                   # x ranges below: panel widths match them
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 7.4), width_ratios=spans)
    for axis in axes:
        axis.set_aspect("equal")
        axis.axis("off")

    # 1+1
    ax = axes[0]
    stack(ax, [1.0])
    ax.set(xlim=(-3.2, 3.2), ylim=(-6.6, 6.6))
    ax.set_title("1+1", fontsize=18, fontweight="bold")
    ax.text(0, -2.0, "each disk:\none layer\n\nthe fit sees\nthe interface\nmovement",
            ha="center", va="top", fontsize=15)

    # 6+6 as one piece
    ax = axes[1]
    stack(ax, w, x0=-0.6)
    for side, sign, edge in ((1, 1, top_edge), (-1, -1, bottom_edge)):
        yc = side * 3.0
        ax.add_patch(Rectangle((2.55, yc - 2.9), 0.9, 5.8, facecolor="none", edgecolor=edge, linewidth=1.5,
                               linestyle="--"))
        arrow(ax, 3.0, yc, sign * L * average, ink, width=4)
    ax.text(3.6, 3.0, "block\naverage", ha="left", va="center", fontsize=14)
    ax.set(xlim=(-3.4, 5.6), ylim=(-6.6, 6.6))
    ax.set_title("6+6, block as one piece", fontsize=18, fontweight="bold")
    for j, wj in enumerate(w[:3]):
        ax.text(-2.4, 0.5 + j, f"{wj:.2f}", ha="right", va="center", fontsize=13, color=accent if j == 0 else ink)
    ax.text(1.1, -6.3, f"disks see ≈ the block average:\n{average:.2f} of the interface movement",
            ha="center", va="top", fontsize=15)

    # 6+6 with the depth profile
    ax = axes[2]
    stack(ax, w, x0=-0.6)
    yy = np.array([0.5 + j for j in range(len(w))])
    for side in (1, -1):
        ax.plot(-0.6 + side * L * w, side * yy, "--", color=secondary, linewidth=1.8)
    ax.text(2.0, 4.5, "assumed\nfading\nprofile", ha="left", va="center", fontsize=14, color=ink)
    ax.set(xlim=(-3.4, 4.8), ylim=(-6.6, 6.6))
    ax.set_title("6+6 with a depth profile", fontsize=18, fontweight="bold")
    ax.text(0.4, -6.3, "the fit finds one amplitude\nfor the whole profile",
            ha="center", va="top", fontsize=15)

    fig.text(0.5, 0.0, "Arrows: in-plane movement of each layer (top block one way, bottom block the other);\n"
             "interface layers outlined, red arrows. 6+6 values: parallel stack at 2°.",
             ha="center", va="top", fontsize=12.5, color=ink)
    fig.subplots_adjust(left=0.0, right=1.0, top=0.93, bottom=0.1, wspace=0.0)

    path = os.path.join(out, "slide_6p6_depth_explainer.png")
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return path


# row name → (stack, model, source per case); all fits 80 kV, 2°, 2 mrad
FIT_ROWS = {
    "1p1": ("1+1", "rigid blocks", {"no SiNx": ("fig-08", "no SiNx"), "SiNx": ("fig-08", "SiNx")}),
    "6p6_one_piece": ("6+6", "rigid blocks", {"no SiNx": ("fig-09a", "6+6 | rigid library | 2 mrad"),
                                           "SiNx": ("fig-09b", "6+6 | rigid library | 2 mrad")}),
    "6p6": ("6+6", "depth profile", {"no SiNx": ("fig-10", "no SiNx"), "SiNx": ("fig-10", "SiNx")}),
}
MODEL_TITLES = {"rigid blocks": "fitted as rigid blocks", "depth profile": "fitted with a depth profile"}
FIT_FIGURES = {"slide_fits_1p1_6p6.png": ("1p1", "6p6"),                  # 1+1 against 6+6
               "slide_fits_6p6_models.png": ("6p6_one_piece", "6p6"),     # 6+6 without and with the depth model
               "slide_fits_one_piece.png": ("1p1", "6p6_one_piece")}      # the 1+1 method on 1+1 and on 6+6


def slide_fits(out: str, ns: dict) -> list[str]:
    """Known relaxation, fitted without and with SiNx, and the error of each (80 kV, 2°, 2 mrad), one row per
    FIT_ROWS entry. Two-row figures (FIT_FIGURES) and one file per row, all with the same panel sizes and one
    colour scale across every file, so they can be compared and put on consecutive slides."""
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.size": 15, "axes.titlesize": 15, "axes.labelsize": 15,
                         "xtick.labelsize": 13, "ytick.labelsize": 13})
    bi, findings = ns["bi"], ns["findings"]
    rows = {}
    for name, (stack, model, sources) in FIT_ROWS.items():
        fits = {label: bi.load_fit(ns["source"](*where)) for label, where in sources.items()}
        first = fits["no SiNx"]
        a, theta = float(first["meta"]["a_A"]), float(first["meta"]["theta_deg"])
        truth = first["u_groundtruth__interface"]

        def size(fit, u):
            return np.linalg.norm(findings.reconstruction_part(u, fit["u_rigid_structure"], a, theta), axis=0)

        panels = [("known", size(first, truth))]
        errors = []
        for label, fit in fits.items():
            assert np.allclose(fit["u_groundtruth__interface"], truth)
            u = ns["fitted"](fit)[0]
            score = ns["fit_numbers"](fit)["error_over_reconstruction"]
            panels.append((f"fitted, {label}", size(fit, u)))
            errors.append((f"error, {label}: {score:.2f}", np.linalg.norm(u - truth, axis=0)))
        rows[name] = dict(panels=panels + errors, x=first["x"] / 10, y=first["y"] / 10, stack=stack, model=model)
    largest = max(values.max() for row in rows.values() for _, values in row["panels"])

    def draw(row_axes, row, show_model=True):
        x, y = row["x"], row["y"]
        for axis, (title, values) in zip(row_axes, row["panels"]):
            image = axis.imshow(values.T, origin="lower", cmap=ns["colormap"]("sequential"), vmin=0, vmax=largest,
                                interpolation="none", extent=(x[0], x[-1], y[0], y[-1]))
            axis.set_title(title)
            axis.grid(False)
            axis.set_xticks(range(0, 10, 2))
            axis.set_yticks(range(0, 9, 2))
            if axis is not row_axes[0]:
                axis.tick_params(labelleft=False)
        name = f"$\\bf{{{row['stack']}}}$, {row['model']}" if show_model else f"$\\bf{{{row['stack']}}}$"
        row_axes[0].set_ylabel(f"{name}\ny (nm)", fontsize=15)
        return image

    def finish(fig, axes, image, name):
        fig.colorbar(image, ax=axes, shrink=0.9, label="size (Å)")
        path = os.path.join(out, name)
        fig.savefig(path, dpi=200, facecolor="white")
        plt.close(fig)
        return path

    paths = []
    for file_name, names in FIT_FIGURES.items():
        fig, axes = plt.subplots(2, 5, figsize=(19, 8.4), layout="constrained")
        models = {rows[name]["model"] for name in names}
        shared = MODEL_TITLES[models.pop()] if len(models) == 1 else None   # one model: say it in the title
        for row_axes, name in zip(axes, names):
            image = draw(row_axes, rows[name], show_model=shared is None)
        for axis in axes[0]:
            axis.tick_params(labelbottom=False)
        for axis in axes[1]:
            axis.set_xlabel("x (nm)")
        fig.suptitle(f"In-plane relaxation{', ' + shared if shared else ''}, 80 kV, 2°, α = 2 mrad", fontsize=16)
        paths.append(finish(fig, axes, image, file_name))
    for name, row in rows.items():
        fig, axes = plt.subplots(1, 5, figsize=(19, 4.6), layout="constrained")
        image = draw(axes, row)
        for axis in axes:
            axis.set_xlabel("x (nm)")
        paths.append(finish(fig, axes, image, f"slide_fits_{name}.png"))
    return paths


def slide_fig7(out: str, ns: dict) -> str:
    """Simple version of Fig. 7 (80 kV, 2°, 2 mrad): disk contrast (std/mean across the scan) per stack and
    ring, one point per case with a bar from the lowest to the highest disk. Twisted (2°) against untwisted
    (0°), where the three untwisted stackings (2H, MX, XM) are pooled into one background bar."""
    import matplotlib.pyplot as plt
    import numpy as np
    from wse2_4dstem.analysis.disk_maps import contrast_statistics, load_disk_maps

    plt.rcParams.update({"font.size": 15, "axes.titlesize": 17, "axes.labelsize": 16,
                         "xtick.labelsize": 15, "ytick.labelsize": 14, "legend.fontsize": 14})
    bi, source = ns["bi"], ns["source"]
    groups = [("1+1", "10"), ("1+1", "11"), ("6+6", "10"), ("6+6", "11")]
    styles = {"twisted": (ns["PARALLEL_COLOUR"], "o", "twisted (2°): moiré signal"),
              "untwisted": (ns["MUTED"], "s", "untwisted (0°): background")}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), sharey=True, layout="constrained")
    for axis, key, title in zip(axes, ("fig-07a", "fig-07b"), ("Without SiNx", "On 20 nm SiNx")):
        disks = {(stack, ring, kind): [] for stack, ring in groups for kind in styles}
        for label in ns["SOURCES"][key]:
            stack, case = label.split(" ", 1)
            if case == "twisted":
                fit = bi.load_fit(source(key, label))
                intensity, family = fit["intensity"], fit["family"]
            else:
                maps = load_disk_maps(source(key, label))
                intensity, family = maps.intensity, maps.family
            kind = "twisted" if case == "twisted" else "untwisted"
            for ring, numbers in contrast_statistics(intensity, [str(f) for f in family]).items():
                disks[stack, ring, kind].extend(np.asarray(numbers["per_disk"]))
        for kind, (colour, marker, name) in styles.items():
            for g, (stack, ring) in enumerate(groups):
                values = np.array(disks[stack, ring, kind])
                x = g + (-0.13 if kind == "twisted" else 0.13)
                axis.errorbar(x, values.mean(), yerr=[[values.mean() - values.min()], [values.max() - values.mean()]],
                              fmt=marker, color=colour, markersize=11, elinewidth=2.5, capsize=6, capthick=2,
                              markeredgecolor="white", markeredgewidth=1, label=name if g == 0 else None)
        axis.set_xticks(range(len(groups)), [f"{stack}\n{{{ring[0]},{ring[1]}}}" for stack, ring in groups])
        axis.set(title=title, ylim=(0, 1), xlim=(-0.5, len(groups) - 0.5))
        axis.grid(axis="x", visible=False)
    axes[0].set_ylabel("disk contrast (std/mean)")
    axes[0].legend(loc="center left", bbox_to_anchor=(0.0, 0.42), frameon=False)
    fig.suptitle("Disk contrast, 80 kV, 2°, α = 2 mrad (point: mean over the disks; bar: lowest to highest disk)",
                 fontsize=15)
    path = os.path.join(out, "slide_fig7_disk_contrast_simple.png")
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    return path


def slide_fig4a(out: str, ns: dict) -> str:
    """Antiparallel 6+6 (bottom block, free-standing): in-plane movement against depth with the elastic
    prediction and, as thin lines, the parallel stacks; the difference from the prediction (as the notebook's Fig. 4a)."""
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15,
                         "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 14})
    ink, secondary, source = ns["INK"], ns["SECONDARY"], ns["source"]
    parallel = json.loads(source("parallel-depth", "in-plane depth profiles and predictions").read_text(encoding="utf-8"))
    parallel = {case["label"].split()[-1]: case for case in parallel["cases"] if case["group"] == "WSe2"}
    anti = json.loads(source("anti-depth", "antiparallel, free-standing (05c)").read_text(encoding="utf-8"))
    anti = {case["label"].split()[-1]: case for case in anti["cases"]}
    floor = -28

    fig, (left, right) = plt.subplots(1, 2, figsize=(15, 6.6), width_ratios=(1.25, 1), layout="constrained")
    for (angle, colour), marker in zip(ns["ANGLE_COLOURS"].items(), "o^s"):
        block = anti[angle]["blocks"]["bottom"]
        w, predicted = np.array(block["w"]), np.array(block["predicted_spectral"])
        layers = np.array(block["depth_layers"])
        error = 100 * (w / predicted - 1)
        left.plot(layers, parallel[angle]["blocks"]["bottom"]["w"], "-", color=colour, linewidth=1.6, alpha=0.6)
        left.plot(layers, predicted, "--", color=ink, linewidth=2, zorder=5)
        for axis, values, chosen in ((left, w, layers >= 0), (right, error, layers > 0)):
            shown = np.maximum(values, floor + 1.5) if axis is right else values
            axis.plot(layers[chosen], shown[chosen], marker, color=colour, markersize=13,
                      markeredgecolor="white", markeredgewidth=1.0, label=f"{angle}, antiparallel" if axis is left else None)
        for j in np.flatnonzero((error < floor) & (layers > 0)):
            right.annotate(f"{error[j]:.0f} %", (layers[j], floor + 1.5), xytext=(-10, 0), textcoords="offset points",
                           ha="right", va="center", fontsize=13, color=colour)
    left.plot([], [], "-", color=secondary, linewidth=1.6, alpha=0.6, label="parallel (thin lines)")
    left.plot([], [], "--", color=ink, linewidth=2, label="elastic prediction")
    left.set(yscale="log", ylim=(1e-5, 1.5), xlabel="layers from the interface",
             ylabel="in-plane movement (interface layer = 1)", title="Simulation and prediction")
    right.axhline(0, color=ink, linewidth=2, linestyle="--")
    right.text(5.3, 1.2, "prediction", fontsize=13, color=secondary, ha="right", va="bottom")
    right.set(xlabel="layers from the interface", ylabel="simulation vs prediction (%)", title="Difference",
              ylim=(floor, 8), xlim=(0.6, 5.4), xticks=range(1, 6))
    fig.legend(*left.get_legend_handles_labels(), loc="outside lower center", ncols=5)
    fig.suptitle("Antiparallel 6+6 at 1–3°, free-standing (bottom block)", fontsize=17)

    path = os.path.join(out, "slide_fig4a_depth.png")
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    return path


def slide_fig4c(out: str, ns: dict) -> str:
    """Antiparallel stacks from 1+1 to 10+10 at 1° (free-standing, bottom block): in-plane movement and bend
    per layer, and the interface layer against stack thickness (as the notebook's Fig. 4c)."""
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from wse2_4dstem.analysis.depth_comparison import _layer_field

    plt.rcParams.update({"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15,
                         "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 13})
    source, load_maps = ns["source"], ns["load_maps"]
    stacks = {label: load_maps(source("anti-thickness", label)) for label in ns["SOURCES"]["anti-thickness"]}
    shades = dict(zip(stacks, ns["colormap"]("sequential")(np.linspace(0.3, 1.0, len(stacks)))))
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(17, 6.2), width_ratios=(1, 1, 0.95), layout="constrained")
    rows = []
    for label, maps in stacks.items():
        n = int(maps.meta["structure_info"]["n_bottom"])
        layers = np.arange(n)
        gap = maps.fields["interlayer_spacing"][n - 1]
        high, _ = ns["anti_points"](maps)
        inplane = np.array([np.sqrt((_layer_field(maps, n - 1 - j, 60) ** 2).sum(-1).mean()) for j in layers])
        bend = -ns["anti_bend"](maps, range(n - 1, -1, -1))
        style = dict(color=shades[label], linewidth=2.6, marker="o", markersize=8, markeredgecolor="white",
                     markeredgewidth=0.8)
        left.plot(layers, inplane, **style, label=label)
        middle.plot(layers, bend, **style)
        rows.append({"n": n, "inplane": inplane[0], "bend": bend[0], "gap": ns["along_path"](maps, gap, high)[0]})
    table = pd.DataFrame(rows)
    for column, name, marker, line, colour in (("inplane", "in-plane movement", "o", "-", ns["INK"]),
                                               ("bend", "bend", "s", "--", ns["SECONDARY"]),
                                               ("gap", "gap at A′B − 6.62 Å", "^", ":", ns["SECONDARY"])):
        values = table[column] - (6.62 if column == "gap" else 0)
        right.plot(table["n"], 100 * (values / values.iloc[-1] - 1), marker=marker, color=colour, linestyle=line,
                   linewidth=2.4, markersize=9, label=name)
    right.axhline(0, color=ns["MUTED"], linewidth=1.2)
    left.set(yscale="log", xlabel="layer (0 = interface)", ylabel="in-plane movement, rms (Å)",
             title="In-plane, through the block", xticks=range(0, 10, 2))
    middle.set(xlabel="layer (0 = interface)", ylabel="bend: height at 2H − height at A′B (Å)",
               title="Out-of-plane, through the block", ylim=(0, 0.3), xticks=range(0, 10, 2))
    right.set(xlabel="layers per block", ylabel="interface layer vs 10+10 (%)", title="Interface layer vs thickness",
              xticks=table["n"], ylim=(-2, 40))
    right.legend(loc="upper right")
    left.legend(title="stack", ncols=2, loc="lower left", title_fontsize=13)
    fig.suptitle("Antiparallel stacks at 1°, free-standing (bottom block)", fontsize=17)

    path = os.path.join(out, "slide_fig4c_thickness.png")
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    return path


def slide_fig4d(out: str, ns: dict) -> str:
    """Parallel 6+6 (bottom block, free-standing): in-plane movement against depth with the elastic
    prediction, and the difference between them (as the notebook's Fig. 4d)."""
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15,
                         "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 14})
    ink, secondary = ns["INK"], ns["SECONDARY"]
    summary = ns["source"]("parallel-depth", "in-plane depth profiles and predictions")
    cases = json.loads(summary.read_text(encoding="utf-8"))["cases"]
    cases = {case["label"].split()[-1]: case for case in cases if case["group"] == "WSe2"}
    uncertain = 1e-3

    fig, (left, right) = plt.subplots(1, 2, figsize=(15, 6.6), width_ratios=(1.25, 1), layout="constrained")
    left.axhspan(1e-5, uncertain, color="#f0efec", zorder=0, linewidth=0)
    for (angle, colour), marker in zip(ns["ANGLE_COLOURS"].items(), "o^s"):
        block = cases[angle]["blocks"]["bottom"]
        w, predicted = np.array(block["w"]), np.array(block["predicted_spectral"])
        layers = np.array(block["depth_layers"])
        sure = w >= uncertain
        error = 100 * (w / predicted - 1)
        for axis, values, chosen in ((left, w, layers >= 0), (right, error, layers > 0)):
            axis.plot(layers[chosen & sure], values[chosen & sure], marker, color=colour, markersize=13,
                      markeredgecolor="white", markeredgewidth=1.0,
                      label=f"{angle}, simulation" if axis is left else None)
            axis.plot(layers[chosen & ~sure], values[chosen & ~sure], marker, markerfacecolor="white",
                      markeredgecolor=colour, markersize=12, markeredgewidth=2)
        left.plot(layers, predicted, "--", color=ink, linewidth=2, zorder=5)
    left.plot([], [], "--", color=ink, linewidth=2, label="elastic prediction")
    left.plot([], [], "o", markerfacecolor="white", markeredgecolor=secondary, markersize=12, markeredgewidth=2,
              label="less certain (< 0.001)")
    left.set(yscale="log", ylim=(1e-5, 1.5), xlabel="layers from the interface",
             ylabel="in-plane movement (interface layer = 1)", title="Simulation and prediction")
    right.axhline(0, color=ink, linewidth=2, linestyle="--")
    right.text(5.3, 1.2, "prediction", fontsize=13, color=secondary, ha="right", va="bottom")
    floor = -28
    for line in right.lines:
        x, y = (np.asarray(values, float) for values in line.get_data())
        if line.get_marker() not in (None, "None", "") and (y < floor).any():
            for xi, yi in zip(x[y < floor], y[y < floor]):
                right.annotate(f"{yi:.0f} %", (xi, floor + 1.5), xytext=(-10, 0), textcoords="offset points",
                               ha="right", va="center", fontsize=13, color=line.get_markeredgecolor())
            line.set_data(x, np.maximum(y, floor + 1.5))
    right.set(xlabel="layers from the interface", ylabel="simulation vs prediction (%)", title="Difference",
              ylim=(floor, 8), xlim=(0.6, 5.4), xticks=range(1, 6))
    fig.legend(*left.get_legend_handles_labels(), loc="outside lower center", ncols=5)
    fig.suptitle("Parallel 6+6 at 1–3°, free-standing (bottom block)", fontsize=17)

    path = os.path.join(out, "slide_fig4d_elastic_prediction.png")
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    return path


# --- figures taken as drawn by the notebook, with larger text ---------------------------------------
# cell title prefix → output name. The notebook's own cell draws each one; only the text size and the
# references to other figure numbers change.
NOTEBOOK_FIGURES = {
    "# Fig. 3a": "slide_fig3a_domains_parallel.png",
    "# Fig. 3b": "slide_fig3b_domains.png",
    "# Fig. 7": "slide_fig7_disk_contrast.png",
    "# Fig. 8": "slide_fig8_1p1_fit.png",
    "# Fig. 9": "slide_fig9_models.png",
    "# Fig. 10": "slide_fig10_6p6_fit.png",
    "# Fig. 11": "slide_fig11_alpha.png",
    "# Fig. 12": "slide_fig12_dose.png",
    "# Fig. 14a": "slide_fig14a_decay_length.png",
    "# Fig. 15d": "slide_fig15d_stacking_test.png",
    "# Fig. 16a": "slide_fig16a_carbon_interface.png",
    "# Fig. 16b": "slide_fig16b_carbon_depth.png",
    "# Fig. 16c": "slide_fig16c_carbon_decay_length.png",
}
FONT_SCALE = 1.6
PANEL_LETTER = re.compile(r"^[a-h]\. ")    # "a. Without SiNx" → "Without SiNx"
INTERNAL_NAMES = (" (2c)", ", S1")         # pipeline step and test-case names, which mean nothing on a slide
REFERENCE = re.compile(r"\s*\((?:colours |the same )?(?:as |see )?(?:in )?Figs?\. ?[0-9][0-9a-z]*\)|"
                       r"\s+(?:as |in |of |from )(?:the line in )?Figs?\. ?[0-9][0-9a-z]*")


def enlarge(fig, scale: float) -> list[str]:
    """Scale every text in `fig` by `scale` and drop references to other figures. Returns texts that
    still mention a figure number."""
    from matplotlib.text import Text

    tick_labels = set()
    for axis in fig.axes:
        for tick_axis in (axis.xaxis, axis.yaxis):
            for which, ticks in (("major", tick_axis.get_major_ticks()), ("minor", tick_axis.get_minor_ticks())):
                if ticks:
                    tick_axis.set_tick_params(which=which, labelsize=ticks[0].label1.get_fontsize() * scale)
                    tick_labels.update(id(label) for tick in ticks for label in (tick.label1, tick.label2))
    left = []
    for text in fig.findobj(Text):
        if id(text) not in tick_labels:                 # those are set through set_tick_params
            text.set_fontsize(text.get_fontsize() * scale)
        cleaned = REFERENCE.sub("", text.get_text())
        for internal in INTERNAL_NAMES:
            cleaned = cleaned.replace(internal, "")
        cleaned = PANEL_LETTER.sub("", cleaned)
        if cleaned != text.get_text():
            text.set_text(cleaned)
        if re.search(r"Figs?\. ?[0-9]", cleaned):
            left.append(cleaned)
    return left


def drop_uncertain_band(fig) -> None:
    """Fig. 16b on a slide: no grey "less certain" band, every point filled, and no legend entry for it
    (as the slide version of Fig. 4a); the negative value as m·10^e; on the right only diamond's bottom
    block (the block graphite and the left panel show)."""
    from matplotlib.colors import to_hex
    from matplotlib.lines import Line2D

    left = fig.axes[0]
    for patch in list(left.patches):
        if to_hex(patch.get_facecolor()) == "#f0efec":
            patch.remove()
    for line in list(left.lines):
        if line.get_label().startswith("less certain"):
            line.remove()
        elif line.get_linestyle() == ":":                        # the line through all points, |w|
            line.set_linestyle("-")
        elif isinstance(line, Line2D) and to_hex(line.get_markerfacecolor()) == "#ffffff":
            line.set_markerfacecolor(line.get_markeredgecolor())   # open "uncertain" markers → filled
            line.set_markeredgecolor("white")
            line.set_markersize(6.5)
    for text in left.texts:                                      # "negative (-0.00012); size shown"
        if text.get_text().startswith("negative ("):
            value = float(text.get_text().split("(")[1].split(")")[0])
            mantissa, exponent = f"{value:.1e}".split("e")
            text.set_text(f"negative (${mantissa.replace('-', '−')}\\cdot 10^{{{int(exponent)}}}$)")
    legend = left.get_legend()
    handles, labels = left.get_legend_handles_labels()
    left.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.2),
                fontsize=legend.get_texts()[0].get_fontsize())

    right = fig.axes[1]                                          # vertical: one diamond curve (bottom block,
    for line in list(right.lines):                               # like graphite), not both blocks
        if line.get_label() == "diamond 48+48, top block":
            line.remove()
        elif line.get_label() == "diamond 48+48, bottom block":
            line.set_label("diamond 48+48")
    legend = right.get_legend()
    handles, labels = right.get_legend_handles_labels()
    right.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.2),
                 fontsize=legend.get_texts()[0].get_fontsize())


def fig9_wording(fig) -> None:
    """Fig. 9 on a slide: the rigid-library model named "rigid blocks", as on the fit-map slides, and the
    "no better than a rigid twist" note in black."""
    for axis in fig.axes:
        labels = [tick.get_text() for tick in axis.get_xticklabels()]
        if any("rigid" in label for label in labels):
            new = [label.replace("rigid\nlibrary", "rigid\nblocks").replace("rigid lib.", "rigid blocks")
                   for label in labels]
            axis.set_xticks(axis.get_xticks(), new)
        for text in axis.texts:
            if text.get_text().startswith("no better than"):
                text.set_color("black")


POSTPROCESS = {"slide_fig16b_carbon_depth.png": drop_uncertain_band, "slide_fig9_models.png": fig9_wording}


def relaxation_wording(fig) -> None:
    """The notebook's axis labels say "error/reconstruction" (the project's word for the relaxation); on the
    slides, and in the fit-map titles, it is "error / relaxation"."""
    for axis in fig.axes:
        for get, set_ in ((axis.get_ylabel, axis.set_ylabel), (axis.get_xlabel, axis.set_xlabel),
                          (axis.get_title, axis.set_title)):
            if "reconstruction" in get():
                set_(get().replace("error/reconstruction", "error / relaxation"))


def notebook_figures(out: str, wanted=NOTEBOOK_FIGURES) -> list[str]:
    """Run the notebook's code cells in order (all of them: later cells use earlier ones; about 2 min) up to the last wanted figure and save
    the figures of the wanted cells, enlarged. Other cells' figures are closed."""
    import matplotlib.pyplot as plt

    cells = [cell for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"] if cell["cell_type"] == "code"]
    sources = ["".join(cell["source"]) for cell in cells]
    last = max(i for i, source in enumerate(sources) if source.startswith(tuple(wanted)))
    namespace: dict = {"display": lambda *args, **kwargs: None}
    saved, shown = [], []
    plt.show = lambda *args, **kwargs: shown.extend(plt.figure(n) for n in plt.get_fignums())
    for index, source in enumerate(sources[: last + 1]):
        name = next((wanted[key] for key in wanted if source.startswith(key + ":") or source.startswith(key + " ")), None)
        shown.clear()
        exec(compile(source, f"{NOTEBOOK.name}[code {index}]", "exec"), namespace)
        if name is not None:
            if len(shown) != 1:
                raise RuntimeError(f"{name}: the cell showed {len(shown)} figures, expected 1")
            fig = shown[0]
            width, height = fig.get_size_inches()
            fig.set_size_inches(width * 1.35, height * 1.35)
            for text in enlarge(fig, FONT_SCALE):
                print(f"  {name}: still mentions a figure: {text!r}")
            relaxation_wording(fig)
            if name in POSTPROCESS:
                POSTPROCESS[name](fig)
            path = os.path.join(out, name)
            fig.savefig(path, dpi=200, facecolor="white")
            saved.append(path)
        plt.close("all")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="figures/powerpoint")
    parser.add_argument("--only", choices=("drawn", "notebook"), help="only the redrawn figures, or only the "
                        "notebook's own figures enlarged (default: both)")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.only != "notebook":
        ns = notebook_namespace()
        for draw in (slide_fig3b_13deg, slide_fig4a, slide_fig4c, slide_fig4d, slide_fig5a, slide_fig5b,
                 slide_6p6_one_piece, slide_depth_explainer, slide_fits, slide_fig7):
            print(draw(args.out, ns))
    if args.only != "drawn":
        for path in notebook_figures(args.out):
            print(path)


if __name__ == "__main__":
    main()
