"""Figures of the 4D-STEM findings so far. Each figure makes one claim and is drawn from stored run
outputs: nothing is re-simulated, and a figure says which runs and conditions its numbers come
from. The relaxation figures of 2026-11-16 stay in `scripts/plot_summary_figures.py`.

The story, in order:

  1. reconstruction_depth  The reconstruction fades within a few layers of the twisted interface,
                           faster at larger twist.
  2. disk_signal           The moiré is visible in the Bragg disks of both 1+1 and 6+6, with and
                           without the membrane.
  3. membrane_effect       The membrane matters for thin stacks: per-disk correlation between the
                           scans with and without it.
  4. bilayer_recovery      For 1+1, Bragg interferometry recovers the reconstruction.
  5. model_ladder          For 6+6, the model has to include how the reconstruction fades with depth.
  6. thick_stack_maps      Where the remaining 6+6 error sits, against the local registry.
  7. plane_heights         The library's plane heights against the relaxed structure.
  8. disk_contrast         The disk contrast of the moiré against the untwisted references (θ = 0).

Conventions: parallel stacks on the substrate geometry, exit side (flake first), 80 kV. The depth
profile in the 6+6 depth library is measured from the same relaxation (best case, not blind), and
figures using it say so. Harmonic fits have a fitted shift and sign, library fits are absolute;
`model_ladder` marks the difference with open markers. A model step whose fits do not exist yet
(`_libheights` until the cluster job is copied) is left out and never interpolated.

Colour: α (and θ in figure 1) is ordered → the blue ramp `ALPHA_COLOURS`; stack thickness is
identity → `STACK_COLOURS` (all pairs pass the colour-vision check; 1+1 is below 3:1 contrast, so
it carries a direct label); magnitude maps use the sequential blue map of `plotting.figures`.
Orange keeps its meaning from the relaxation figures (antiparallel) and is not reused.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from wse2_4dstem.analysis import bragg_interferometry as bi
from wse2_4dstem.config import REPO_ROOT
from wse2_4dstem.plotting.figures import PARALLEL_COLOUR, colormap
from wse2_4dstem.plotting.style import TEXTWIDTH_IN, apply_style

if TYPE_CHECKING:
    from wse2_4dstem.runs import Run

ALPHA_COLOURS = {"a1": "#86b6ef", "a1p5": "#3987e5", "a2": "#0d366b"}   # ordinal, validated light → dark
STACK_COLOURS = {"1p1": "#1baf7a", "6p6": "#6250d6"}                     # categorical, validated
INK, SECONDARY, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
FIGURE_FORMATS = ("png", "pdf", "svg")
DEFAULT_FIGURES = ["reconstruction_depth", "disk_signal", "membrane_effect", "bilayer_recovery",
                   "model_ladder", "thick_stack_maps", "plane_heights", "disk_contrast"]
UNTWISTED_MARKERS = {"2H": "s", "MX": "^", "XM": "v"}
REFERENCE_STEP = "1+1 library"         # the ladder's reference column
WEIGHT_FLOOR = 1e-3                    # depth weights below this are the noise of the 2c projection
REGISTRY_BIN_A = 0.2                   # bin width of the error-against-registry curve


@dataclass
class FindingsConfig:
    """Config for scripts/plot_findings.py."""
    results: str = "../wse2_data"      # run results (bragg/, groundtruth/, relax/, …); relative → repo root
    figures: list[str] = field(default_factory=lambda: list(DEFAULT_FIGURES))
    formats: list[str] = field(default_factory=lambda: ["png", "pdf"])
    theta: str = "2deg"                # twist of the scan figures, as in the run names
    alphas: list[str] = field(default_factory=lambda: ["a1", "a1p5", "a2"])
    map_alpha: str = "a2"              # α shown in the map figures
    depth_runs: dict[str, str] = field(default_factory=lambda: {
        "1° (free-standing)": "par_6p6_1deg", "2° (substrate)": "par_6p6_2deg_sub0p2",
        "3° (substrate)": "par_6p6_3deg_sub0p2"})           # label → 2c run name
    model_steps: dict[str, str] = field(default_factory=lambda: {
        "first harmonic": "", "rigid library": "_lib", "depth library": "_libdepth",
        "depth + relaxed heights": "_libheights"})          # label → suffix of the 4b run name
    low_registry_A: float = 0.8        # "near metal-over-metal": registry distance |R⁻¹U| below this
    untwisted_stackings: list[str] = field(default_factory=lambda: ["2H", "MX", "XM"])   # θ = 0 references
    map_stacking: str = "MX"           # the reference shown in the map figure


def validate_config(cfg: FindingsConfig) -> None:
    """Raise on a figure, format or α the run could not produce."""
    unknown = [name for name in cfg.figures if name not in FIGURES]
    if unknown:
        raise ValueError(f"unknown figures {unknown} (use {list(FIGURES)})")
    formats = [value for value in cfg.formats if value not in FIGURE_FORMATS]
    if formats or not cfg.formats:
        raise ValueError(f"formats must be a non-empty subset of {FIGURE_FORMATS}, got {cfg.formats}")
    if cfg.map_alpha not in cfg.alphas:
        raise ValueError(f"map_alpha {cfg.map_alpha!r} is not among alphas {cfg.alphas}")
    if not cfg.low_registry_A > 0:
        raise ValueError(f"low_registry_A must be > 0, got {cfg.low_registry_A}")
    unknown = [name for name in cfg.untwisted_stackings if name not in UNTWISTED_MARKERS]
    if unknown:
        raise ValueError(f"unknown untwisted stackings {unknown} (use {list(UNTWISTED_MARKERS)})")
    if cfg.map_stacking not in cfg.untwisted_stackings:
        raise ValueError(f"map_stacking {cfg.map_stacking!r} is not among {cfg.untwisted_stackings}")


# --- data ---------------------------------------------------------------------------------------

def results_root(cfg: FindingsConfig) -> Path:
    path = Path(cfg.results)
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def find_run(root: str | Path, task: str, stem: str, *, required: bool = True) -> Path | None:
    """The newest `<root>/<task>/<stem>_YYYYMMDD-HHMMSS`, matching `stem` exactly (so `..._a1` never
    picks up `..._a1p5` or `..._a1_nomem`). No match: raise if `required`, else None."""
    import re

    pattern = re.compile(re.escape(stem) + r"_\d{8}-\d{6}")
    folder = Path(root) / task
    hits = sorted(path for path in folder.glob(f"{stem}_*") if path.is_dir() and pattern.fullmatch(path.name))
    if hits:
        return hits[-1]
    if required:
        raise FileNotFoundError(f"no run {stem}_<timestamp> in {folder}")
    return None


def fit_stem(stack: str, theta: str, alpha: str, membrane: bool, suffix: str) -> str:
    """4b run name, e.g. `par_6p6_2deg_sub0p2_a2_nomem_libdepth`."""
    return f"par_{stack}_{theta}_sub0p2_{alpha}{'' if membrane else '_nomem'}{suffix}"


def load_case(root: Path, stack: str, theta: str, alpha: str, membrane: bool, suffix: str) -> dict[str, Any]:
    """The stored 4b fit of one case (raises if it does not exist)."""
    return bi.load_fit(find_run(root, "bragg", fit_stem(stack, theta, alpha, membrane, suffix)) / "bragg_fit.npz")


def _minimal_image(vectors: np.ndarray, lattice: np.ndarray) -> np.ndarray:
    """(…, 2) vectors reduced to the shortest equivalent modulo `lattice` (rows)."""
    fractional = np.asarray(vectors, float) @ np.linalg.inv(lattice)
    reduced = (fractional - np.round(fractional)) @ lattice
    offsets = np.array([[i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)], float) @ lattice
    candidates = reduced[..., None, :] + offsets
    best = np.argmin(np.sum(candidates ** 2, axis=-1), axis=-1)
    return np.take_along_axis(candidates, best[..., None, None], axis=-2)[..., 0, :]


def registry_distance(u_true: np.ndarray, a_A: float, theta_deg: float) -> np.ndarray:
    """(nx, ny) distance (Å) of the local registry R⁻¹U (U (2, nx, ny), structure frame) to the
    nearest lattice vector: 0 where the interface metals sit on top of each other."""
    from wse2_4dstem.structures.layers import lattice_vectors

    back = np.moveaxis(np.asarray(u_true, float), 0, -1) @ bi.rotation(-theta_deg).T
    return np.linalg.norm(_minimal_image(back, lattice_vectors(a_A)), axis=-1)


def reconstruction_part(u: np.ndarray, u_rigid: np.ndarray, a_A: float, theta_deg: float) -> np.ndarray:
    """(2, nx, ny) U − U_rigid, wrapped to the top lattice and centred."""
    wrapped = _minimal_image(np.moveaxis(np.asarray(u, float) - np.asarray(u_rigid, float), 0, -1),
                             bi.top_lattice(a_A, theta_deg))
    return np.moveaxis(wrapped - wrapped.reshape(-1, 2).mean(axis=0), -1, 0)


def reconstruction_metrics(u_fit: np.ndarray, u_true: np.ndarray, u_rigid: np.ndarray, a_A: float,
                           theta_deg: float, low_registry_A: float) -> dict[str, float]:
    """Compare a fit with the 2c reference, all (2, nx, ny) in Å, structure frame, `u_fit` already
    aligned. Reconstruction = U − U_rigid, wrapped to the top lattice and centred. Returns the
    `bragg_interferometry.compare` numbers (reused, so they equal the stored summaries) plus
    `correlation` (centred vector correlation), `slope` = Σ(fit·true)/Σ(true·true), and, for the
    positions with registry distance |R⁻¹U_true| to the nearest lattice vector below
    `low_registry_A`: their `low_registry_area` and `low_registry_error_share`."""
    u_true = np.asarray(u_true, float)
    difference = np.moveaxis(_minimal_image(np.moveaxis(np.asarray(u_fit, float) - u_true, 0, -1),
                                            bi.top_lattice(a_A, theta_deg)), -1, 0)
    numbers = dict(bi.compare(u_true + difference, u_true, u_rigid, a_A))
    true_part = reconstruction_part(u_true, u_rigid, a_A, theta_deg).reshape(2, -1)
    fit_part = true_part + difference.reshape(2, -1)
    fit_part = fit_part - fit_part.mean(axis=1, keepdims=True)
    overlap, true_norm, fit_norm = (float(np.sum(fit_part * true_part)), float(np.sum(true_part ** 2)),
                                    float(np.sum(fit_part ** 2)))
    numbers["correlation"] = overlap / math.sqrt(true_norm * fit_norm) if true_norm * fit_norm > 0 else float("nan")
    numbers["slope"] = overlap / true_norm if true_norm > 0 else float("nan")
    near = registry_distance(u_true, a_A, theta_deg) < low_registry_A
    squared = np.sum(difference ** 2, axis=0)
    numbers["low_registry_area"] = float(near.mean())
    numbers["low_registry_error_share"] = float(squared[near].sum() / squared.sum()) if squared.sum() > 0 else 0.0
    return numbers


def fit_metrics(fit: dict[str, Any], low_registry_A: float) -> dict[str, float]:
    """`reconstruction_metrics` of a stored library fit against its 2c interface reference."""
    meta = fit["meta"]
    return reconstruction_metrics(fit["u_absolute__interface"], fit["u_groundtruth__interface"],
                                  fit["u_rigid_structure"], float(meta["a_A"]), float(meta["theta_deg"]),
                                  low_registry_A)


@functools.lru_cache(maxsize=8)
def _cached_library(path: str):
    from wse2_4dstem.analysis.bragg_library import load_library

    return load_library(path)


def residual_at_truth(fit: dict[str, Any], library_path: str | Path, frame: dict[str, Any]) -> float:
    """The rigid-library model's residual at the true U with only A and s refitted
    (`bi.residual_at`), for fits older than 1b32ecc that did not store it. `frame` is the 4a run's."""
    from wse2_4dstem.analysis.bragg_library import LibraryModel, disk_indices

    library = _cached_library(str(library_path))
    if library.has_depth:
        raise ValueError("depth-library fits store their residual at the reference")
    meta = fit["meta"]
    a, theta = float(meta["a_A"]), float(meta["theta_deg"])
    disks = bi.bragg_disks(a, theta, frame, list(meta["config"]["families"]))
    model = LibraryModel(library, disk_indices(disks.g_structure, a), theta)
    return bi.residual_at(fit["intensity"], model, fit["u_groundtruth__interface"])


def _base_name(path: str) -> str:
    """Last component of a path recorded on the cluster or on this machine."""
    return str(path).replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]


def _stored_or_computed_residual(root: Path, fit: dict[str, Any]) -> float | None:
    """Residual at the true U: stored if the fit has it; computed for a rigid library that is on
    this machine; None for a harmonic fit or a library that is not here."""
    from wse2_4dstem.storage import load_json

    meta = fit["meta"]
    stored = meta["comparison"]["interface"].get("residual_at_reference")
    if stored is not None:
        return float(stored)
    if not meta.get("library"):
        return None
    library_dir = _base_name(str(meta["library"]["path"]).replace("\\", "/").rsplit("/", 1)[0])
    path = root / "bragg_library" / library_dir / "library.npz"
    if not path.exists():
        return None
    frame = load_json(root / "fourdstem_moire" / _base_name(meta["run"]) / "summary.json")["frame"]
    return residual_at_truth(fit, path, frame)


def ladder_rows(cfg: FindingsConfig) -> list[dict[str, Any]]:
    """One row per existing fit of the ladder: {step, membrane, alpha, error_over_reconstruction,
    residual_at_truth, gauge_fitted}, for 6+6 along `model_steps` and for the 1+1 library as the
    reference. Library numbers are absolute; harmonic ones have a fitted shift and sign."""
    root = results_root(cfg)
    rows: list[dict[str, Any]] = []

    def add(step: str, stack: str, suffix: str, membrane: bool, alpha: str) -> None:
        path = find_run(root, "bragg", fit_stem(stack, cfg.theta, alpha, membrane, suffix), required=False)
        if path is None:
            return
        fit = bi.load_fit(path / "bragg_fit.npz")
        interface = fit["meta"]["comparison"]["interface"]
        numbers = interface.get("absolute") or interface
        rows.append({"step": step, "membrane": membrane, "alpha": alpha,
                     "error_over_reconstruction": float(numbers["error_over_reconstruction"]),
                     "residual_at_truth": _stored_or_computed_residual(root, fit),
                     "gauge_fitted": "absolute" not in interface})

    for membrane in (False, True):
        for alpha in cfg.alphas:
            for step, suffix in cfg.model_steps.items():
                add(step, "6p6", suffix, membrane, alpha)
            add(REFERENCE_STEP, "1p1", "_lib", membrane, alpha)
    return rows


def untwisted_stem(stacking: str, stack: str, theta: str, alpha: str | None = None, membrane: bool = True) -> str:
    """Run name of an untwisted reference: the relaxation without `alpha`, else the scan and its maps."""
    base = f"untw_{stacking}_{stack}_cell{theta}_sub0p2"
    return base if alpha is None else f"{base}_{alpha}{'' if membrane else '_nomem'}"


def load_untwisted_maps(root: Path, stacking: str, stack: str, theta: str, alpha: str, membrane: bool):
    """The 4d `DiskMaps` of an untwisted reference scan, or None if it has not been run."""
    from wse2_4dstem.analysis.disk_maps import load_disk_maps

    path = find_run(root, "disk_maps", untwisted_stem(stacking, stack, theta, alpha, membrane), required=False)
    return None if path is None else load_disk_maps(path)


def contrast_rows(cfg: FindingsConfig) -> list[dict[str, Any]]:
    """One row per stack, membrane, family and case ("twisted" from the 4b fit, or an untwisted
    stacking from its 4d maps), at `map_alpha`: {stack, membrane, case, family, contrast (per disk)}.
    Both are the same measurement (`bragg_interferometry.measure_disks`). Missing references are
    left out."""
    from wse2_4dstem.analysis.disk_maps import contrast_statistics

    root = results_root(cfg)
    rows: list[dict[str, Any]] = []

    def add(stack: str, membrane: bool, case: str, intensity: np.ndarray, family: Any) -> None:
        for name, numbers in contrast_statistics(intensity, [str(value) for value in family]).items():
            rows.append({"stack": stack, "membrane": membrane, "case": case, "family": name,
                         "contrast": np.asarray(numbers["per_disk"])})

    for stack in ("1p1", "6p6"):
        for membrane in (False, True):
            fit = load_case(root, stack, cfg.theta, cfg.map_alpha, membrane, "")
            add(stack, membrane, "twisted", fit["intensity"], fit["family"])
            for stacking in cfg.untwisted_stackings:
                maps = load_untwisted_maps(root, stacking, stack, cfg.theta, cfg.map_alpha, membrane)
                if maps is not None:
                    add(stack, membrane, stacking, maps.intensity, maps.family)
    return rows


def membrane_correlations(with_membrane: dict[str, Any], without: dict[str, Any]) -> dict[str, np.ndarray]:
    """Per family, the correlation of each disk's 4b intensity map (as stored: no background
    subtracted in the runs so far, so diffuse membrane scattering counts) between the
    scans with and without the membrane, position by position."""
    if not np.allclose(with_membrane["g_top"], without["g_top"]) or \
            with_membrane["intensity"].shape != without["intensity"].shape:
        raise ValueError("the two scans do not have the same disks and scan grid")
    family = np.asarray(with_membrane["family"]).astype(str)
    values = np.array([np.corrcoef(first.ravel(), second.ravel())[0, 1]
                       for first, second in zip(with_membrane["intensity"], without["intensity"])])
    return {name: values[family == name] for name in dict.fromkeys(family.tolist())}


# --- drawing helpers ----------------------------------------------------------------------------

def _style() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apply_style()
    plt.rcParams.update({
        "axes.axisbelow": True, "axes.edgecolor": AXIS, "axes.labelcolor": SECONDARY,
        "axes.spines.right": False, "axes.spines.top": False, "axes.titlecolor": INK,
        "grid.alpha": 1.0, "grid.color": GRID, "grid.linestyle": "-", "grid.linewidth": 0.5,
        "text.color": INK, "xtick.color": SECONDARY, "ytick.color": SECONDARY,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42,
    })


def _new_figure(height_in: float, *args, **kwargs):
    import matplotlib.pyplot as plt

    _style()
    return plt.subplots(*args, figsize=(TEXTWIDTH_IN, height_in), layout="constrained", **kwargs)


def _titles(fig, title: str, subtitle: str) -> None:
    """Claim and conditions, left-aligned, in a band the constrained layout keeps free. The
    subtitle is wrapped to the figure width (a longer line would widen the saved canvas)."""
    import textwrap

    height = fig.get_figheight()
    wrapped = textwrap.fill(subtitle, width=108)
    engine = fig.get_layout_engine()
    if engine is not None:
        engine.set(rect=(0.0, 0.0, 1.0, 1.0 - (0.31 + 0.13 * (wrapped.count("\n") + 1)) / height))
    fig.text(0.008, 1.0 - 0.04 / height, title, ha="left", va="top", fontsize=10, fontweight="bold", color=INK)
    fig.text(0.008, 1.0 - 0.24 / height, wrapped, ha="left", va="top", fontsize=7.5, color=SECONDARY,
             linespacing=1.25)


def _show_map(axis, field_xy: np.ndarray, x: np.ndarray, y: np.ndarray, vmin: float, vmax: float):
    """A map (nx, ny) with x to the right, in nm."""
    dx, dy = float(x[1] - x[0]), float(y[1] - y[0])
    extent = ((x[0] - dx / 2) / 10, (x[-1] + dx / 2) / 10, (y[0] - dy / 2) / 10, (y[-1] + dy / 2) / 10)
    image = axis.imshow(np.asarray(field_xy).T, origin="lower", extent=extent, cmap=colormap("sequential"),
                        vmin=vmin, vmax=vmax, interpolation="nearest")
    axis.grid(False)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.tick_params(length=0, labelsize=7)
    return image


def _alpha_label(alpha: str) -> str:
    return f"{alpha[1:].replace('p', '.')} mrad"


def _theta_label(theta: str) -> str:
    return theta.replace("deg", "°").replace("p", ".")


def save_figure(fig: Any, run: "Run", name: str, formats: list[str]) -> list[Path]:
    """Write `fig` in every format to the run directory as `<story number>_<name>`, and close it."""
    import matplotlib.pyplot as plt

    number = DEFAULT_FIGURES.index(name) + 1 if name in DEFAULT_FIGURES else 0
    paths = []
    for extension in formats:
        path = run.path(f"{number:02d}_{name}.{extension}")
        fig.savefig(path)
        paths.append(path)
    plt.close(fig)
    return paths


# --- figures ------------------------------------------------------------------------------------

def reconstruction_depth(cfg: FindingsConfig, run: "Run") -> list[Path]:
    """Depth weight w against layers from the interface, log y, one line per θ, with the one-step
    decay length λ = −1 / ln w[1]. Data: `depth_weights_from_groundtruth` of `depth_runs`. The 1°
    run is free-standing and the others on the substrate, which the labels state."""
    from wse2_4dstem.analysis.bragg_library import depth_weights_from_groundtruth
    from wse2_4dstem.groundtruth.fields import load_maps

    root = results_root(cfg)
    fig, axis = _new_figure(3.2)
    colours = list(ALPHA_COLOURS.values())
    for index, (label, name) in enumerate(cfg.depth_runs.items()):
        weights, _ = depth_weights_from_groundtruth(load_maps(find_run(root, "groundtruth", name) / "groundtruth.npz"))
        w = 0.5 * (weights.top + weights.bottom)
        keep = w >= WEIGHT_FLOOR
        depth = np.arange(len(w))[keep]
        axis.plot(depth, w[keep], marker="osD"[index % 3], color=colours[index % 3], linewidth=1.6, markersize=5.5,
                  markeredgecolor="white", markeredgewidth=0.8, label=f"{label}: λ = {-1 / math.log(w[1]):.2f} layers")
        axis.annotate(label.split(" ")[0], (depth[-1], w[keep][-1]), xytext=(6, 0), textcoords="offset points",
                      va="center", fontsize=8, color=SECONDARY)
    axis.set_yscale("log")
    axis.set_ylim(WEIGHT_FLOOR * 0.7, 1.4)
    axis.set_xlim(-0.2, 5.5)
    axis.set_xlabel("layers from the twisted interface (0 = interface layer)")
    axis.set_ylabel("in-plane reconstruction\nrelative to the interface layer")
    axis.legend(loc="lower left")
    _titles(fig, "The reconstruction fades within a few layers, faster at larger twist",
            "parallel 6+6, relaxed; each layer's field projected on the interface layer's; λ = −1/ln w₁ (first step)")
    return save_figure(fig, run, "reconstruction_depth", cfg.formats)


def disk_signal(cfg: FindingsConfig, run: "Run") -> list[Path]:
    """Maps of one {1,0} disk's intensity / mean on a shared sequential scale: rows without, with
    membrane, at `map_alpha`; columns 1+1 and 6+6, each followed by its untwisted reference
    (`map_stacking`) when that stack has maps with and without membrane. Data: `intensity` of the
    4b fit files and of the 4d maps."""
    root = results_root(cfg)
    columns: list[tuple[str, bool]] = []
    references: dict[tuple[str, bool], Any] = {}
    for stack in ("1p1", "6p6"):
        columns.append((stack, False))
        found = {membrane: load_untwisted_maps(root, cfg.map_stacking, stack, cfg.theta, cfg.map_alpha, membrane)
                 for membrane in (False, True)}
        if all(maps is not None for maps in found.values()):
            columns.append((stack, True))
            references.update({(stack, membrane): maps for membrane, maps in found.items()})
    fig, axes = _new_figure(4.7 if len(columns) == 2 else 3.5, 2, len(columns), sharex=True, sharey=True)
    panels = []
    for row, membrane in enumerate((False, True)):
        for column, (stack, untwisted) in enumerate(columns):
            label = stack.replace("p", "+")
            if untwisted:
                maps = references[(stack, membrane)]
                index = int(np.flatnonzero(np.asarray(maps.family) == "10")[0])
                values, x, y = maps.intensity[index], maps.x, maps.y
                heading = f"{label}, no twist ({cfg.map_stacking})\ncontrast {values.std() / values.mean():.3f}"
            else:
                fit = load_case(root, stack, cfg.theta, cfg.map_alpha, membrane, "")
                index = int(np.flatnonzero(np.asarray(fit["family"]).astype(str) == "10")[0])
                values, x, y = fit["intensity"][index], fit["x"], fit["y"]
                heading = f"{label}, θ = {_theta_label(cfg.theta)}"
                if membrane:
                    free = load_case(root, stack, cfg.theta, cfg.map_alpha, False, "")["intensity"][index]
                    heading += f"\nr = {np.corrcoef(values.ravel(), free.ravel())[0, 1]:.2f}"
            panels.append((row, column, x, y, values / values.mean(), heading))
    vmax = max(float(panel[4].max()) for panel in panels)
    image = None
    for row, column, x, y, field_xy, heading in panels:
        image = _show_map(axes[row, column], field_xy, x, y, 0.0, vmax)
        axes[row, column].set_title(heading, fontsize=8 if len(columns) == 2 else 7)
    for axis in axes[1]:
        axis.set_xlabel("x (nm)")
    for row, name in enumerate(("no membrane", "on membrane")):
        axes[row, 0].set_ylabel(f"{name}\ny (nm)")
    fig.colorbar(image, ax=axes, shrink=0.75, label="disk intensity / mean")
    _titles(fig, "The moiré is visible in the Bragg disks of both 1+1 and 6+6",
            f"one {{1,0}} disk, no background subtracted; θ = {_theta_label(cfg.theta)}, α = {_alpha_label(cfg.map_alpha)}, "
            "80 kV, 20 nm SiNₓ at the exit side; r: correlation with the membrane-free map")
    return save_figure(fig, run, "disk_signal", cfg.formats)


def membrane_effect(cfg: FindingsConfig, run: "Run") -> list[Path]:
    """Dot plot of the position-by-position correlation between each disk's map with and without
    the membrane, against α, 1+1 vs 6+6, one panel per family. Spread over the disks is visible,
    not averaged away. Data: 4b `intensity` of the matching scans."""
    root = results_root(cfg)
    fig, axes = _new_figure(3.1, 1, 2, sharey=True)
    positions = np.arange(len(cfg.alphas), dtype=float)
    lowest = {}
    for stack, offset in (("1p1", -0.16), ("6p6", 0.16)):
        for x, alpha in zip(positions, cfg.alphas):
            values = membrane_correlations(load_case(root, stack, cfg.theta, alpha, True, ""),
                                           load_case(root, stack, cfg.theta, alpha, False, ""))
            lowest[stack] = min(lowest.get(stack, 1.0), *(float(v.min()) for v in values.values()))
            for axis, family in zip(axes, ("10", "11")):
                ordered = np.sort(values[family])
                spread = np.linspace(-0.09, 0.09, len(ordered))
                axis.scatter(x + offset + spread, ordered, s=24, color=STACK_COLOURS[stack], edgecolors="white",
                             linewidths=0.6, zorder=3, label=stack.replace("p", "+") if x == 0 else None)
    for axis, family in zip(axes, ("{1,0}", "{1,1}")):
        axis.set_title(f"{family} disks", fontsize=8.5)
        axis.set_xticks(positions, [_alpha_label(alpha) for alpha in cfg.alphas])
        axis.set_xlim(-0.5, len(cfg.alphas) - 0.5)
        axis.grid(axis="x", visible=False)
        axis.set_xlabel("probe semi-angle α")
    axes[0].set_ylabel("correlation with the\nmembrane-free map")
    axes[0].set_ylim(0.74, 1.005)
    axes[0].legend(loc="lower left", title="stack", title_fontsize=8)
    _titles(fig, f"The membrane distorts 1+1 (r ≥ {math.floor(100 * lowest['1p1']) / 100:.2f}) "
                 f"but hardly 6+6 (r ≥ {math.floor(100 * lowest['6p6']) / 100:.2f})",
            f"each dot is one disk; θ = {_theta_label(cfg.theta)}, 80 kV, 20 nm SiNₓ at the exit side, one membrane realisation")
    return save_figure(fig, run, "membrane_effect", cfg.formats)


def bilayer_recovery(cfg: FindingsConfig, run: "Run") -> list[Path]:
    """1+1 without membrane at `map_alpha`: |reconstruction| of 2c, of the library fit, and the
    error, on one shared scale, with correlation and error/reconstruction in the panel titles."""
    fit = load_case(results_root(cfg), "1p1", cfg.theta, cfg.map_alpha, False, "_lib")
    numbers = fit_metrics(fit, cfg.low_registry_A)
    a, theta = float(fit["meta"]["a_A"]), float(fit["meta"]["theta_deg"])
    true_part = reconstruction_part(fit["u_groundtruth__interface"], fit["u_rigid_structure"], a, theta)
    fit_part = reconstruction_part(fit["u_absolute__interface"], fit["u_rigid_structure"], a, theta)
    error = np.linalg.norm(fit["u_absolute__interface"] - fit["u_groundtruth__interface"], axis=0)
    panels = [("relaxed structure (2c)", np.linalg.norm(true_part, axis=0)),
              ("fitted from the disks", np.linalg.norm(fit_part, axis=0)), ("error |U − U₂c|", error)]
    vmax = max(float(values.max()) for _, values in panels)
    fig, axes = _new_figure(2.5, 1, 3, sharex=True, sharey=True)
    image = None
    for axis, (title, values) in zip(axes, panels):
        image = _show_map(axis, values, fit["x"], fit["y"], 0.0, vmax)
        axis.set_title(title, fontsize=8.5)
        axis.set_xlabel("x (nm)")
    axes[0].set_ylabel("y (nm)")
    fig.colorbar(image, ax=axes, shrink=0.8, label="|reconstruction| (Å)")
    _titles(fig, "Bragg interferometry recovers the bilayer reconstruction",
            f"1+1, θ = {_theta_label(cfg.theta)}, α = {_alpha_label(cfg.map_alpha)}, no membrane, library fit: correlation "
            f"{numbers['correlation']:.3f}, error/reconstruction {numbers['error_over_reconstruction']:.2f}")
    return save_figure(fig, run, "bilayer_recovery", cfg.formats)


def model_ladder(cfg: FindingsConfig, run: "Run") -> list[Path]:
    """6+6: error/reconstruction along `model_steps`, one line per α, panels without and with
    membrane, on one y scale per row; the 1+1 library as a separate reference column. The second
    row shows the residual at the true U. First-harmonic points have a fitted shift and sign and
    are drawn open; missing steps are left out."""
    rows = ladder_rows(cfg)
    steps = [step for step in cfg.model_steps if any(row["step"] == step for row in rows)]
    position = {step: float(index) for index, step in enumerate(steps)}
    position[REFERENCE_STEP] = len(steps) + 0.35
    fig, axes = _new_figure(4.7, 2, 2, sharex=True, sharey="row")
    quantities = (("error_over_reconstruction", "error / reconstruction"), ("residual_at_truth", "model residual at the true U"))
    for row_index, (key, ylabel) in enumerate(quantities):
        for column, membrane in enumerate((False, True)):
            axis = axes[row_index, column]
            for alpha in cfg.alphas:
                chosen = [row for row in rows if row["membrane"] == membrane and row["alpha"] == alpha
                          and row[key] is not None]
                ladder = [row for row in chosen if row["step"] != REFERENCE_STEP]
                axis.plot([position[row["step"]] for row in ladder], [row[key] for row in ladder],
                          color=ALPHA_COLOURS[alpha], linewidth=1.5, zorder=2, label=_alpha_label(alpha))
                for row in chosen:                     # the unconnected reference column is spread by α
                    spread = 0.14 * (cfg.alphas.index(alpha) - 1) if row["step"] == REFERENCE_STEP else 0.0
                    axis.plot(position[row["step"]] + spread, row[key], marker="o", markersize=5.5, zorder=3,
                              color=ALPHA_COLOURS[alpha], markeredgewidth=1.0 if row["gauge_fitted"] else 0.7,
                              markerfacecolor="white" if row["gauge_fitted"] else ALPHA_COLOURS[alpha],
                              markeredgecolor=ALPHA_COLOURS[alpha] if row["gauge_fitted"] else "white")
            axis.axvline(len(steps) - 0.325, color=AXIS, linewidth=0.8)
            axis.set_ylim(bottom=0)
            axis.grid(axis="x", visible=False)
            if row_index == 0:
                axis.set_title("without membrane" if not membrane else "on the membrane", fontsize=8.5)
            else:
                axis.set_xticks(list(position.values()),
                                [step.replace(" library", "\nlibrary").replace(" harmonic", "\nharmonic")
                                 .replace("depth + relaxed heights", "depth +\nheights") for step in position],
                                fontsize=7)
        axes[row_index, 0].set_ylabel(ylabel)
    axes[0, 0].legend(loc="lower left", title="α", title_fontsize=8)
    _titles(fig, "6+6 needs a model where the reconstruction fades with depth",
            f"parallel, θ = {_theta_label(cfg.theta)}; open markers: shift and sign fitted, filled: absolute; the depth profile "
            "comes from the same relaxation (best case, not blind); no residual at the true U is computed for the first harmonic")
    return save_figure(fig, run, "model_ladder", cfg.formats)


def thick_stack_maps(cfg: FindingsConfig, run: "Run") -> list[Path]:
    """6+6 without membrane at `map_alpha`: reconstruction of 2c, rigid library, best depth library
    on one scale, the error maps with the near-metal-over-metal sites outlined, and the error
    against registry distance with the share of squared error below `low_registry_A`."""
    import matplotlib.pyplot as plt

    root = results_root(cfg)
    best = "_libheights" if find_run(root, "bragg", fit_stem("6p6", cfg.theta, cfg.map_alpha, False, "_libheights"),
                                     required=False) else "_libdepth"
    best_label = "depth + heights" if best == "_libheights" else "depth library"
    rigid_fit, depth_fit = (load_case(root, "6p6", cfg.theta, cfg.map_alpha, False, suffix) for suffix in ("_lib", best))
    a, theta = float(depth_fit["meta"]["a_A"]), float(depth_fit["meta"]["theta_deg"])
    x, y, truth, u_rigid = depth_fit["x"], depth_fit["y"], depth_fit["u_groundtruth__interface"], depth_fit["u_rigid_structure"]

    _style()
    width, height = TEXTWIDTH_IN, 4.15                  # placed by hand: maps in aligned columns, one colour bar
    fig = plt.figure(figsize=(width, height))

    def place(left: float, bottom: float, w: float, h: float):
        return fig.add_axes((left / width, bottom / height, w / width, h / height))

    columns, map_w, map_h, rows = (0.46, 1.92, 3.38), 1.38, 1.19, {"top": 2.24, "bottom": 0.5}
    axes = {"A": place(columns[0], rows["top"], map_w, map_h), "B": place(columns[1], rows["top"], map_w, map_h),
            "C": place(columns[2], rows["top"], map_w, map_h), "D": place(columns[0], rows["bottom"], map_w, map_h),
            "E": place(columns[1], rows["bottom"], map_w, map_h),
            "F": place(columns[2] + 0.4, rows["bottom"], map_w - 0.4, map_h)}
    colour_axis = place(columns[2] + map_w + 0.14, rows["bottom"], 0.1, rows["top"] + map_h - rows["bottom"])

    magnitudes = [("A", "relaxed structure (2c)", truth), ("B", "rigid library", rigid_fit["u_absolute__interface"]),
                  ("C", best_label, depth_fit["u_absolute__interface"])]
    values = [np.linalg.norm(reconstruction_part(u, u_rigid, a, theta), axis=0) for _, _, u in magnitudes]
    near = registry_distance(truth, a, theta) < cfg.low_registry_A
    x_nm, y_nm = x / 10, y / 10
    errors = {key: np.linalg.norm(fit["u_absolute__interface"] - truth, axis=0)
              for key, fit in (("D", rigid_fit), ("E", depth_fit))}
    vmax = max(float(field_xy.max()) for field_xy in [*values, *errors.values()])
    image = None
    for (key, title, _), field_xy in zip(magnitudes, values):
        image = _show_map(axes[key], field_xy, x, y, 0.0, vmax)
        axes[key].set_title(title, fontsize=8.5)
        axes[key].tick_params(labelbottom=False, labelleft=key == "A")
    for key, title in (("D", "error, rigid library"), ("E", f"error, {best_label}")):
        _show_map(axes[key], errors[key], x, y, 0.0, vmax)
        axes[key].contour(x_nm, y_nm, near.T.astype(float), levels=[0.5], colors=INK, linewidths=0.6)
        axes[key].set_title(title, fontsize=8.5)
        axes[key].set_xlabel("x (nm)")
        axes[key].tick_params(labelleft=key == "D")
    fig.colorbar(image, cax=colour_axis, label="|reconstruction|, |U − U₂c| (Å)")
    axes["A"].set_ylabel("y (nm)")
    axes["D"].set_ylabel("y (nm)")

    axis = axes["F"]
    distance_max = a / math.sqrt(3.0)
    edges = np.arange(0.0, distance_max + REGISTRY_BIN_A, REGISTRY_BIN_A)
    share = 0.0
    for alpha in cfg.alphas:
        fit = load_case(root, "6p6", cfg.theta, alpha, False, best)
        distance = registry_distance(fit["u_groundtruth__interface"], a, theta).ravel()
        squared = np.sum((fit["u_absolute__interface"] - fit["u_groundtruth__interface"]) ** 2, axis=0).ravel()
        bins = np.digitize(distance, edges) - 1
        filled = [index for index in range(len(edges) - 1) if np.any(bins == index)]
        axis.plot([0.5 * (edges[index] + edges[index + 1]) for index in filled],
                  [math.sqrt(float(squared[bins == index].mean())) for index in filled], color=ALPHA_COLOURS[alpha],
                  marker="o", markersize=3.5, linewidth=1.4, markeredgecolor="white", markeredgewidth=0.5,
                  label=_alpha_label(alpha))
        if alpha == cfg.map_alpha:
            share = fit_metrics(fit, cfg.low_registry_A)["low_registry_error_share"]
    axis.axvspan(0.0, cfg.low_registry_A, color="#f0efec", zorder=0)
    axis.set_xlim(0.0, distance_max)
    axis.set_ylim(bottom=0)
    axis.set_xlabel("distance to metal-\nover-metal (Å)", fontsize=7.5)
    axis.set_ylabel("rms error (Å)", fontsize=7.5)
    axis.tick_params(labelsize=7)
    axis.legend(loc="upper right", fontsize=6, handlelength=1.2, borderaxespad=0.1)
    axis.set_title(f"{_alpha_label(cfg.map_alpha)}: {100 * share:.0f} % of error²\nin {100 * float(near.mean()):.1f} % of the area",
                   fontsize=7.5)
    _titles(fig, "The remaining 6+6 error sits near the metal-over-metal sites",
            f"θ = {_theta_label(cfg.theta)}, no membrane, maps at α = {_alpha_label(cfg.map_alpha)}; outline: within "
            f"{cfg.low_registry_A} Å of metal-over-metal; best-case depth profile")
    return save_figure(fig, run, "thick_stack_maps", cfg.formats)


def plane_heights(cfg: FindingsConfig, run: "Run") -> list[Path]:
    """W–W and Se–Se distance across each gap, and W–Se per layer, for the relaxed 6+6 at `theta`
    against the material values (`vertical_profile_from_atoms`), with the twisted interface marked.
    Relaxed untwisted references that exist add their interface gap to the two gap panels."""
    from wse2_4dstem.analysis.bragg_library import vertical_profile_from_atoms
    from wse2_4dstem.materials import load_material
    from wse2_4dstem.structures.io import read_structure

    root = results_root(cfg)
    path = find_run(root, "relax", f"par_6p6_{cfg.theta}_sub0p2") / "relaxed.extxyz"
    atoms = read_structure(path)
    profile = vertical_profile_from_atoms(atoms)
    material = load_material(str(atoms.info["material"]))
    n_bottom = int(atoms.info["n_bottom"])
    gap_position = np.arange(len(profile.gaps_A)) - (n_bottom - 1.0)
    layer_position = np.arange(len(profile.below_A)) - (n_bottom - 0.5)
    panels = [
        ("W–W across a gap (Å)", gap_position, profile.gaps_A, material.d_interlayer_A),
        ("Se–Se across a gap (Å)", gap_position, profile.gaps_A - profile.above_A[:-1] - profile.below_A[1:],
         material.d_interlayer_A - 2 * material.chalcogen_height_A),
        ("W–Se within a layer (Å)", layer_position, 0.5 * (profile.below_A + profile.above_A), material.chalcogen_height_A),
    ]
    untwisted: dict[str, tuple[float, float]] = {}                      # stacking → (W–W, Se–Se) at the interface
    for stacking in cfg.untwisted_stackings:
        found = find_run(root, "relax", untwisted_stem(stacking, "6p6", cfg.theta), required=False)
        if found is not None:
            other = vertical_profile_from_atoms(read_structure(found / "relaxed.extxyz"))
            gap = n_bottom - 1
            untwisted[stacking] = (float(other.gaps_A[gap]),
                                   float(other.gaps_A[gap] - other.above_A[gap] - other.below_A[gap + 1]))
    extras = [[values[0] for values in untwisted.values()], [values[1] for values in untwisted.values()], []]
    fig, axes = _new_figure(3.15, 1, 3, sharex=True)
    limits = [(min(float(np.min(relaxed)), reference, *extra), max(float(np.max(relaxed)), reference, *extra))
              for (_, _, relaxed, reference), extra in zip(panels, extras)]
    span = 1.3 * max(high - low for low, high in limits)                # the same Å per inch in every panel
    offsets = np.linspace(-0.5, 0.5, len(untwisted)) if len(untwisted) > 1 else np.zeros(len(untwisted))
    for index, (axis, (title, position, relaxed, reference)) in enumerate(zip(axes, panels)):
        axis.axvline(0.0, color=AXIS, linewidth=0.8, zorder=1)
        axis.axhline(reference, color=MUTED, linewidth=1.4, zorder=2, label="material value")
        axis.plot(position, relaxed, "o", color=PARALLEL_COLOUR, markersize=4.5, markeredgecolor="white",
                  markeredgewidth=0.6, zorder=3, label=f"relaxed, θ = {_theta_label(cfg.theta)}")
        if index < 2:
            for offset, (stacking, values) in zip(offsets, untwisted.items()):
                axis.plot(offset, values[index], UNTWISTED_MARKERS[stacking], color=SECONDARY, markersize=4.5,
                          markerfacecolor="white", markeredgewidth=0.9, zorder=4, label=f"no twist, {stacking}")
        if index < 2:                                                  # gaps: the interface stands out
            at_interface = np.abs(position) < 1e-9
            note = (f"blocks {np.mean(relaxed[~at_interface]) - reference:+.2f}, "
                    f"interface {float(relaxed[at_interface][0]) - reference:+.2f} Å")
        else:
            note = f"all layers {np.mean(relaxed) - reference:+.3f} Å"
        axis.set_title(f"{title}\n{note.replace('-', '−')}", fontsize=8)
        axis.set_xlabel("position from the\ntwisted interface (layers)")
        centre = 0.5 * sum(limits[index])
        axis.set_ylim(centre - span / 2, centre + span / 2)
        axis.yaxis.set_major_formatter("{x:.2f}")
        axis.tick_params(axis="y", labelsize=7)
    handles, labels = axes[0].get_legend_handles_labels()              # below the panels: inside one it hides data
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), fontsize=7)
    _titles(fig, "The library's plane heights differ from the relaxed structure",
            f"parallel 6+6, θ = {_theta_label(cfg.theta)}, on the substrate; mean height of each atomic plane, same Å scale in "
            "all panels; vertical line: twisted interface")
    return save_figure(fig, run, "plane_heights", cfg.formats)


def disk_contrast(cfg: FindingsConfig, run: "Run") -> list[Path]:
    """Dot plot of each disk's contrast (std/mean, log scale) at `map_alpha` for the twisted and
    untwisted scans of 1+1 and 6+6, with and without membrane: how far the moiré signal stands
    above the flat reference. References that do not exist yet are left out."""
    from matplotlib.ticker import FuncFormatter, NullFormatter

    rows = contrast_rows(cfg)
    cases = ["twisted", *[name for name in cfg.untwisted_stackings if any(row["case"] == name for row in rows)]]
    groups = [("1p1", False), ("1p1", True), ("6p6", False), ("6p6", True)]
    offsets = np.linspace(-0.3, 0.3, len(cases)) if len(cases) > 1 else np.zeros(1)
    fig, axes = _new_figure(3.3, 1, 2, sharey=True)
    for axis, family in zip(axes, ("10", "11")):
        for position, (stack, membrane) in enumerate(groups):
            for offset, case in zip(offsets, cases):
                chosen = [row for row in rows if (row["stack"], row["membrane"], row["case"], row["family"])
                          == (stack, membrane, case, family)]
                if not chosen:
                    continue
                values = np.sort(chosen[0]["contrast"])
                values = values[values > 0]
                x = position + offset                    # one column per case; its disks stack along y
                twisted = case == "twisted"
                colour = PARALLEL_COLOUR if twisted else SECONDARY
                axis.vlines(x, values.min(), values.max(), color=colour, linewidth=0.8, alpha=0.6, zorder=2)
                axis.scatter(np.full(len(values), x), values, s=18, marker="o" if twisted else UNTWISTED_MARKERS[case],
                             color=colour, alpha=0.75, linewidths=0, zorder=3,
                             label=None if position else (f"θ = {_theta_label(cfg.theta)}" if twisted else f"no twist, {case}"))
        axis.set_yscale("log")
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        axis.yaxis.set_minor_formatter(NullFormatter())
        axis.set_xticks(range(len(groups)), [f"{stack.replace('p', '+')}\n{'on SiNₓ' if membrane else 'no SiNₓ'}"
                                             for stack, membrane in groups], fontsize=7)
        axis.set_xlim(-0.5, len(groups) - 0.5)
        axis.grid(axis="x", visible=False)
        axis.set_title(f"{{{family[0]},{family[1]}}} disks", fontsize=8.5)
    lowest = min(float(row["contrast"][row["contrast"] > 0].min()) for row in rows)
    axes[0].set_ylim(min(5e-4, 0.7 * lowest), 1.5)                     # the same decades with or without references
    axes[0].set_ylabel("disk contrast (std / mean)")
    axes[0].legend(loc="lower left", fontsize=7)
    note = "" if len(cases) > 1 else "; the untwisted references have not been run yet"
    _titles(fig, "Disk contrast of the moiré against the untwisted references",
            f"each marker is one disk; α = {_alpha_label(cfg.map_alpha)}, 80 kV, 20 nm SiNₓ at the exit side, "
            f"no background subtracted{note}")
    return save_figure(fig, run, "disk_contrast", cfg.formats)


FIGURES: dict[str, Callable[[FindingsConfig, "Run"], list[Path]]] = {
    "reconstruction_depth": reconstruction_depth, "disk_signal": disk_signal,
    "membrane_effect": membrane_effect, "bilayer_recovery": bilayer_recovery,
    "model_ladder": model_ladder, "thick_stack_maps": thick_stack_maps, "plane_heights": plane_heights,
    "disk_contrast": disk_contrast,
}


def make_figures(cfg: FindingsConfig, run: "Run") -> list[Path]:
    """Draw `cfg.figures` in order and return the files written."""
    validate_config(cfg)
    written: list[Path] = []
    for name in cfg.figures:
        written += FIGURES[name](cfg, run)
    return written
