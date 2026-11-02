"""Tilt-series orchestration (scripts/03a_tilt_series.py): simulate → integrate → fit → plot.

Changes from the BSc ``pristine_thickness.py``: per-atomic-plane slices, s_z with tan θ,
symmetric tilt range with a fitted offset, structure-aware kinematic models with integer-N
selection, smaller Bragg apertures.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from wse2_4dstem.materials import load_material
from wse2_4dstem.sim.diffraction import simulate_diffraction
from wse2_4dstem.sim.potential import PotentialConfig
from wse2_4dstem.storage import save_zarr
from wse2_4dstem.structures.io import to_abtem
from wse2_4dstem.structures.stacks import build_2h_stack
from wse2_4dstem.tilt.bragg import (ALL_INDICES, check_spot_positions, family_style,
                                    hexagonal_g_vectors, integrate_bragg)
from wse2_4dstem.tilt.fit import FitConfig, fit_layer_count, fit_sinc2_thickness
from wse2_4dstem.tilt.kinematic import model_library

if TYPE_CHECKING:
    from wse2_4dstem.runs import Run


@dataclass
class TiltSweep:
    max_deg: float = 8.0
    step_deg: float = 0.5
    fine_below_deg: float = 3.0            # finer steps near zero tilt, where thick stacks change fastest
    fine_step_deg: float = 0.25
    axis: str = "x"
    mode: str = "shear_atoms"      # see wse2_4dstem.sim.diffraction; "beam" needs thin uniform slices


@dataclass
class TiltSeriesConfig:
    """Config for scripts/03a_tilt_series.py."""
    energy_eV: float = 80e3
    material: str = "wse2"
    n_layers: list[int] = field(default_factory=lambda: [1, 2, 3, 4, 5, 6, 8])
    lateral_repeat: int = 5
    potential: PotentialConfig = field(default_factory=PotentialConfig)
    tilt: TiltSweep = field(default_factory=TiltSweep)
    aperture_radius: float = 0.05          # 1/Å
    max_angle_mrad: float = 120.0
    fit: FitConfig = field(default_factory=FitConfig)
    save_patterns: bool = False            # every (N, tilt) pattern as zarr — off by default


@dataclass
class RotatedCheckConfig:
    """Config for scripts/03b_tilt_rotated_check.py."""
    energy_eV: float = 80e3
    material: str = "wse2"
    n_layers: int = 3
    tilt_deg: float = 15.0
    flake_size_A: float = 100.0            # finite flake for the rotated case (edges give streaks; keep apertures away)
    cell_padding_A: float = 30.0
    potential: PotentialConfig = field(default_factory=PotentialConfig)
    aperture_radius: float = 0.05
    max_angle_mrad: float = 120.0


def tilt_angles_deg(sweep: TiltSweep) -> list[float]:
    """Symmetric list −max…+max with finer steps inside ±fine_below."""
    if sweep.axis != "x":
        raise NotImplementedError("only tilt about x is implemented (s_z = g_y·tan θ)")
    coarse = np.arange(0.0, sweep.max_deg + 1e-9, sweep.step_deg)
    fine = np.arange(0.0, min(sweep.fine_below_deg, sweep.max_deg) + 1e-9, sweep.fine_step_deg)
    positive = np.union1d(np.round(coarse, 6), np.round(fine, 6))
    return sorted(set(np.concatenate([-positive, positive]).tolist()))


def _stack(cfg: TiltSeriesConfig, n_layers: int):
    material = load_material(cfg.material)
    atoms = build_2h_stack(n_layers, material, vacuum_A=10.0)
    return to_abtem(atoms, repeat=(cfg.lateral_repeat, cfg.lateral_repeat))


def simulate_series(cfg: TiltSeriesConfig, run: "Run") -> dict:
    """Multislice patterns for every (N, tilt) → integrated Bragg intensities, cached as JSON
    (plus zarr patterns) so ``--refit`` can redo the analysis without re-simulating."""
    material = load_material(cfg.material)
    g_vectors = hexagonal_g_vectors(material.a_A)
    angles = tilt_angles_deg(cfg.tilt)

    intensities: dict[int, dict[Any, list[float]]] = {}
    for n_layers in cfg.n_layers:
        atoms = _stack(cfg, n_layers)
        per_reflection: dict[Any, list[float]] = {index: [] for index in g_vectors}
        print(f"[3a] {n_layers} L ({len(atoms)} atoms), {len(angles)} tilts")

        for i, angle in enumerate(angles):
            patterns = simulate_diffraction(
                atoms, material, cfg.potential,
                energy_eV=cfg.energy_eV,
                tilt_deg=angle, tilt_mode=cfg.tilt.mode,
                max_angle_mrad=cfg.max_angle_mrad,
            )
            if i == 0 or abs(angle) == max(abs(a) for a in angles):
                check_spot_positions(patterns, g_vectors, cfg.aperture_radius)
            if cfg.save_patterns and not run.dry_run:
                save_zarr(patterns, run.path("patterns", f"n{n_layers:02d}_tilt{angle:+06.2f}.zarr"))

            for index, value in integrate_bragg(patterns, g_vectors, cfg.aperture_radius).items():
                per_reflection[index].append(value)
        intensities[n_layers] = per_reflection

    data = {
        "tilts_deg": angles,
        "energy_eV": cfg.energy_eV,
        "material": cfg.material,
        "aperture_radius": cfg.aperture_radius,
        "intensities": intensities,
    }
    if not run.dry_run:
        run.write_json("intensities.json", data)
    return data


def analyse_series(cfg: TiltSeriesConfig, data: dict, run: "Run") -> dict:
    """Kinematic model library → integer-N fits (+ sinc² comparison) → tables and figures:
    intensity vs tilt, N_fit vs N_true, residual vs N (breakdown indicator), s_z overlays."""
    material = load_material(cfg.material)
    g_vectors = hexagonal_g_vectors(material.a_A)
    tilts = np.asarray(data["tilts_deg"], dtype=float)

    # Models on a grid extended by the offset bounds, so the shifted model stays interpolated.
    margin = max(abs(value) for value in cfg.fit.tilt_offset_bounds_deg) + cfg.tilt.step_deg
    model_tilts = np.arange(tilts.min() - margin, tilts.max() + margin + 1e-9,
                            cfg.tilt.fine_step_deg / 2)
    models = model_library(cfg.fit.n_candidates, g_vectors, model_tilts,
                           cfg.energy_eV, cfg.material)

    results: dict[int, dict[str, Any]] = {}
    for n_true, per_reflection in data["intensities"].items():
        n_true = int(n_true)
        measured = {tuple(index): np.asarray(values, dtype=float)
                    for index, values in per_reflection.items()}
        fit = fit_layer_count(measured, tilts, models, cfg.fit, model_tilts_deg=model_tilts)

        reference = tuple(cfg.fit.reflections[min(1, len(cfg.fit.reflections) - 1)])
        g = g_vectors[reference]
        sinc = fit_sinc2_thickness(
            measured[reference], tilts, float(g[1]), float(np.linalg.norm(g)),
            cfg.energy_eV, t_init_A=n_true * material.d_interlayer_A,
        )
        results[n_true] = {
            "n_fit": fit.n_best,
            "residual_rel": fit.residual_rel,
            "tilt_offset_deg": fit.tilt_offset_deg,
            "residual_by_n": fit.residual_by_n,
            "sinc2": sinc,
        }
        print(f"[3a] N_true {n_true}: N_fit {fit.n_best}, residual {fit.residual_rel:.4f}, "
              f"offset {fit.tilt_offset_deg:+.2f}°, sinc² t = "
              f"{sinc.get('t_fit_A', float('nan')):.1f} Å (true {n_true * material.d_interlayer_A:.1f})")

    summary = {"config": dataclasses.asdict(cfg), "results": results}
    if not run.dry_run:
        run.write_json("layer_count_fits.json", summary)
        plot_series(cfg, data, models, model_tilts, results, run)
    return summary


def plot_series(cfg: TiltSeriesConfig, data: dict, models: dict, model_tilts: np.ndarray,
                results: dict, run: "Run") -> None:
    """Three figures: intensity vs tilt, recovered vs true layer count, residual vs N."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from wse2_4dstem.plotting.style import figure

    tilts = np.asarray(data["tilts_deg"], dtype=float)
    reflections = [tuple(index) for index in cfg.fit.reflections]
    layer_counts = sorted(int(n) for n in data["intensities"])
    colors = plt.cm.viridis(np.linspace(0.05, 0.95, len(layer_counts)))

    fig, axes = figure(width_frac=1.0, aspect=0.4, ncols=len(reflections), sharex=True)
    for axis, reflection in zip(np.atleast_1d(axes), reflections):
        for color, n_layers in zip(colors, layer_counts):
            values = np.asarray(data["intensities"][n_layers][reflection], dtype=float)
            axis.plot(tilts, values / values.max(), marker="o", markersize=2.2,
                      linewidth=1.0, color=color, label=f"{n_layers} L")
        axis.set_xlabel("tilt (°)")
        axis.set_title(f"{{{reflection[0]},{reflection[1]}}}")
    np.atleast_1d(axes)[0].set_ylabel("normalised intensity")
    np.atleast_1d(axes)[-1].legend(ncol=2)
    fig.tight_layout()
    fig.savefig(run.path("intensity_vs_tilt.png"))
    plt.close(fig)

    fig, axis = figure(width_frac=0.6, aspect=0.9)
    true = np.array(sorted(results))
    fitted = np.array([results[n]["n_fit"] for n in true])
    axis.plot(true, true, "k--", linewidth=1.0, alpha=0.6, label="y = x")
    axis.plot(true, fitted, "o", markersize=5, label="kinematic fit")
    axis.set_xlabel("true layer count")
    axis.set_ylabel("fitted layer count")
    axis.legend()
    fig.tight_layout()
    fig.savefig(run.path("layer_count_recovery.png"))
    plt.close(fig)

    fig, axis = figure(width_frac=0.6, aspect=0.8)
    axis.plot(true, [results[n]["residual_rel"] for n in true], "o-", markersize=4, linewidth=1.2)
    axis.set_xlabel("true layer count")
    axis.set_ylabel("relative RMS residual")
    axis.set_title("kinematic breakdown indicator")
    fig.tight_layout()
    fig.savefig(run.path("residual_vs_layers.png"))
    plt.close(fig)


def run_rotated_check(cfg: RotatedCheckConfig, run: "Run") -> dict:
    """Bragg intensities from beam tilt (periodic cell) vs rotated finite flake (untilted beam).

    Note: in the rotated case the spots sit at g_y / cos θ in the detector frame (projected
    lattice is foreshortened), so apertures must be placed there.
    """
    import numpy as np

    material = load_material(cfg.material)
    g_vectors = hexagonal_g_vectors(material.a_A)
    theta = np.radians(cfg.tilt_deg)

    # (a) periodic cell, tilted beam — what the tilt series does
    periodic = to_abtem(build_2h_stack(cfg.n_layers, material, vacuum_A=10.0),
                        repeat=_repeats(material.a_A, cfg.flake_size_A))
    tilted = {
        mode: integrate_bragg(
            simulate_diffraction(periodic, material, cfg.potential, energy_eV=cfg.energy_eV,
                                 tilt_deg=cfg.tilt_deg, tilt_mode=mode,
                                 max_angle_mrad=cfg.max_angle_mrad),
            g_vectors, cfg.aperture_radius)
        for mode in ("shear_atoms", "beam")
    }

    # (b) finite flake physically rotated about x, untilted beam
    flake = _finite_flake(periodic, cfg.flake_size_A)
    flake.rotate(cfg.tilt_deg, "x", center="COM")
    flake.center(vacuum=cfg.cell_padding_A / 2)
    rotated_patterns = simulate_diffraction(flake, material, cfg.potential,
                                            energy_eV=cfg.energy_eV,
                                            max_angle_mrad=cfg.max_angle_mrad)
    foreshortened = {index: np.array([g[0], g[1] / np.cos(theta)]) for index, g in g_vectors.items()}
    rotated = integrate_bragg(rotated_patterns, foreshortened, cfg.aperture_radius)

    comparison = {}
    for index in g_vectors:
        entry = {"rotated": rotated[index]}
        for mode, values in tilted.items():
            entry[mode] = values[index]
            entry[f"ratio_{mode}"] = (float(values[index] / rotated[index])
                                      if rotated[index] else float("nan"))
        comparison[str(index)] = entry

    summary = {
        "tilt_deg": cfg.tilt_deg,
        "expected_path_length_error": float(1 / np.cos(theta) - 1),
        "per_reflection": comparison,
    }
    for mode in tilted:
        ratios = [entry[f"ratio_{mode}"] for entry in comparison.values()
                  if np.isfinite(entry[f"ratio_{mode}"])]
        summary[f"median_ratio_{mode}"] = float(np.median(ratios)) if ratios else float("nan")
        print(f"[3b] {cfg.tilt_deg}° {mode}: median tilted/rotated intensity ratio = "
              f"{summary[f'median_ratio_{mode}']:.3f} (1/cos θ − 1 = "
              f"{summary['expected_path_length_error']:.3f})")
    if not run.dry_run:
        run.write_json("rotated_check.json", summary)
    return summary


def _repeats(a: float, extent_A: float) -> tuple[int, int]:
    return (max(1, int(np.ceil(extent_A / a))), max(1, int(np.ceil(extent_A / (a * np.sqrt(3))))))


def _finite_flake(atoms, size_A: float):
    """Cut a square flake out of a periodic slab (edges are free, as in a real sample)."""
    positions = atoms.get_positions()
    centre = positions[:, :2].mean(axis=0)
    inside = np.all(np.abs(positions[:, :2] - centre) < size_A / 2, axis=1)
    flake = atoms[inside]
    flake.set_pbc(True)
    return flake
