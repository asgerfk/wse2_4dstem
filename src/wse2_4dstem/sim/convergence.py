"""Convergence of multislice parameters for WSe₂ (scripts/01a_convergence.py).

Same method as the BSc ``convergence.py``: one-at-a-time sweeps scored by family-mean Bragg
intensities ({1,0}, {1,1}, {2,0}). A parameter counts as converged when the intensities change
by less than `tolerance` over the last two refinements; the coarsest converged value goes into
``configs/production/wse2_<E>kV.yaml``. W scatters far more strongly than B/N, so the hBN
production values do not carry over.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml

from wse2_4dstem.materials import load_material
from wse2_4dstem.sim.diffraction import simulate_diffraction
from wse2_4dstem.sim.potential import PotentialConfig
from wse2_4dstem.structures.io import to_abtem
from wse2_4dstem.structures.stacks import build_2h_stack
from wse2_4dstem.tilt.bragg import family_means, hexagonal_g_vectors, integrate_bragg

if TYPE_CHECKING:
    from wse2_4dstem.runs import Run


@dataclass
class ConvergenceSweeps:
    sampling_A: list[float] = field(default_factory=lambda: [0.10, 0.07, 0.05, 0.035, 0.025])
    n_frozen_phonons: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16])
    slicing: list[str | float] = field(default_factory=lambda: [6.48, 3.24, 1.62, "atomic_planes", 1.0, 0.5, 0.25, 0.1])


@dataclass
class ConvergenceConfig:
    """Config for scripts/01a_convergence.py."""
    energy_eV: float = 80e3
    material: str = "wse2"
    potential: PotentialConfig = field(default_factory=PotentialConfig)   # baseline for the other sweeps
    sweeps: ConvergenceSweeps = field(default_factory=ConvergenceSweeps)
    n_layers_slicing_sweep: int = 5        # slicing only matters for multilayers
    lateral_repeat: int = 5                 # primitive cells per edge (as in the BSc study)
    tolerance: float = 0.02
    aperture_radius: float = 0.05
    max_angle_mrad: float = 120.0


def _structure(cfg: ConvergenceConfig, n_layers: int):
    material = load_material(cfg.material)
    atoms = build_2h_stack(n_layers, material, vacuum_A=10.0)
    return to_abtem(atoms, repeat=(cfg.lateral_repeat, cfg.lateral_repeat))


def _run_point(cfg: ConvergenceConfig, atoms, potential: PotentialConfig) -> dict[str, float]:
    material = load_material(cfg.material)
    patterns = simulate_diffraction(
        atoms, material, potential,
        energy_eV=cfg.energy_eV, max_angle_mrad=cfg.max_angle_mrad,
    )
    g_vectors = hexagonal_g_vectors(material.a_A)
    return family_means(integrate_bragg(patterns, g_vectors, cfg.aperture_radius))


def coarsest_converged(values: list[Any], results: list[dict[str, float]], tolerance: float) -> Any:
    """First value whose family means are within `tolerance` of the most refined point.

    The sweeps are ordered coarse → fine, so the reference is the last entry.
    """
    reference = results[-1]
    for value, result in zip(values, results):
        deviations = [abs(result[name] - reference[name]) / abs(reference[name])
                      for name in reference if reference[name]]
        if deviations and max(deviations) < tolerance:
            return value
    return values[-1]


def run_convergence(cfg: ConvergenceConfig, run: "Run") -> dict:
    """Run the three sweeps; save patterns (zarr), Bragg summaries (JSON), convergence plots;
    return the recommended production parameters (also written to the run dir as YAML)."""
    monolayer = _structure(cfg, 1)
    multilayer = _structure(cfg, cfg.n_layers_slicing_sweep)

    sweeps: dict[str, dict[str, Any]] = {}

    def sweep(name: str, values: list[Any], atoms, make_potential) -> None:
        results = []
        for value in values:
            potential = make_potential(value)
            means = _run_point(cfg, atoms, potential)
            results.append(means)
            print(f"  {name} = {value}: " + ", ".join(f"{k} {v:.4e}" for k, v in means.items()))
        sweeps[name] = {
            "values": values,
            "family_means": results,
            "converged": coarsest_converged(values, results, cfg.tolerance),
        }

    base = cfg.potential
    print(f"[1a] sampling sweep ({len(cfg.sweeps.sampling_A)} points)")
    sweep("sampling_A", list(cfg.sweeps.sampling_A), monolayer,
          lambda value: dataclasses.replace(base, sampling_A=value))

    print(f"[1a] frozen-phonon sweep ({len(cfg.sweeps.n_frozen_phonons)} points)")
    sweep("n_frozen_phonons", list(cfg.sweeps.n_frozen_phonons), monolayer,
          lambda value: dataclasses.replace(base, n_frozen_phonons=value))

    print(f"[1a] slicing sweep ({len(cfg.sweeps.slicing)} points, {cfg.n_layers_slicing_sweep} layers)")
    sweep("slicing", list(cfg.sweeps.slicing), multilayer,
          lambda value: dataclasses.replace(base, slicing=value))

    recommended = {
        "energy_eV": float(cfg.energy_eV),
        "potential": {
            "sampling_A": sweeps["sampling_A"]["converged"],
            "slicing": sweeps["slicing"]["converged"],
            "n_frozen_phonons": sweeps["n_frozen_phonons"]["converged"],
            "parametrization": base.parametrization,
            "projection": base.projection,
            "seed": base.seed,
        },
    }

    if not run.dry_run:
        run.write_json("convergence.json", {"config": dataclasses.asdict(cfg), "sweeps": sweeps,
                                            "recommended": recommended})
        run.path("production.yaml").write_text(
            "# Recommended production parameters from this convergence run.\n"
            "# Copy into configs/production/ once you are happy with the curves.\n"
            + yaml.safe_dump(recommended, sort_keys=False), encoding="utf-8")
        plot_convergence(sweeps, run)

    print("[1a] recommended:", recommended["potential"])
    return recommended


def plot_convergence(sweeps: dict[str, dict[str, Any]], run: "Run") -> None:
    """One panel per sweep: family-mean Bragg intensity, normalised to the most refined point."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from wse2_4dstem.plotting.style import figure
    from wse2_4dstem.tilt.bragg import family_style

    fig, axes = figure(width_frac=1.0, aspect=0.38, ncols=len(sweeps))
    for axis, (name, sweep) in zip(np.atleast_1d(axes), sweeps.items()):
        labels = [str(value) for value in sweep["values"]]
        for family in sweep["family_means"][0]:
            values = np.array([result[family] for result in sweep["family_means"]])
            axis.plot(range(len(values)), values / values[-1], label=family,
                      **{"color": family_style(family)["color"], "marker": family_style(family)["marker"]},
                      linewidth=1.2, markersize=3.5)
        axis.set_xticks(range(len(labels)))
        axis.set_xticklabels(labels, rotation=45, ha="right")
        axis.axhline(1.0, color="k", linestyle="--", linewidth=0.7, alpha=0.5)
        axis.set_xlabel(name)
        axis.set_title(f"converged: {sweep['converged']}")
    np.atleast_1d(axes)[0].set_ylabel("family mean / finest")
    np.atleast_1d(axes)[-1].legend()
    fig.tight_layout()
    fig.savefig(run.path("convergence.png"))
    plt.close(fig)
