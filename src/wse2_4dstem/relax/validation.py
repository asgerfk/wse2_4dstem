"""Force-field validation (scripts/02_forcefield_check.py).

Two checks decide whether a force field's relaxed structures — and in particular their
vertical strain — can be trusted:

1. Monolayer equilibrium lattice constant → stored as ``lattice_constant_A`` in the FF YAML
   and used by the twisted builder.
2. Interlayer distance and energy of the high-symmetry bilayer stackings, compared with DFT:
     parallel (R-type):      AA (M over M, X over X), MX (M over X), XM (X over M)
     antiparallel (H-type):  2H / AA′ (M over X, X over M), M-over-M, X-over-X
   Stackings are described atom-over-atom because names vary between papers.

Every energy is a LAMMPS single point (``minimize 0 0 0 0``), so this needs a working
``site.lammps_cmd`` and the parameter files referenced by the force field.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from ase import Atoms

from wse2_4dstem.materials import Material
from wse2_4dstem.relax.forcefields import load_forcefield
from wse2_4dstem.relax.lammps import write_inputs
from wse2_4dstem.relax.protocols import RelaxProtocol
from wse2_4dstem.sites import Site
from wse2_4dstem.structures.io import finalize_structure
from wse2_4dstem.structures.layers import CHALCOGEN_OFFSET, build_monolayer
from wse2_4dstem.structures.stacks import concatenate

# (interface type, orientation of the upper layer, fractional shift of the upper layer)
STACKINGS: dict[str, tuple[str, int, tuple[float, float]]] = {
    "parallel_AA": ("parallel", 0, (0.0, 0.0)),                 # M over M, X over X
    "parallel_MX": ("parallel", 0, (1 / 3, 1 / 3)),             # M over X
    "parallel_XM": ("parallel", 0, (2 / 3, 2 / 3)),             # X over M
    "antiparallel_2H": ("antiparallel", 180, (1 / 3, 1 / 3)),   # natural 2H
    "antiparallel_MM": ("antiparallel", 180, (0.0, 0.0)),       # M over M
    "antiparallel_XX": ("antiparallel", 180, (2 / 3, 2 / 3)),   # X over X
}


@dataclass
class ForceFieldCheckConfig:
    forcefield: str = "sw_kc_wse2"
    material: str = "wse2"
    a_scan_A: list[float] = field(default_factory=lambda: [3.20, 3.36, 0.005])       # start, stop, step
    spacing_scan_A: list[float] = field(default_factory=lambda: [5.8, 7.6, 0.02])    # interlayer distance scan


def _finalize(atoms: Atoms, material: Material, a: float, n_bottom: int, n_top: int,
              interface: str) -> Atoms:
    return finalize_structure(atoms, material=material.name, n_bottom=n_bottom, n_top=n_top,
                              interface=interface, theta_requested=0.0, theta_actual=0.0,
                              m=0, r=0, a_used=a)


def monolayer(material: Material, a: float, vacuum_A: float = 20.0) -> Atoms:
    layer = build_monolayer(material, a=a, z_metal=vacuum_A / 2, layer=0)
    cell = np.array(layer.cell)
    cell[2] = [0.0, 0.0, vacuum_A + 2 * material.chalcogen_height_A]
    atoms = concatenate([layer], cell)
    atoms.wrap()
    return _finalize(atoms, material, a, 1, 0, "none")


def high_symmetry_bilayers(material: Material, a: float, spacing_A: float | None = None
                           ) -> dict[str, Atoms]:
    """Primitive-cell bilayers for each stacking listed above, keyed by name."""
    spacing = float(spacing_A if spacing_A is not None else material.d_interlayer_A)
    vacuum = 20.0
    height = material.chalcogen_height_A

    bilayers: dict[str, Atoms] = {}
    for name, (interface, orientation, shift) in STACKINGS.items():
        lower = build_monolayer(material, orientation=0, a=a, z_metal=vacuum / 2, layer=0)
        upper = build_monolayer(material, orientation=orientation, a=a, shift_frac=shift,
                                z_metal=vacuum / 2 + spacing, layer=1)
        upper.set_array("block", np.ones(len(upper), dtype=int))
        cell = np.array(lower.cell)
        cell[2] = [0.0, 0.0, vacuum + spacing + 2 * height]
        atoms = concatenate([lower, upper], cell)
        atoms.wrap()
        bilayers[name] = _finalize(atoms, material, a, 1, 1, interface)
    return bilayers


def single_point_energy(atoms: Atoms, ff_name: str, site: Site, workdir: Path) -> float:
    """Energy of `atoms` with the force field, via a zero-step LAMMPS minimisation."""
    from wse2_4dstem.relax.lammps import run_lammps

    ff = load_forcefield(ff_name)
    protocol = RelaxProtocol(min_styles=["cg"], maxiter=0, maxeval=0)
    files = write_inputs(atoms, ff, protocol, Path(workdir))
    return float(run_lammps(files, site)["final_energy_eV"])


def monolayer_lattice_constant(ff_name: str, material: Material, scan: list[float],
                               site: Site, workdir: Path) -> dict:
    """Energy vs a for a monolayer (LAMMPS single points); return the minimum (parabolic fit)."""
    values = np.arange(scan[0], scan[1] + scan[2] / 2, scan[2])
    energies = np.array([
        single_point_energy(monolayer(material, float(a)), ff_name, site, Path(workdir) / f"a_{a:.4f}")
        for a in values
    ])
    best = int(np.argmin(energies))
    window = slice(max(0, best - 2), min(len(values), best + 3))
    coefficients = np.polyfit(values[window], energies[window], 2)
    return {
        "a_scan_A": values.tolist(),
        "energy_eV": energies.tolist(),
        "a_min_A": float(-coefficients[1] / (2 * coefficients[0])),
    }


def interlayer_binding_curves(ff_name: str, material: Material, a: float, scan: list[float],
                              site: Site, workdir: Path) -> dict[str, dict]:
    """Energy vs interlayer distance per stacking; return equilibrium distance and energy."""
    spacings = np.arange(scan[0], scan[1] + scan[2] / 2, scan[2])
    curves: dict[str, dict] = {}
    for name in STACKINGS:
        energies = []
        for spacing in spacings:
            atoms = high_symmetry_bilayers(material, a, float(spacing))[name]
            energies.append(single_point_energy(
                atoms, ff_name, site, Path(workdir) / name / f"d_{spacing:.3f}"))
        energies = np.array(energies)
        best = int(np.argmin(energies))
        window = slice(max(0, best - 2), min(len(spacings), best + 3))
        coefficients = np.polyfit(spacings[window], energies[window], 2)
        curves[name] = {
            "spacing_A": spacings.tolist(),
            "energy_eV": energies.tolist(),
            "d_min_A": float(-coefficients[1] / (2 * coefficients[0])),
            "e_min_eV": float(energies[best]),
        }
    return curves


def compare_to_reference(curves: dict[str, dict], reference: dict) -> dict[str, dict]:
    """Table of FF vs DFT (distance difference, energy ordering) for the report."""
    distances = reference.get("interlayer_distance_A", {}) if reference else {}
    ordering = sorted(curves, key=lambda name: curves[name]["e_min_eV"])
    table = {}
    for name, curve in curves.items():
        dft = distances.get(name)
        table[name] = {
            "d_forcefield_A": curve["d_min_A"],
            "d_dft_A": dft,
            "difference_A": None if dft is None else float(curve["d_min_A"] - float(dft)),
            "energy_rank": ordering.index(name) + 1,
        }
    return table
