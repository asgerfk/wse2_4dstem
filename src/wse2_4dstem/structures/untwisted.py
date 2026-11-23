"""Untwisted reference stacks: the N+N stack at θ = 0 in the same supercell as a twisted run, so
its 4D-STEM scan has the same cell, scan grid, frame and membrane realisation and can be compared
with the twisted scan position by position.

The bottom block is the twisted builder's. The top block uses the same lattice, unrotated, with
one uniform registry at the interface, described atom over atom because the fractional shift
depends on the orientation of the bottom block's top layer (it alternates with N):

    2H  natural crystal, antiparallel interface: upper metal over lower chalcogen, and the reverse.
        With N+N this is one continuous 2N-layer 2H crystal (no interface at all).
    MX  parallel interface, upper metal over lower chalcogen.
    XM  parallel interface, upper chalcogen over lower metal.

MX and XM are the two domain stackings a parallel moiré reconstructs into, so they show what the
disks look like inside a fully relaxed domain. With c the chalcogen offset of the lower interface
layer (`layers.CHALCOGEN_OFFSET`), the top block's shift is +c for 2H and MX and −c for XM.

The structure's `theta_actual` is 0; `m` and `r` name the twisted cell it copies, and
`moire_period_A` holds that cell's period (there is no moiré, the value only sizes the cell).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from wse2_4dstem.materials import load_material
from wse2_4dstem.structures import (BLOCK, LAYER, SUBLAYER, SUBLAYER_METAL, SUBLAYER_X_BOTTOM,
                                    SUBLAYER_X_TOP)
from wse2_4dstem.structures.commensurate import moire_period_A, nearest_commensurate
from wse2_4dstem.structures.io import finalize_structure
from wse2_4dstem.structures.layers import CHALCOGEN_OFFSET, lattice_vectors, stacking_sequence
from wse2_4dstem.structures.stacks import concatenate
from wse2_4dstem.structures.twisted import (_lattice_constant, lattice_points_in_cell,
                                            minimum_image_xy, stack_layers)

if TYPE_CHECKING:
    from ase import Atoms

    from wse2_4dstem.structures.twisted import Interface

STACKINGS = ("2H", "MX", "XM")
ON_TOP_TOLERANCE_A = 0.1               # in-plane distance below which one atom counts as over another


@dataclass
class UntwistedStackConfig:
    """Config for scripts/02a_build_untwisted.py."""
    material: str = "wse2"
    n_bottom: int = 1
    n_top: int = 1
    stacking: str = "MX"               # 2H | MX | XM (module docstring)
    cell_theta_deg: float = 2.0        # the twisted cell to copy (supercell, scan grid, membrane)
    r: int = 1                         # its commensurate-cell index
    a_A: float | None = None           # explicit lattice constant; overrides a_from_forcefield
    a_from_forcefield: str | None = "swmod_ilp_wse2"   # as the twisted cells that were relaxed
    vacuum_A: float = 20.0             # total vacuum along z, as the twisted builder
    max_atoms: int = 400_000


def validate_config(cfg: UntwistedStackConfig) -> None:
    """Raise on an unknown stacking, an empty block or a non-positive cell angle."""
    if cfg.stacking not in STACKINGS:
        raise ValueError(f"unknown stacking {cfg.stacking!r} (use one of {STACKINGS})")
    if cfg.n_bottom < 1 or cfg.n_top < 1:
        raise ValueError(f"need at least one layer per block, got {cfg.n_bottom}+{cfg.n_top}")
    if not cfg.cell_theta_deg > 0:
        raise ValueError(f"cell_theta_deg must be > 0, got {cfg.cell_theta_deg}")


def stacking_registry(stacking: str, n_bottom: int) -> tuple["Interface", tuple[float, float]]:
    """Interface type and the top block's fractional in-plane shift (module docstring), relative to
    `twisted.stack_layers`, which puts the two interface metals on top of each other."""
    if stacking not in STACKINGS:
        raise ValueError(f"unknown stacking {stacking!r} (use one of {STACKINGS})")
    orientation = stacking_sequence(n_bottom, 0)[-1][0]
    first, second = CHALCOGEN_OFFSET[orientation]
    if stacking == "XM":
        return "parallel", ((-first) % 1.0, (-second) % 1.0)
    return ("antiparallel" if stacking == "2H" else "parallel"), (first, second)


def build_untwisted_stack(cfg: UntwistedStackConfig) -> "Atoms":
    """The rigid reference stack, in the hexagonal supercell of `nearest_commensurate(cell_theta_deg, r)`:
    both blocks on the bottom lattice through `twisted.stack_layers`, the top block shifted by
    `stacking_registry`, wrapped, and finalised per data contract §1 with `theta_actual` = 0 and
    `stacking` in `info`."""
    validate_config(cfg)
    material = load_material(cfg.material)
    a = _lattice_constant(cfg, material)
    cell = nearest_commensurate(cfg.cell_theta_deg, cfg.r)
    n_atoms = 3 * cell.n_sites_per_layer * (cfg.n_bottom + cfg.n_top)
    if n_atoms > cfg.max_atoms:
        raise ValueError(f"the cell of θ = {cell.theta_deg:.3f}° needs {n_atoms} atoms (> max_atoms = {cfg.max_atoms})")

    basis = lattice_vectors(a)
    supercell = cell.supercell @ basis
    points = lattice_points_in_cell(basis, supercell)
    if len(points) != cell.n_sites_per_layer:
        raise RuntimeError(f"found {len(points)} lattice sites, expected {cell.n_sites_per_layer}")
    interface, shift = stacking_registry(cfg.stacking, cfg.n_bottom)
    layers, cell_height = stack_layers(material, cfg.n_bottom, cfg.n_top, interface, {0: basis, 1: basis},
                                       {0: points, 1: points}, cfg.vacuum_A)
    shift_xy = np.asarray(shift) @ basis
    for layer in layers:
        if int(layer.arrays[BLOCK][0]) == 1:
            positions = layer.get_positions()
            positions[:, :2] += shift_xy
            layer.set_positions(positions)
    atoms = concatenate(layers, np.array([[*supercell[0], 0.0], [*supercell[1], 0.0], [0.0, 0.0, cell_height]]))
    atoms.wrap()
    return finalize_structure(atoms, material=material.name, n_bottom=cfg.n_bottom, n_top=cfg.n_top,
                              interface=interface, theta_requested=0.0, theta_actual=0.0, m=int(cell.m),
                              r=int(cell.r), a_used=a, moire_period_A=moire_period_A(cell.theta_deg, a),
                              stacking=cfg.stacking)


def measure_stacking(atoms: "Atoms") -> str:
    """Which of `STACKINGS` the interface has, read from the atom positions alone (which atom sits
    over which at the interface), independently of the builder's shift. Raises for any other
    registry. Layers n_bottom − 1 and n_bottom are the interface; a sample of sites is enough for
    a uniform stack."""
    lower_layer = int(atoms.info["n_bottom"]) - 1
    tags, sublayers = np.asarray(atoms.arrays[LAYER]), np.asarray(atoms.arrays[SUBLAYER])
    xy = atoms.get_positions()[:, :2]
    cell = np.asarray(atoms.cell)

    def plane(layer: int, sublayer: int) -> np.ndarray:
        return xy[(tags == layer) & (sublayers == sublayer)]

    def on_top(upper: np.ndarray, lower: np.ndarray) -> bool:
        sample = upper[:16]
        nearest = [np.linalg.norm(minimum_image_xy(lower - site, cell), axis=1).min() for site in sample]
        return bool(np.max(nearest) < ON_TOP_TOLERANCE_A)

    metal_over_x = on_top(plane(lower_layer + 1, SUBLAYER_METAL), plane(lower_layer, SUBLAYER_X_TOP))
    x_over_metal = on_top(plane(lower_layer + 1, SUBLAYER_X_BOTTOM), plane(lower_layer, SUBLAYER_METAL))
    if metal_over_x and x_over_metal:
        return "2H"
    if metal_over_x:
        return "MX"
    if x_over_metal:
        return "XM"
    raise ValueError("the interface is none of 2H, MX, XM")
