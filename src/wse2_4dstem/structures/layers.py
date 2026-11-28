"""Single 1H MX₂ layers — the building block of every stack."""
from __future__ import annotations

from typing import Literal

import numpy as np
from ase import Atoms

from wse2_4dstem.materials import Material, StackingStep
from wse2_4dstem.structures import (BLOCK, LAYER, SUBLAYER, SUBLAYER_METAL,
                                    SUBLAYER_X_BOTTOM, SUBLAYER_X_TOP)

Orientation = Literal[0, 180]

# In-plane offset from the metal to both chalcogens of the same layer, in fractional
# coordinates of the 60° basis. Orientation 180 is the layer rotated 180° about the metal.
CHALCOGEN_OFFSET: dict[int, tuple[float, float]] = {
    0: (1 / 3, 1 / 3),
    180: (2 / 3, 2 / 3),
}


def lattice_vectors(a: float) -> np.ndarray:
    """Rows a1 = (a, 0) and a2 = (a/2, a·√3/2) — the 60° basis used everywhere."""
    return np.array([[a, 0.0], [a / 2, a * np.sqrt(3) / 2]])


def flip(orientation: Orientation) -> Orientation:
    return 180 if orientation == 0 else 0


def build_monolayer(
    material: Material,
    *,
    orientation: Orientation = 0,
    a: float | None = None,
    shift_frac: tuple[float, float] = (0.0, 0.0),
    z_metal: float = 0.0,
    layer: int = 0,
) -> Atoms:
    """One trigonal-prismatic (1H) MX₂ layer in the primitive hexagonal cell (3 atoms).

    Fractional positions in the 60° basis, before `shift_frac` is added:
      orientation 0:   metal at (0, 0); both chalcogens at (1/3, 1/3)
      orientation 180: the layer rotated 180° about the metal site; chalcogens at (2/3, 2/3)
    Chalcogens sit at ``z_metal ± material.chalcogen_height_A``.

    Parameters
    ----------
    a
        In-plane lattice constant; None → ``material.a_A``. Twisted structures pass the
        force field's own lattice constant here so relaxation starts strain-free.
    shift_frac
        Rigid in-plane shift (fractional), used to build 2H stacking.
    layer
        Value written to the ``layer`` array; ``sublayer`` is set per atom, ``block`` = 0.

    The z cell vector is a placeholder (1 Å); stack builders set the final cell.
    """
    if orientation not in CHALCOGEN_OFFSET:
        raise ValueError(f"orientation must be 0 or 180, got {orientation}")

    basis = lattice_vectors(a if a is not None else material.a_A)
    height = material.chalcogen_height_A

    metal_frac = np.asarray(shift_frac, dtype=float)
    chalcogen_frac = metal_frac + np.asarray(CHALCOGEN_OFFSET[orientation], dtype=float)

    metal_xy = metal_frac @ basis
    chalcogen_xy = chalcogen_frac @ basis

    positions = np.array([
        [*chalcogen_xy, z_metal - height],
        [*metal_xy, z_metal],
        [*chalcogen_xy, z_metal + height],
    ])
    symbols = [material.chalcogen, material.metal, material.chalcogen]

    cell = np.array([[*basis[0], 0.0], [*basis[1], 0.0], [0.0, 0.0, 1.0]])
    atoms = Atoms(symbols=symbols, positions=positions, cell=cell, pbc=True)
    atoms.set_array(LAYER, np.full(3, layer, dtype=int))
    atoms.set_array(BLOCK, np.zeros(3, dtype=int))
    atoms.set_array(SUBLAYER, np.array([SUBLAYER_X_BOTTOM, SUBLAYER_METAL, SUBLAYER_X_TOP], dtype=int))
    return atoms


def stacking_sequence(n_layers: int, first_orientation: Orientation = 0,
                      period: list[StackingStep] | None = None,
                      ) -> list[tuple[Orientation, tuple[float, float]]]:
    """Orientation and metal position (fractional) of each layer in a 2H block.

    2H means the metal of a layer sits above the chalcogens of the layer below, and its
    chalcogens above that layer's metal. That gives the recursion

        metal(i+1) = metal(i) + chalcogen_offset(orientation(i))
        orientation(i+1) = flip(orientation(i))

    which reproduces the natural 2H (AA′) polytype of WSe₂ for any starting orientation.

    `period` (task 5): an explicit `Material.stacking` instead of 2H — layer i takes step
    i mod len(period), lattice point at shift_thirds·(1/3, 1/3); for
    ``first_orientation = 180`` every orientation is flipped and every shift negated (the
    block rotated by 180°). The 2H period [(0, 0), (180, 1)] gives the recursion above up to
    lattice vectors (tested). MX₂ materials keep using the recursion (``period=None``),
    whose unreduced fractions fix today's atom order.
    """
    if period is not None:
        sign = -1 if first_orientation == 180 else 1
        steps = [period[index % len(period)] for index in range(n_layers)]
        return [(flip(step.orientation) if first_orientation == 180 else step.orientation,
                 (sign * step.shift_thirds / 3, sign * step.shift_thirds / 3))
                for step in steps]
    sequence: list[tuple[Orientation, tuple[float, float]]] = []
    orientation: Orientation = first_orientation
    metal = np.zeros(2)
    for _ in range(n_layers):
        sequence.append((orientation, (float(metal[0]), float(metal[1]))))
        metal = metal + np.asarray(CHALCOGEN_OFFSET[orientation])
        orientation = flip(orientation)
    return sequence
