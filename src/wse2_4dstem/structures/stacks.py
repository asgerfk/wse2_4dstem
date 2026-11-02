"""Single-orientation 2H stacks (tasks 1 and 3)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ase import Atoms

from wse2_4dstem.materials import Material, load_material
from wse2_4dstem.structures import BLOCK, LAYER, SUBLAYER
from wse2_4dstem.structures.io import finalize_structure, repeats_for_extent, to_abtem
from wse2_4dstem.structures.layers import Orientation, build_monolayer, stacking_sequence


@dataclass
class StackSpec:
    """Config block describing a single-orientation stack for simulation."""
    material: str = "wse2"
    n_layers: int = 1
    lateral_extent_A: float = 30.0   # the orthogonal cell is repeated until both edges are ≥ this
    vacuum_A: float = 10.0           # total vacuum along z (half below, half above)


def concatenate(layers: list[Atoms], cell: np.ndarray) -> Atoms:
    """Merge per-layer Atoms into one cell, keeping the layer/block/sublayer arrays."""
    atoms = Atoms(
        symbols=[symbol for layer in layers for symbol in layer.get_chemical_symbols()],
        positions=np.vstack([layer.get_positions() for layer in layers]),
        cell=cell,
        pbc=True,
    )
    for name in (LAYER, BLOCK, SUBLAYER):
        atoms.set_array(name, np.concatenate([layer.arrays[name] for layer in layers]))
    return atoms


def build_2h_stack(
    n_layers: int,
    material: Material,
    *,
    a: float | None = None,
    first_orientation: Orientation = 0,
    vacuum_A: float = 10.0,
) -> Atoms:
    """N-layer 2H stack (natural 2H_c / AA′ polytype of WSe₂) in the primitive cell.

    Layer i has orientation `first_orientation` for even i and the opposite for odd i; odd
    layers are also shifted by (1/3, 1/3), so the metal of each layer sits above the chalcogens
    of the layer below and vice versa. Layers are spaced by ``material.d_interlayer_A``.

    Sets ``layer`` = i, ``block`` = 0, ``sublayer``, ``atom_uid``, ``positions_rigid`` and the
    contract info (``n_bottom = n_layers``, ``n_top = 0``, ``interface = "none"``, θ = 0).
    """
    if n_layers < 1:
        raise ValueError(f"n_layers must be ≥ 1, got {n_layers}")

    a = float(a if a is not None else material.a_A)
    spacing = material.d_interlayer_A
    height = material.chalcogen_height_A

    z_first_metal = vacuum_A / 2 + height
    cell_height = (n_layers - 1) * spacing + 2 * height + vacuum_A

    layers = [
        build_monolayer(material, orientation=orientation, a=a, shift_frac=shift,
                        z_metal=z_first_metal + index * spacing, layer=index)
        for index, (orientation, shift) in enumerate(stacking_sequence(n_layers, first_orientation))
    ]
    cell = np.array(layers[0].cell)
    cell[2] = [0.0, 0.0, cell_height]

    atoms = concatenate(layers, cell)
    atoms.wrap()
    return finalize_structure(
        atoms, material=material.name, n_bottom=n_layers, n_top=0, interface="none",
        theta_requested=0.0, theta_actual=0.0, m=0, r=0, a_used=a,
    )


def build_from_spec(spec: StackSpec) -> Atoms:
    """`build_2h_stack` → orthogonal cell (`io.to_abtem`) → repeated to ≥ `lateral_extent_A`."""
    material = load_material(spec.material)
    atoms = build_2h_stack(spec.n_layers, material, vacuum_A=spec.vacuum_A)
    orthogonal = to_abtem(atoms)
    return to_abtem(atoms, repeat=repeats_for_extent(orthogonal, spec.lateral_extent_A))
