"""Twisted stacks: a bottom 2H block and a top 2H block rotated by θ.

`interface` is the relative orientation of the **two layers that touch at the twisted
interface** (what reconstructs):

- ``parallel``     ≈ θ         (R-type): reconstructs into triangular domains of two
                                 different stackings (MX / XM)
- ``antiparallel`` ≈ 180° + θ   (H-type): reconstructs into hexagonal domains of the natural
                                 2H stacking

Which one a sample has depends on how it was made — see `fabrication.interface_for`.

Task 5 (carbon): the same builder makes twisted few-layer graphite (``parallel`` and
``antiparallel`` are the same structure there, graphene being 6-fold symmetric) and diamond
(111) twist grain boundaries, where a "layer" is a (111) bilayer, ``parallel`` relaxes towards
perfect-crystal domains and ``antiparallel`` (≈ 60° + θ) towards Σ3-twin domains. See
``configs/materials/{graphite,diamond}.yaml``.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Literal

import numpy as np
from ase import Atoms

from wse2_4dstem.materials import Material, load_material
from wse2_4dstem.structures import (BLOCK, LAYER, SUBLAYER, SUBLAYER_METAL, SUBLAYER_TERMINATION,
                                    SUBLAYER_X_BOTTOM, SUBLAYER_X_TOP)
from wse2_4dstem.structures.commensurate import moire_period_A, nearest_commensurate
from wse2_4dstem.structures.io import finalize_structure
from wse2_4dstem.structures.layers import (CHALCOGEN_OFFSET, Orientation, flip,
                                           lattice_vectors, stacking_sequence)
from wse2_4dstem.structures.stacks import concatenate

Interface = Literal["parallel", "antiparallel"]


@dataclass
class TwistedStackConfig:
    material: str = "wse2"
    n_bottom: int = 2
    n_top: int = 2
    theta_deg: float = 2.0
    interface: Interface = "antiparallel"
    r: int = 1                         # commensurate-cell index; r = 1 covers 1–5° well
    a_A: float | None = None           # explicit lattice constant; overrides everything below
    a_from_forcefield: str | None = None   # take a from this force field (use for anything that will be relaxed)
    vacuum_A: float = 20.0             # total vacuum along z
    max_atoms: int = 400_000           # refuse to build larger cells (guards against a typo in θ)
    strain: dict | None = None         # hook for heterostrain; not implemented yet


def rotation_matrix(theta_rad: float) -> np.ndarray:
    cos, sin = math.cos(theta_rad), math.sin(theta_rad)
    return np.array([[cos, -sin], [sin, cos]])


def lattice_points_in_cell(basis: np.ndarray, supercell: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """All lattice points of `basis` (rows a1, a2) inside the supercell (rows t1, t2).

    Points are generated over a generous integer range, wrapped into the cell and
    de-duplicated, which is robust when the rotated lattice's points land on the boundary.
    """
    supercell_inv = np.linalg.inv(supercell)
    basis_inv = np.linalg.inv(basis)

    corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]) @ supercell
    indices = corners @ basis_inv
    low = np.floor(indices.min(axis=0)).astype(int) - 2
    high = np.ceil(indices.max(axis=0)).astype(int) + 2

    grid = np.stack(np.meshgrid(np.arange(low[0], high[0] + 1),
                                np.arange(low[1], high[1] + 1), indexing="ij"), axis=-1)
    fractional = (grid.reshape(-1, 2) @ basis) @ supercell_inv
    fractional = np.mod(fractional, 1.0)
    fractional[fractional > 1.0 - tol] -= 1.0
    fractional[np.abs(fractional) < tol] = 0.0

    _, unique = np.unique(np.round(fractional / tol).astype(np.int64), axis=0, return_index=True)
    return fractional[np.sort(unique)] @ supercell


def _lattice_constant(cfg: TwistedStackConfig, material: Material) -> float:
    if cfg.a_A is not None:
        return float(cfg.a_A)
    if cfg.a_from_forcefield:
        from wse2_4dstem.relax.forcefields import load_forcefield

        value = load_forcefield(cfg.a_from_forcefield).lattice_constant_A
        if value is None:
            warnings.warn(
                f"force field '{cfg.a_from_forcefield}' has no lattice_constant_A yet — using the "
                f"experimental a = {material.a_A} Å. Run scripts/02_forcefield_check.py and fill it "
                f"in before relaxing, or the relaxation starts from a uniformly strained cell.",
                stacklevel=2,
            )
            return float(material.a_A)
        return float(value)
    return float(material.a_A)


def stack_layers(material: Material, n_bottom: int, n_top: int, interface: Interface,
                 bases: dict[int, np.ndarray], points: dict[int, np.ndarray],
                 vacuum_A: float) -> tuple[list[Atoms], float]:
    """Steps 2–4 of `build_twisted_stack`: the per-layer Atoms of a bottom and a top block
    (block 0/1 with lattice basis `bases[block]` and lattice sites `points[block]`), and the
    cell height. Shared with the untwisted, shifted stacks of the Bragg library (task 4c), so
    both use the same orientations, metal offsets and z positions.

    Each layer is ``material.layer_basis()`` on every lattice site, atoms ordered by basis
    entry (for MX₂: all sublayer-0 atoms, then 1, then 2, as before task 5). Blocks follow
    ``material.stacking`` (2H recursion for MX₂). Reference planes (sublayer 1) are
    ``d_interlayer_A`` apart, across the interface too; the cell height is
    (n − 1)·d + (max − min of the basis z_A) + vacuum, plus 2·bond_A with a termination, which
    `terminate_surfaces` adds here. The top block's first lattice point sits over the bottom
    block's last one: for diamond that is not a bonded registry at the rotation centre, which
    only translates the moiré (every registry occurs in the cell)."""
    period = material.stacking               # None → 2H recursion (keeps the MX₂ atom order)
    bottom_sequence = stacking_sequence(n_bottom, 0, period)
    last_orientation, last_metal = bottom_sequence[-1]
    first_top: Orientation = last_orientation if interface == "parallel" else flip(last_orientation)
    top_sequence = [
        (orientation, (metal[0] + last_metal[0], metal[1] + last_metal[1]))
        for orientation, metal in stacking_sequence(n_top, first_top, period)
    ]

    atom_basis = material.layer_basis()
    heights = [atom.z_A for atom in atom_basis]
    cap = material.termination.bond_A if material.termination is not None else 0.0

    n_layers = n_bottom + n_top
    spacing = material.d_interlayer_A
    z_first_metal = vacuum_A / 2 + cap - min(heights)
    cell_height = (n_layers - 1) * spacing + (max(heights) - min(heights)) + 2 * cap + vacuum_A

    layers: list[Atoms] = []
    for index, (orientation, metal_frac) in enumerate([*bottom_sequence, *top_sequence]):
        block = 0 if index < n_bottom else 1
        layer_basis = bases[block]
        layer_points = points[block]
        z_metal = z_first_metal + index * spacing

        site_xy = {
            "lattice": layer_points + np.asarray(metal_frac) @ layer_basis,
            "offset": layer_points + (np.asarray(metal_frac)
                                      + np.asarray(CHALCOGEN_OFFSET[orientation])) @ layer_basis,
        }
        n_sites = len(layer_points)
        positions = np.vstack([np.column_stack([site_xy[atom.site], np.full(n_sites, z_metal + atom.z_A)])
                               for atom in atom_basis])
        symbols = [atom.element for atom in atom_basis for _ in range(n_sites)]

        layer = Atoms(symbols=symbols, positions=positions, pbc=True)
        layer.set_array(LAYER, np.full(len(layer), index, dtype=int))
        layer.set_array(BLOCK, np.full(len(layer), block, dtype=int))
        layer.set_array(SUBLAYER, np.repeat([atom.sublayer for atom in atom_basis], n_sites).astype(int))
        layers.append(layer)
    return terminate_surfaces(layers, material), cell_height


def terminate_surfaces(layers: list[Atoms], material: Material) -> list[Atoms]:
    """Cap both outer surfaces with ``material.termination`` (no-op when it is None).

    One atom per lattice site, ``bond_A`` straight below every atom of the lowest plane of
    layers[0] and straight above every atom of the highest plane of layers[-1]; tagged with
    that layer's `layer` and `block` and ``sublayer = SUBLAYER_TERMINATION``, appended after
    the layer's own atoms. Only valid for vertical dangling bonds (diamond (111) cut at the
    shuffle plane), so it raises unless exactly one basis atom lies in each capped plane.
    """
    termination = material.termination
    if termination is None:
        return layers
    atom_basis = material.layer_basis()
    heights = np.array([atom.z_A for atom in atom_basis])

    def capped(layer: Atoms, plane_z: float, direction: int) -> Atoms:
        owners = [atom.sublayer for atom in atom_basis if abs(atom.z_A - plane_z) < 1e-9]
        if len(owners) != 1:
            raise ValueError(f"material '{material.name}': the {'lowest' if direction < 0 else 'highest'} "
                             f"plane of a layer holds {len(owners)} basis atoms; termination needs exactly one")
        mask = np.asarray(layer.arrays[SUBLAYER]) == owners[0]
        positions = layer.get_positions()[mask] + np.array([0.0, 0.0, direction * termination.bond_A])
        caps = Atoms(symbols=[termination.element] * len(positions), positions=positions, pbc=True)
        for name, value in ((LAYER, layer.arrays[LAYER][0]), (BLOCK, layer.arrays[BLOCK][0]),
                            (SUBLAYER, SUBLAYER_TERMINATION)):
            caps.set_array(name, np.full(len(caps), value, dtype=int))
        return layer + caps

    layers = list(layers)
    layers[0] = capped(layers[0], float(heights.min()), -1)
    layers[-1] = capped(layers[-1], float(heights.max()), +1)
    return layers


def n_atoms_per_site(material: Material, n_layers: int) -> int:
    """Atoms per lattice site of an n-layer stack: basis atoms per layer, plus the two caps."""
    return len(material.layer_basis()) * n_layers + (2 if material.termination is not None else 0)


def build_twisted_stack(cfg: TwistedStackConfig) -> Atoms:
    """Build the rigid (unrelaxed) twisted stack in its hexagonal commensurate supercell.

    Steps:
      0. Lattice constant: `a_A` if set, else the force field's ``lattice_constant_A`` if
         `a_from_forcefield` is set, else ``material.a_A``.
      1. ``nearest_commensurate(cfg.theta_deg, cfg.r)`` → cell and θ_actual; warn if
         |θ_actual − θ_requested| is large.
      2. Bottom block: `n_bottom` layers stacked as the material's natural crystal (2H for
         MX₂, Bernal for graphite, ABC for diamond) on the supercell.
      3. Top block: `n_top` layers stacked the same way, lattice rotated by θ_actual about the origin
         (the rotation centre only translates the moiré). The orientation of its lowest layer
         is set from `interface`: same orientation as the bottom block's top layer for
         ``parallel``, opposite (180°) for ``antiparallel``. Its metal sublattice starts at the
         same fractional position as the bottom block's top layer, so the two interface layers
         are metal-over-metal at the rotation centre (every other registry occurs in the moiré).
      4. z: continuous spacing ``d_interlayer`` across the interface.
      5. Tags: ``layer``, ``block``, ``sublayer``, ``atom_uid``, ``positions_rigid`` = positions;
         info per docs/data_contracts.md.
      6. Outer surfaces capped by `terminate_surfaces` (inside `stack_layers`) if the material
         has a termination (diamond).
    Raises ValueError if the atom count would exceed `max_atoms`.
    """
    if cfg.n_bottom < 1 or cfg.n_top < 1:
        raise ValueError(f"need at least one layer per block, got {cfg.n_bottom}+{cfg.n_top}")
    if cfg.interface not in ("parallel", "antiparallel"):
        raise ValueError(f"interface must be 'parallel' or 'antiparallel', got {cfg.interface!r}")
    if cfg.strain:
        raise NotImplementedError("heterostrain is not implemented yet (TwistedStackConfig.strain)")

    material = load_material(cfg.material)
    a = _lattice_constant(cfg, material)
    cell = nearest_commensurate(cfg.theta_deg, cfg.r)

    n_layers = cfg.n_bottom + cfg.n_top
    n_atoms = n_atoms_per_site(material, n_layers) * cell.n_sites_per_layer
    if n_atoms > cfg.max_atoms:
        raise ValueError(
            f"θ = {cell.theta_deg:.3f}° with {n_layers} layers needs {n_atoms} atoms "
            f"(> max_atoms = {cfg.max_atoms}); use a larger angle or raise max_atoms"
        )
    if abs(cell.theta_deg - cfg.theta_deg) > 0.05 * max(cfg.theta_deg, 1e-6):
        warnings.warn(
            f"nearest commensurate angle for r={cfg.r} is {cell.theta_deg:.3f}°, "
            f"not the requested {cfg.theta_deg:.3f}°",
            stacklevel=2,
        )

    basis = lattice_vectors(a)
    supercell = cell.supercell @ basis
    theta = math.radians(cell.theta_deg)
    basis_top = basis @ rotation_matrix(theta).T

    points = {
        0: lattice_points_in_cell(basis, supercell),
        1: lattice_points_in_cell(basis_top, supercell),
    }
    for block, block_points in points.items():
        if len(block_points) != cell.n_sites_per_layer:
            raise RuntimeError(
                f"block {block}: found {len(block_points)} lattice sites, expected "
                f"{cell.n_sites_per_layer} — commensurate cell construction is inconsistent"
            )

    layers, cell_height = stack_layers(material, cfg.n_bottom, cfg.n_top, cfg.interface,
                                      {0: basis, 1: basis_top}, points, cfg.vacuum_A)

    full_cell = np.array([[*supercell[0], 0.0], [*supercell[1], 0.0], [0.0, 0.0, cell_height]])
    atoms = concatenate(layers, full_cell)
    atoms.wrap()

    return finalize_structure(
        atoms,
        material=material.name,
        n_bottom=cfg.n_bottom,
        n_top=cfg.n_top,
        interface=cfg.interface,
        theta_requested=float(cfg.theta_deg),
        theta_actual=float(cell.theta_deg),
        m=int(cell.m),
        r=int(cell.r),
        a_used=a,
        moire_period_A=moire_period_A(cell.theta_deg, a),
    )


def _layer_mask(atoms: Atoms, layer: int, sublayer: int | None = None) -> np.ndarray:
    mask = np.asarray(atoms.arrays[LAYER]) == layer
    if sublayer is not None:
        mask &= np.asarray(atoms.arrays[SUBLAYER]) == sublayer
    return mask


def minimum_image_xy(vectors: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """Shortest in-plane equivalents of `vectors` under the (triclinic) in-plane cell."""
    inplane = np.asarray(cell)[:2, :2]
    fractional = vectors @ np.linalg.inv(inplane)
    fractional -= np.round(fractional)
    return fractional @ inplane


def _bond_angle(origins: np.ndarray, targets: np.ndarray, cell: np.ndarray, fold: int) -> float:
    """Circular mean of the angle to the nearest `targets` point, modulo 360°/`fold`.

    fold = 6 → lattice orientation (nearest-neighbour direction, 6-fold degenerate)
    fold = 3 → metal→chalcogen direction (3-fold degenerate); tells 0° from 180° layers apart
    """
    sample = origins[: min(len(origins), 32)]
    angles = []
    for origin in sample:
        deltas = minimum_image_xy(targets - origin, cell)
        distances = np.linalg.norm(deltas, axis=1)
        distances[distances < 1e-6] = np.inf                  # skip the atom itself
        nearest = deltas[np.argmin(distances)]
        angles.append(math.atan2(nearest[1], nearest[0]))
    mean = np.mean(np.exp(1j * fold * np.asarray(angles)))
    return math.degrees(np.angle(mean) / fold) % (360.0 / fold)


def measure_twist_deg(atoms: Atoms, lower_layer: int, upper_layer: int) -> float:
    """Twist between two layers measured from the atom positions (metal sublattices).

    Used by tests to check that ``info["theta_actual"]`` matches the geometry.
    """
    cell = np.asarray(atoms.cell)
    angles = []
    for layer in (lower_layer, upper_layer):
        metals = atoms.get_positions()[_layer_mask(atoms, layer, SUBLAYER_METAL)][:, :2]
        angles.append(_bond_angle(metals, metals, cell, fold=6))
    difference = (angles[1] - angles[0]) % 60.0
    return difference - 60.0 if difference > 30.0 else difference


def measure_interface(atoms: Atoms) -> Interface:
    """Classify the interface from the geometry: compare the in-plane metal→chalcogen bond
    directions of the two interface layers (same → parallel, reversed → antiparallel)."""
    n_bottom = int(atoms.info["n_bottom"])
    if int(atoms.info.get("n_top", 0)) < 1:
        raise ValueError("structure has no top block, so it has no twisted interface")

    cell = np.asarray(atoms.cell)
    positions = atoms.get_positions()
    angles = []
    for layer in (n_bottom - 1, n_bottom):
        metals = positions[_layer_mask(atoms, layer, SUBLAYER_METAL)][:, :2]
        chalcogens = positions[_layer_mask(atoms, layer, SUBLAYER_X_TOP)][:, :2]
        angles.append(_bond_angle(metals, chalcogens, cell, fold=3))

    difference = (angles[1] - angles[0]) % 120.0
    if difference > 60.0:
        difference -= 120.0
    return "parallel" if abs(difference) < 30.0 else "antiparallel"
