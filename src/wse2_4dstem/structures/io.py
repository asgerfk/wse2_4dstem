"""Structure files: the contract between builder → relaxation → simulation → ground truth.

See docs/data_contracts.md §1.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read, write

from wse2_4dstem.structures import (BLOCK, LAYER, POSITIONS_RIGID, SUBLAYER, SUBLAYER_TERMINATION, UID)

STRUCTURE_SCHEMA_VERSION = 1

REQUIRED_ARRAYS = ("layer", "block", "sublayer", "atom_uid", "positions_rigid")
REQUIRED_INFO = (
    "schema_version", "material", "n_bottom", "n_top", "interface",
    "theta_requested", "theta_actual", "m", "r", "a_used",
)


def finalize_structure(atoms: Atoms, **info) -> Atoms:
    """Add ``atom_uid`` and ``positions_rigid`` and the contract info, then validate.

    Called by every builder as the last step, so all structures look the same downstream.
    """
    atoms.set_array(UID, np.arange(len(atoms), dtype=int))
    atoms.set_array(POSITIONS_RIGID, atoms.get_positions().copy())
    atoms.info.update({"schema_version": STRUCTURE_SCHEMA_VERSION, **info})
    validate_structure(atoms)
    return atoms


def validate_structure(atoms: Atoms) -> None:
    """Raise ValueError listing every missing/inconsistent array or info key.

    Also checks: layer indices 0..n_bottom+n_top−1 all present, every layer holds exactly the
    sublayers of the material's basis with equal counts (0, 1, 2 for MX₂; 1, 2 for graphite
    and diamond), termination atoms (sublayer 3) only in the bottom and top layer and one per
    site there (two per site in a one-layer stack), unique atom_uid, schema_version supported.
    """
    problems: list[str] = []

    missing_arrays = [name for name in REQUIRED_ARRAYS if name not in atoms.arrays]
    if missing_arrays:
        problems.append(f"missing per-atom arrays: {missing_arrays}")
    missing_info = [key for key in REQUIRED_INFO if key not in atoms.info]
    if missing_info:
        problems.append(f"missing info keys: {missing_info}")

    if not problems:
        version = int(atoms.info["schema_version"])
        if version != STRUCTURE_SCHEMA_VERSION:
            problems.append(f"schema_version {version} != {STRUCTURE_SCHEMA_VERSION}")

        n_layers = int(atoms.info["n_bottom"]) + int(atoms.info["n_top"])
        layers = np.asarray(atoms.arrays[LAYER])
        present = set(np.unique(layers).tolist())
        if present != set(range(n_layers)):
            problems.append(f"layer indices {sorted(present)} != 0..{n_layers - 1}")

        sublayers = np.asarray(atoms.arrays[SUBLAYER])
        expected = _basis_sublayers(str(atoms.info["material"]))
        for layer in sorted(present):
            values, counts = np.unique(sublayers[layers == layer], return_counts=True)
            found = dict(zip(values.tolist(), counts.tolist()))
            caps = found.pop(SUBLAYER_TERMINATION, 0)
            if set(found) != expected:
                problems.append(f"layer {layer}: sublayers {sorted(found)} != {sorted(expected)} "
                                f"of material '{atoms.info['material']}'")
                continue
            if len(set(found.values())) != 1:
                problems.append(f"layer {layer}: sublayer counts {found} are not equal")
                continue
            sites = next(iter(found.values()))
            allowed = (0 if layer not in (0, n_layers - 1) else sites if n_layers > 1 else 2 * sites)
            if caps not in (0, allowed):
                problems.append(f"layer {layer}: {caps} termination atoms (allowed: one per site, "
                                f"in the bottom and top layer only)")

        uids = np.asarray(atoms.arrays[UID])
        if len(np.unique(uids)) != len(uids):
            problems.append("atom_uid values are not unique")

        blocks = set(np.unique(np.asarray(atoms.arrays[BLOCK])).tolist())
        if not blocks <= {0, 1}:
            problems.append(f"block values {sorted(blocks)} outside {{0, 1}}")

        rigid = np.asarray(atoms.arrays[POSITIONS_RIGID])
        if rigid.shape != atoms.get_positions().shape:
            problems.append(f"positions_rigid has shape {rigid.shape}")

    if problems:
        raise ValueError("invalid structure (docs/data_contracts.md §1):\n  - " + "\n  - ".join(problems))


def _basis_sublayers(material: str) -> set[int]:
    """Sublayers of a registry material's layer basis ({0, 1, 2} if it is not in the registry)."""
    from wse2_4dstem.materials import list_materials, load_material

    if material not in list_materials():
        return {0, 1, 2}
    return {atom.sublayer for atom in load_material(material).layer_basis()}


def write_structure(atoms: Atoms, path: str | Path) -> Path:
    """Validate, then write extended XYZ with all contract arrays and info."""
    validate_structure(atoms)
    path = Path(path).with_suffix(".extxyz")
    path.parent.mkdir(parents=True, exist_ok=True)
    write(str(path), atoms, format="extxyz")
    return path


def read_structure(path: str | Path) -> Atoms:
    """Read extended XYZ and validate it."""
    atoms = read(str(Path(path)), format="extxyz")
    validate_structure(atoms)
    return atoms


def to_abtem(atoms: Atoms, *, repeat: tuple[int, int] = (1, 1)) -> Atoms:
    """Orthogonal-cell copy for abTEM (``abtem.orthogonalize_cell``), optionally repeated.

    ``layer``/``block``/``sublayer`` survive (abTEM copies per-atom arrays), but ``atom_uid``
    and ``positions_rigid`` are dropped: orthogonalisation duplicates atoms, which would make
    both meaningless. Ground-truth analysis therefore always uses the original structure.
    """
    import abtem

    ortho = abtem.orthogonalize_cell(atoms.copy())
    for name in (UID, POSITIONS_RIGID):
        if name in ortho.arrays:
            del ortho.arrays[name]
    ortho.info = {key: value for key, value in atoms.info.items() if key in REQUIRED_INFO}
    if repeat != (1, 1):
        ortho = ortho.repeat((int(repeat[0]), int(repeat[1]), 1))
    return ortho


def repeats_for_extent(atoms: Atoms, extent_A: float) -> tuple[int, int]:
    """Lateral repeats needed for both in-plane cell edges to reach `extent_A`."""
    lengths = np.linalg.norm(np.asarray(atoms.cell)[:2, :2], axis=1)
    return tuple(max(1, int(np.ceil(extent_A / length))) for length in lengths)
