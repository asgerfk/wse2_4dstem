"""Force-field registry: ``configs/forcefields/<name>.yaml`` (+ parameter files in ``params/``).

A force field has an intralayer part (acts only within one layer) and an interlayer part
(acts only between layers). Both need to know which layer every atom is in, so atom types
are generated from the structure's ``layer``/``sublayer`` tags — the builder stays
force-field agnostic, and swapping force fields means swapping a YAML file.

Note: the choice is not physically neutral for this project. The interlayer distance of each
stacking — i.e. the vertical strain in the relaxed structures — comes straight from the
interlayer term. Validate with ``scripts/02_forcefield_check.py`` before trusting results.

Task 5 (carbon): the "intralayer" term is REBO with ``one_instance_per_layer: false``, i.e.
one instance on all atoms. For graphite its 2 Å cutoff keeps it inside the layers and ILP acts
between them; for diamond it is the whole covalent crystal and ``interlayer`` is None.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.data import atomic_masses, atomic_numbers

from wse2_4dstem.config import CONFIG_DIR, from_dict, load_yaml
from wse2_4dstem.structures import LAYER, SUBLAYER

FORCEFIELD_DIR = CONFIG_DIR / "forcefields"


@dataclass
class PairTerm:
    pair_style: str                      # LAMMPS pair style, e.g. "sw", "kolmogorov/crespi/full", "ilp/tmd"
    pair_style_args: str = ""            # e.g. "16.0 1" (cutoff, taper flag) for KC
    params_file: str = ""                # relative to configs/forcefields/
    one_instance_per_layer: bool = False # intralayer SW: one sub-style instance per layer in hybrid/overlay
    sublayer_elements: list[str] = field(default_factory=list)  # element label per sublayer as named in params_file


@dataclass
class ForceField:
    name: str
    description: str
    intralayer: PairTerm
    interlayer: PairTerm | None = None        # None → no interlayer term (diamond: one covalent potential)
    lattice_constant_A: float | None = None   # the FF's own equilibrium a (from 02_forcefield_check)
    units: str = "metal"
    atom_style: str = "full"                   # molecule ID = layer (needed by KC/ILP)
    references: list[str] = field(default_factory=list)
    validation: dict = field(default_factory=dict)   # DFT reference values used by 02_forcefield_check

    def params_path(self, term: PairTerm) -> Path:
        return FORCEFIELD_DIR / term.params_file


@dataclass
class TypeTable:
    """Mapping between (layer, sublayer) and LAMMPS atom types."""
    types: np.ndarray                          # per-atom LAMMPS type (1-based)
    labels: dict[int, tuple[int, int, str]]    # type → (layer, sublayer, element)
    masses: dict[int, float]

    @property
    def n_types(self) -> int:
        return len(self.labels)

    def types_of_layer(self, layer: int) -> list[int]:
        return [t for t, (l, _, _) in sorted(self.labels.items()) if l == layer]


def load_forcefield(name: str) -> ForceField:
    """Load ``configs/forcefields/<name>.yaml``.

    The parameter files are not checked here — reading e.g. ``lattice_constant_A`` must work
    before they have been obtained. `check_params_files` is called on the LAMMPS path.
    """
    return from_dict(ForceField, load_yaml(FORCEFIELD_DIR / f"{name}.yaml"))


def check_params_files(ff: ForceField) -> None:
    """Raise if a parameter file referenced by the force field is missing (before running LAMMPS)."""
    missing = [term.params_file for term in (ff.intralayer, ff.interlayer)
               if term is not None and term.params_file and not ff.params_path(term).is_file()]
    if missing:
        raise FileNotFoundError(
            f"force field '{ff.name}' refers to parameter files that are not in "
            f"{FORCEFIELD_DIR / 'params'}: {missing}. See that folder's README."
        )


def list_forcefields() -> list[str]:
    return sorted(path.stem for path in FORCEFIELD_DIR.glob("*.yaml"))


def assign_types(atoms: Atoms, ff: ForceField) -> TypeTable:
    """One LAMMPS type per (layer, sublayer) that occurs, in that order, so each layer's
    intralayer instance and the interlayer term can be restricted to the right atoms. Labels
    come from ``sublayer_elements`` when given (MX₂), else from the chemical symbols (carbon,
    and the H caps of diamond)."""
    layers = np.asarray(atoms.arrays[LAYER])
    sublayers = np.asarray(atoms.arrays[SUBLAYER])
    symbols = atoms.get_chemical_symbols()
    elements = ff.intralayer.sublayer_elements

    labels: dict[int, tuple[int, int, str]] = {}
    keys: dict[tuple[int, int], int] = {}
    for layer in sorted(set(layers.tolist())):
        for sublayer in sorted(set(sublayers[layers == layer].tolist())):
            label = elements[sublayer] if sublayer < len(elements) else None
            index = int(np.flatnonzero((layers == layer) & (sublayers == sublayer))[0])
            keys[(layer, sublayer)] = len(labels) + 1
            labels[len(labels) + 1] = (int(layer), int(sublayer), label or symbols[index])

    types = np.array([keys[(int(layer), int(sublayer))]
                      for layer, sublayer in zip(layers, sublayers)], dtype=int)
    masses = {
        number: float(atomic_masses[atomic_numbers[symbols[int(np.flatnonzero(types == number)[0])]]])
        for number in labels
    }
    return TypeTable(types=types, labels=labels, masses=masses)


def pair_commands(ff: ForceField, table: TypeTable) -> list[str]:
    """``pair_style`` and all ``pair_coeff`` lines for this structure.

    Intralayer: for each layer, map its own types to the element labels and all other types
    to NULL. Interlayer: map every type to its element; LAMMPS KC/ILP use molecule IDs to
    skip same-layer pairs. Several sub-styles go into ``hybrid/overlay``; a single one
    (REBO alone, diamond) is written as a plain pair style, whose pair_coeff must not name it.
    """
    layers = sorted({layer for layer, _, _ in table.labels.values()})
    intra, inter = ff.intralayer, ff.interlayer

    instances = len(layers) if intra.one_instance_per_layer else 1
    styles = [f"{intra.pair_style} {intra.pair_style_args}".strip()] * instances
    if inter is not None:
        styles.append(f"{inter.pair_style} {inter.pair_style_args}".strip())
    hybrid = len(styles) > 1
    commands = [f"pair_style hybrid/overlay {' '.join(styles)}" if hybrid else f"pair_style {styles[0]}"]

    all_types = sorted(table.labels)
    for position, layer in enumerate(layers, start=1):
        elements = []
        for number in all_types:
            this_layer, _, element = table.labels[number]
            elements.append(element if this_layer == layer or not intra.one_instance_per_layer else "NULL")
        # LAMMPS only accepts (and requires) a sub-style index when the style appears more
        # than once in the hybrid/overlay; with one layer the index would be read as the
        # parameter file name.
        suffix = f" {position}" if instances > 1 else ""
        style = f"{intra.pair_style}{suffix} " if hybrid else ""
        commands.append(f"pair_coeff * * {style}{ff.params_path(intra).as_posix()} {' '.join(elements)}")
        if not intra.one_instance_per_layer:
            break

    if inter is not None:
        interlayer_elements = [table.labels[number][2] for number in all_types]
        commands.append(
            f"pair_coeff * * {inter.pair_style} "
            f"{ff.params_path(inter).as_posix()} {' '.join(interlayer_elements)}"
        )
    return commands
