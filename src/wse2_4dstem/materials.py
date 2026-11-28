"""Material registry: one YAML file per material in ``configs/materials/``.

Adding a material (MoSe₂, hBN for encapsulation, ...) means adding a file, not code.

A material describes one *layer* (its basis atoms on a hexagonal lattice) and how layers
stack. MX₂ entries give ``metal``/``chalcogen``/``chalcogen_height_A`` and get the 1H basis
and 2H stacking implicitly. Other layered units give ``basis`` and ``stacking`` explicitly
(task 5: a graphene layer, or a diamond (111) bilayer, for which "layer" means bilayer).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from wse2_4dstem.config import CONFIG_DIR, from_dict, load_yaml


@dataclass
class BasisAtom:
    """One atom of a layer's basis.

    ``site: lattice`` puts it on the layer's lattice point; ``site: offset`` at
    ``structures.layers.CHALCOGEN_OFFSET[orientation]`` from it, so the 180° orientation is the
    layer rotated about the lattice point (for MX₂ the chalcogens, for a diamond bilayer the
    upper atom, for graphene the B sublattice). `sublayer` is the contract tag: 1 is the atom on
    the lattice point (the metal for MX₂), 0 / 2 the others below / above or level with it.
    """
    element: str
    site: Literal["lattice", "offset"]
    z_A: float                         # height above the layer's reference plane (the sublayer-1 atom)
    sublayer: int


@dataclass
class StackingStep:
    """One layer of the repeating stacking sequence of a block, for a block whose first layer
    has orientation 0. Its lattice point sits at ``shift_thirds · (1/3, 1/3)`` (fractional,
    60° basis). A block starting with orientation 180 uses the sequence rotated by 180°:
    every orientation flipped and every shift negated."""
    orientation: Literal[0, 180]
    shift_thirds: int


@dataclass
class Termination:
    """Atoms capping the dangling bonds of the two outer surfaces of a stack (diamond (111)).

    One `element` atom per lattice site, `bond_A` straight below the lowest atom of layer 0
    and straight above the highest atom of the top layer; tagged ``SUBLAYER_TERMINATION``.
    Only correct for surfaces whose dangling bond is vertical (a (111) shuffle-plane cut).
    """
    element: str = "H"
    bond_A: float = 1.09


@dataclass
class Material:
    name: str                          # registry key, e.g. "wse2"
    formula: str                       # "WSe2"
    a_A: float                         # in-plane lattice constant (experimental bulk value)
    d_interlayer_A: float              # spacing of the layers' reference planes in the natural crystal
    metal: str | None = None           # MX₂ only: "W"
    chalcogen: str | None = None       # MX₂ only: "Se"
    chalcogen_height_A: float | None = None   # MX₂ only: chalcogen plane above/below the metal plane
    basis: list[BasisAtom] | None = None      # None → the MX₂ 1H basis from the three fields above
    stacking: list[StackingStep] | None = None   # None → 2H
    termination: Termination | None = None    # None → bare outer surfaces (vdW layers need none)
    dw_sigmas_A: dict[str, float | None] = field(default_factory=dict)   # 1D RMS displacement per element (frozen phonons)
    sources: dict[str, str] = field(default_factory=dict)                # citation per value

    def __post_init__(self) -> None:
        """Turn the `basis` / `stacking` dicts from YAML into dataclasses (`from_dict` does not
        recurse into lists; unknown keys raise here too) and check the layer description."""
        where = f"material '{self.name}'"
        if self.basis is not None:
            self.basis = [entry if isinstance(entry, BasisAtom)
                          else from_dict(BasisAtom, entry, where=f"basis[{index}].")
                          for index, entry in enumerate(self.basis)]
        if self.stacking is not None:
            self.stacking = [entry if isinstance(entry, StackingStep)
                             else from_dict(StackingStep, entry, where=f"stacking[{index}].")
                             for index, entry in enumerate(self.stacking)]

        if self.basis is None:
            missing = [key for key in ("metal", "chalcogen", "chalcogen_height_A") if getattr(self, key) is None]
            if missing:
                raise ValueError(f"{where}: give either `basis` or all MX₂ fields (missing {missing})")
        else:
            if self.stacking is None:
                raise ValueError(f"{where}: an explicit `basis` needs an explicit `stacking`")
            sublayers = [atom.sublayer for atom in self.basis]
            if sorted(set(sublayers)) != sorted(sublayers) or not set(sublayers) <= {0, 1, 2}:
                raise ValueError(f"{where}: basis sublayers {sublayers} must be distinct values of 0, 1, 2")
            if 1 not in sublayers:
                raise ValueError(f"{where}: the basis needs a sublayer-1 atom (the one on the lattice point)")
            for atom in self.basis:
                if atom.site not in ("lattice", "offset"):
                    raise ValueError(f"{where}: basis site must be 'lattice' or 'offset', got {atom.site!r}")
                if (atom.sublayer == 1) != (atom.site == "lattice"):
                    raise ValueError(f"{where}: the sublayer-1 atom, and only it, sits on the lattice point")
        if self.stacking is not None:
            if not self.stacking or (self.stacking[0].orientation, self.stacking[0].shift_thirds) != (0, 0):
                raise ValueError(f"{where}: stacking must start with {{orientation: 0, shift_thirds: 0}}")
            if any(step.orientation not in (0, 180) for step in self.stacking):
                raise ValueError(f"{where}: stacking orientations must be 0 or 180")

    def layer_basis(self) -> list[BasisAtom]:
        """`basis`, or for MX₂ [X offset −h → 0, M lattice 0 → 1, X offset +h → 2].

        The MX₂ form gives exactly the atoms and order `twisted.stack_layers` produced before
        task 5 (all sites of sublayer 0, then 1, then 2), so WSe₂ structures do not change.
        """
        if self.basis is not None:
            return list(self.basis)
        height = float(self.chalcogen_height_A)
        return [BasisAtom(self.chalcogen, "offset", -height, 0),
                BasisAtom(self.metal, "lattice", 0.0, 1),
                BasisAtom(self.chalcogen, "offset", height, 2)]

    def stacking_period(self) -> list[StackingStep]:
        """`stacking`, or for MX₂ the 2H period [(0, 0), (180, 1)], which matches
        `layers.stacking_sequence` up to lattice vectors."""
        if self.stacking is not None:
            return list(self.stacking)
        return [StackingStep(0, 0), StackingStep(180, 1)]

    def sigmas(self) -> dict[str, float]:
        """Frozen-phonon sigmas, raising if a value is still missing from the registry."""
        missing = [element for element, sigma in self.dw_sigmas_A.items() if sigma is None]
        if missing or not self.dw_sigmas_A:
            raise ValueError(
                f"material '{self.name}' has no Debye-Waller sigma for {missing or 'any element'}; "
                f"fill dw_sigmas_A in configs/materials/{self.name}.yaml "
                f"(or run with n_frozen_phonons: 1)"
            )
        return {element: float(sigma) for element, sigma in self.dw_sigmas_A.items()}


def load_material(name: str) -> Material:
    """Load ``configs/materials/<name>.yaml``."""
    return from_dict(Material, load_yaml(CONFIG_DIR / "materials" / f"{name}.yaml"))


def list_materials() -> list[str]:
    """Names of all materials in the registry."""
    return sorted(path.stem for path in (CONFIG_DIR / "materials").glob("*.yaml"))
