"""Structure builders (single-orientation stacks and twisted stacks).

Shared conventions — also in docs/data_contracts.md:
- Hexagonal basis a1 = (a, 0, 0), a2 = (a/2, a·√3/2, 0), as in the BSc hBN code.
- Per-atom arrays: ``layer`` (0 = bottom), ``block`` (0 = bottom block, 1 = top block),
  ``sublayer`` (see constants below), ``atom_uid``, and ``positions_rigid``.
"""

LAYER = "layer"
BLOCK = "block"
SUBLAYER = "sublayer"
UID = "atom_uid"
POSITIONS_RIGID = "positions_rigid"

SUBLAYER_X_BOTTOM = 0   # chalcogen below the metal plane
SUBLAYER_METAL = 1      # the atom on the layer's lattice point (metal; for carbon A / lower atom)
SUBLAYER_X_TOP = 2      # chalcogen above the metal plane (graphene B, diamond upper atom)
SUBLAYER_TERMINATION = 3   # task 5: H capping an outer surface (only in the bottom and top layer)
