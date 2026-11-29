"""Task 5d — depth prediction with the full trigonal stiffness (C14), for diamond (111).

Why. The chain of task 5c (`depth_comparison.predicted_profile`) keeps only the transverse
(twist-like) displacement, C66 within the layers and C44 between them. In (111) diamond C14
(± 119 GPa, next to C44 = 554 GPa) couples that displacement to the longitudinal and vertical
ones. The three then decay together, and one of the resulting modes decays more slowly than
the chain's (continuum, q = |G|: 1.54/q instead of 0.93/q), so it takes over deep in the slab.
Result (05c, ``depth_comparison/diamond_c14.yaml``: all harmonics, 5b constants, nothing
fitted below the interface layer). Where w ≥ 0.01, the largest |w/prediction − 1| of the two
blocks is 2.8 / 5.9 / 4.4 / 6.1 % for 24+24 at 1 / 2 / 3 / 5° (chain 4.0 / 23 / 16 / 17 %) and
3.4 % for 48+48 at 2° (chain 12 %). Deeper, the chain is up to 20× too low (24+24 at 5°). At
the layers checked there this model stays within 2 % for 48+48 at 2° down to layer 36, and
within 17 % for 24+24 at 5°. Nearer the interface it is no better than the chain: both are
usually a few % above w. In 24+24 at 1°, C14 hardly matters.

Model. Same idea as the chain, with three components per layer. For one moiré harmonic
e^{iG·r}, layer j (0 = interface layer, n − 1 = outer layer) has the complex amplitude
U_j = (x, y, z). With n̂ = G/|G|, q = |G| and the block's stiffness tensor C (lab frame),

    Q_ik = q²·n̂_j C_ijkl n̂_l      R_ik = q·n̂_j C_ijk3      T_ik = C_i3k3

the energy per area is a sum over layers and over the bonds between neighbouring layers,

    E = Σ_j ½·d·U_j†·Q·U_j  +  Σ_bonds d·[½·D†·T·D + Re((i·M)†·R·D)]
    D = (U_{j+1} − U_j)/(s·d),   M = (U_j + U_{j+1})/2,   s = +1 for the top block (z grows
    away from the interface), −1 for the bottom block.

Minimise E over layers 1 … n − 1 with U_0 held fixed. The outer layer has no bond beyond it,
so it is traction-free without an extra condition, as in the chain. The result is one
block-tridiagonal linear system per harmonic. Two limits fix the discretisation:
- C14 = 0 and transverse U_0: exactly `depth_comparison.chain_profile` (to rounding error);
- n → ∞ and q·d → 0: the decaying modes of the anisotropic continuum.

Input. 5b constants of the same force field (``stiffness_GPa`` in a 5b summary made with
``full_stiffness: true``), and the interface layer's 2c displacement with **all three
components**. The chain uses only how the in-plane power is spread over the harmonics. This
model uses the complex in-plane and vertical amplitudes too, so more of its input is measured.
Nothing is fitted to layers 1 … n − 1.

Sign of C14. It flips when the crystal is rotated by 180° about z, so it must come from the
structure and never be chosen by the better fit. Convention: `relax.elastic.bulk_cell` with
stacking orientation 0, i.e. x along a1 (a two-fold axis), z up. `block_frame` gives each
block's rotation and orientation relative to that.

Not included: different constants near the surfaces or the interface, nonlinear elasticity,
the boundary's core (its displacements are the input), and the displacement between the two
atoms of a bilayer. 2c follows sublayer 1, the lower atom: the one next to the interface in
the top block, the one 0.5 Å further away in the bottom block. This explains most of the
difference between the two blocks' measured w: matching atoms (sublayer 1 in one block, 2 in
the other) cut the difference in w1 from 4.7 to 0.3 % at 5° and from 1.4 to 0.09 % at 3°
(relaxed 6+6 test cells, from low moiré harmonics).

The constants are the force field's, not experimental ones. REBO overestimates C14 about 2.5×
(see configs/forcefields/rebo_diamond.yaml), so agreement with REBO-relaxed structures tests
the elastic model, not the depth profile of real diamond.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from wse2_4dstem.relax.elastic import GPA_PER_EV_PER_A3

if TYPE_CHECKING:
    from wse2_4dstem.groundtruth.fields import GroundTruthMaps

BlockName = Literal["bottom", "top"]

_VOIGT = np.array([[0, 5, 4], [5, 1, 3], [4, 3, 2]])     # (i, j) → Voigt index


@dataclass(frozen=True)
class TrigonalStiffness:
    """The six independent constants (GPa) of class 3̄m in the 5b frame (x ∥ a1, a two-fold
    axis; z ∥ [111]). Voigt relations: C12 = C11 − 2·C66, C22 = C11, C23 = C13, C55 = C44,
    C24 = −C14, C56 = C14. Hexagonal crystals (graphite, 2H WSe₂) have C14 = 0."""
    c11: float
    c13: float
    c14: float
    c33: float
    c44: float
    c66: float

    @property
    def c12(self) -> float:
        """C11 − 2·C66."""
        return self.c11 - 2 * self.c66

    @classmethod
    def from_summary(cls, elastic: dict[str, Any]) -> "TrigonalStiffness":
        """From a 5b ``summary.json``. Raises with a hint to rerun 5b with
        ``full_stiffness: true`` if ``stiffness_GPa`` is missing or null, and if the constants
        are not mechanically stable (C33, C44, C66 > 0, C44·C66 > C14²,
        (C11 − C66)·C33 > C13²)."""
        constants = elastic.get("stiffness_GPa")
        if not constants:
            raise ValueError("the 5b run has no stiffness_GPa (C11 … C66): rerun scripts/05b_elastic_constants.py "
                             "with full_stiffness: true, e.g. elastic/diamond_full.yaml")
        c = cls(**{name: float(value) for name, value in constants.items()})
        if not (min(c.c33, c.c44, c.c66) > 0 and c.c44 * c.c66 > c.c14 ** 2
                and (c.c11 - c.c66) * c.c33 > c.c13 ** 2):
            raise ValueError(f"the stiffness is not mechanically stable: {asdict(c)}")
        return c


def stiffness_tensor(stiffness: TrigonalStiffness, azimuth_deg: float = 0.0,
                     orientation: Literal[0, 180] = 0) -> np.ndarray:
    """(3, 3, 3, 3) C_ijkl (GPa) in the lab frame, for a crystal rotated by
    ``azimuth_deg + orientation`` about z from the 5b frame. Orientation 180 flips the sign of
    C14."""
    s = stiffness
    voigt = np.array([
        [s.c11, s.c12, s.c13, s.c14, 0.0, 0.0],
        [s.c12, s.c11, s.c13, -s.c14, 0.0, 0.0],
        [s.c13, s.c13, s.c33, 0.0, 0.0, 0.0],
        [s.c14, -s.c14, 0.0, s.c44, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, s.c44, s.c14],
        [0.0, 0.0, 0.0, 0.0, s.c14, s.c66],
    ])
    tensor = voigt[_VOIGT[:, :, None, None], _VOIGT[None, None, :, :]]
    angle = np.radians(azimuth_deg + orientation)
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0],
                         [0.0, 0.0, 1.0]])
    return np.einsum("ai,bj,ck,dl,ijkl->abcd", rotation, rotation, rotation, rotation, tensor, optimize=True)


def block_frame(structure_info: dict[str, Any], block: BlockName) -> tuple[float, Literal[0, 180]]:
    """(azimuth in degrees, stacking orientation) of a block, as `twisted.stack_layers` builds
    it: bottom = (0, 0); top = (θ_actual, 0 if ``interface`` is parallel, else 180).

    Raises for a material whose stacking period isn't all orientation 0 (2H: 0 and 180). Such a
    block has no single orientation, and for 2H its C14 is 0 by symmetry anyway."""
    from wse2_4dstem.materials import load_material

    if block not in ("bottom", "top"):
        raise ValueError(f"block must be 'bottom' or 'top', got {block!r}")
    interface = structure_info["interface"]
    if interface not in ("parallel", "antiparallel"):
        raise ValueError(f"interface must be 'parallel' or 'antiparallel', got {interface!r}")
    material = load_material(str(structure_info["material"]))
    if any(step.orientation != 0 for step in material.stacking_period()):
        raise ValueError(f"material '{material.name}' stacks layers of different orientations, "
                         f"so its blocks have no single frame for C14")
    if block == "bottom":
        return 0.0, 0
    return float(structure_info["theta_actual"]), 0 if interface == "parallel" else 180


def block_tensor(stiffness: TrigonalStiffness, structure_info: dict[str, Any],
                 block: BlockName, tol: float = 1e-3) -> np.ndarray:
    """`stiffness_tensor` of a block in the lab frame, also for hexagonal materials (task 5e).

    |C14| < `tol`·C44 (graphite, 2H WSe₂): C14 is set to 0. The tensor is then the same for any
    rotation about z, so it needs no `block_frame`, which raises for 2H. Otherwise
    ``stiffness_tensor(stiffness, *block_frame(structure_info, block))``, so a 2H material with
    a real C14 still raises."""
    if abs(stiffness.c14) < tol * stiffness.c44:
        return stiffness_tensor(replace(stiffness, c14=0.0))
    return stiffness_tensor(stiffness, *block_frame(structure_info, block))


def slab_displacements(tensor: np.ndarray, g_rad_per_A: np.ndarray, u0: np.ndarray, d_A: float,
                       n_layers: int, block: BlockName, bending_eV: float = 0.0) -> np.ndarray:
    """(n_layers, 3) complex U_j of one harmonic, for a clamped interface layer (U_0 = `u0`,
    3 complex components, Å) and a free outer surface (see the module docstring).

    `g_rad_per_A` is the 2-component moiré wavevector with 2π; `block` sets s (the direction of
    z away from the interface). n_layers = 1 returns `u0`.

    `bending_eV` (task 5f): bending rigidity D of each layer, which adds ½·D·q⁴·|z_j|² per area,
    i.e. D·q⁴/d to Q_zz (D in eV → GPa·Å³ with `elastic.GPA_PER_EV_PER_A3`). 0 leaves the
    result exactly as before. For layers too stiff to stretch (C13 = C14 = 0), z alone is then
    a chain with X = [C44·(q·d)² + D·q⁴·d]/C33. Raises for D < 0."""
    if bending_eV < 0:
        raise ValueError(f"the bending rigidity must be ≥ 0, got {bending_eV} eV")
    if n_layers < 1:
        raise ValueError(f"need at least one layer, got {n_layers}")
    if block not in ("bottom", "top"):
        raise ValueError(f"block must be 'bottom' or 'top', got {block!r}")
    g = np.asarray(g_rad_per_A, dtype=float)
    q = float(np.linalg.norm(g))
    if not q > 0:
        raise ValueError("the wavevector must not be zero (a uniform shift does not decay)")
    u0 = np.asarray(u0, dtype=complex)
    if n_layers == 1:
        return u0[None, :].copy()

    normal = np.array([g[0] / q, g[1] / q, 0.0])
    in_plane = q ** 2 * np.einsum("j,ijkl,l->ik", normal, tensor, normal)        # Q
    in_plane[2, 2] += bending_eV * GPA_PER_EV_PER_A3 * q ** 4 / d_A
    coupling = q * np.einsum("j,ijk->ik", normal, tensor[:, :, :, 2])            # R
    out_of_plane = tensor[:, 2, :, 2]                                            # T

    sign = 1.0 if block == "top" else -1.0
    difference = np.hstack([-np.eye(3), np.eye(3)]) / (sign * d_A)               # D = difference · (U_j, U_{j+1})
    mean = np.hstack([np.eye(3), np.eye(3)]) / 2                                 # M
    cross = (1j * mean).conj().T @ coupling @ difference
    bond = difference.T @ out_of_plane @ difference + cross + cross.conj().T     # E_bond = ½·d·(…)†·bond·(…)

    matrix = np.zeros((3 * n_layers, 3 * n_layers), dtype=complex)               # E = ½·d·U†·matrix·U
    for j in range(n_layers):
        matrix[3 * j:3 * j + 3, 3 * j:3 * j + 3] += in_plane
    for j in range(n_layers - 1):
        matrix[3 * j:3 * j + 6, 3 * j:3 * j + 6] += bond
    inner = np.linalg.solve(matrix[3:, 3:], -matrix[3:, :3] @ u0)
    return np.vstack([u0, inner.reshape(-1, 3)])


def _sample_displacement(maps: "GroundTruthMaps", layer: int, samples: int) -> np.ndarray:
    """(samples, samples, 3) 2c displacement of one layer on the fractional grid of
    `depth_comparison._layer_field` (index [i, j] ↔ ((i + ½)/s, (j + ½)/s)), z included."""
    from scipy.interpolate import RegularGridInterpolator

    available = list(maps.meta["layers"])
    if layer not in available:
        raise ValueError(f"2c maps have no layer {layer} (layers: {available})")
    values = np.asarray(maps.fields["displacement"][available.index(layer)], dtype=float)
    if np.isnan(values).any():
        raise ValueError(f"2c displacement of layer {layer} contains NaN")
    steps = (np.arange(samples) + 0.5) / samples
    points = np.stack(np.meshgrid(steps, steps, indexing="ij"), axis=-1) @ np.asarray(maps.meta["cell_xy_A"], float)
    interpolator = RegularGridInterpolator((maps.y, maps.x), np.moveaxis(values, 0, -1),
                                           bounds_error=False, fill_value=None)
    return interpolator(points[..., ::-1])                                       # fields are [y, x]


def interface_harmonics(maps: "GroundTruthMaps", layer: int, samples: int, min_share: float = 1e-6,
                        power: Literal["in_plane", "all"] = "in_plane") -> tuple[np.ndarray, np.ndarray]:
    """((M, 2) G in rad/Å, (M, 3) complex amplitudes in Å) of one layer's 2c displacement.

    Same fractional grid, G convention and dropping rule as `depth_comparison.field_spectrum`
    (harmonics whose share of the **in-plane** power is below `min_share` are dropped), but it
    keeps the complex x, y and z amplitudes: u(r) = Σ_G U_G·e^{iG·r}, r from the cell origin.
    Both G and −G are returned (U_−G = U_G*), so sums over them are real. Left out: the mean
    (G = 0, a uniform shift) and, for an even `samples`, the Nyquist harmonics, which have no
    −G partner. Raises on NaN.

    `power` (task 5e): which power `min_share` is a share of: "in_plane" (x and y, as above) or
    "all" (x, y and z), which keeps harmonics that are mostly vertical."""
    if power not in ("in_plane", "all"):
        raise ValueError(f"power must be 'in_plane' or 'all', got {power!r}")
    components = 2 if power == "in_plane" else 3
    field = _sample_displacement(maps, layer, samples)
    coefficients = np.fft.fft2(field, axes=(0, 1)) / samples ** 2
    total = (np.abs(coefficients[..., :components]) ** 2).sum(axis=-1)
    total[0, 0] = 0.0
    share = total / total.sum()

    m = np.rint(np.fft.fftfreq(samples, d=1.0 / samples)).astype(int)
    m1, m2 = np.meshgrid(m, m, indexing="ij")
    phase = np.exp(-1j * np.pi * (m1 + m2) / samples)                            # grid points sit at (i + ½)/s
    nyquist = (2 * np.abs(m1) == samples) | (2 * np.abs(m2) == samples)
    keep = (share > min_share) & ~nyquist
    reciprocal = 2 * np.pi * np.linalg.inv(np.asarray(maps.meta["cell_xy_A"], float)).T   # rows b1, b2
    g = np.stack([m1, m2], axis=-1) @ reciprocal
    return g[keep], (coefficients * phase[..., None])[keep]


def predicted_profile(stiffness: TrigonalStiffness, g_rad_per_A: np.ndarray, u0: np.ndarray,
                      d_A: float, n_layers: int, azimuth_deg: float, orientation: Literal[0, 180],
                      block: BlockName) -> np.ndarray:
    """(n_layers,) predicted w_j = Re Σ_G U_0∥*·U_j∥ / Σ_G |U_0∥|², where ∥ means x and y only:
    the same in-plane projection as the measured w (`depth_weights_from_groundtruth`), so
    the two can be compared directly. w_0 = 1."""
    tensor = stiffness_tensor(stiffness, azimuth_deg, orientation)
    u0 = np.asarray(u0, dtype=complex)
    projected = np.zeros(n_layers)
    for g, amplitude in zip(np.asarray(g_rad_per_A, dtype=float), u0):
        u = slab_displacements(tensor, g, amplitude, d_A, n_layers, block)
        projected += (u[:, :2] @ amplitude[:2].conj()).real
    return projected / float((np.abs(u0[:, :2]) ** 2).sum())
