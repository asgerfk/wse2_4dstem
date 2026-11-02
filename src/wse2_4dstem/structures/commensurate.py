"""Commensurate supercells for two hexagonal layers twisted by θ.

Construction of Lopes dos Santos, Peres & Castro Neto, PRB 86, 155449 (2012): for coprime
integers (m, r),

    cos θ = (3m² + 3mr + r²/2) / (3m² + 3mr + r²)

and, when gcd(r, 3) = 1, the smallest periodic cell contains N = 3m² + 3mr + r² lattice sites
per layer (N/3 when gcd(r, 3) = 3). r = 1 gives the densest set of small angles, e.g.
m = 33 → 0.987°, m = 7 → 4.41°, m = 6 → 5.09°.

The same cell also works for θ + 180° (antiparallel stacking): the triangular Bravais lattice
is 6-fold symmetric, so only the basis (metal/chalcogen positions) distinguishes the two.

Derivation of the cell used here, in the 60° basis a1, a2 (see structures.layers):
the vectors v = m·a1 + (m+r)·a2 and w = (m+r)·a1 + m·a2 have equal length and enclose exactly
θ, so rotating by θ maps w onto v — both layers share v. The superlattice is hexagonal, so the
second vector is v rotated by 60°, which in this basis is −(m+r)·a1 + (2m+r)·a2.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CommensurateCell:
    m: int
    r: int
    theta_deg: float
    n_sites_per_layer: int
    supercell: np.ndarray        # 2×2 int matrix: superlattice vectors in units of (a1, a2) of the unrotated layer


def commensurate_angle_deg(m: int, r: int = 1) -> float:
    """Twist angle for indices (m, r), from the formula above."""
    if m < 1 or r < 1:
        raise ValueError(f"need m ≥ 1 and r ≥ 1, got m={m}, r={r}")
    denominator = 3 * m * m + 3 * m * r + r * r
    cos_theta = (3 * m * m + 3 * m * r + 0.5 * r * r) / denominator
    return math.degrees(math.acos(min(1.0, max(-1.0, cos_theta))))


def n_sites_per_layer(m: int, r: int = 1) -> int:
    """Lattice sites per layer in the smallest commensurate cell."""
    total = 3 * m * m + 3 * m * r + r * r
    return total // 3 if math.gcd(r, 3) == 3 else total


def supercell_matrix(m: int, r: int = 1) -> np.ndarray:
    """Integer 2×2 matrix of the superlattice vectors in the 60° basis (rows = t1, t2)."""
    return np.array([[m, m + r], [-(m + r), 2 * m + r]], dtype=int)


def _cell(m: int, r: int) -> CommensurateCell:
    return CommensurateCell(
        m=m, r=r,
        theta_deg=commensurate_angle_deg(m, r),
        n_sites_per_layer=n_sites_per_layer(m, r),
        supercell=supercell_matrix(m, r),
    )


def _max_m(theta_min_deg: float, r: int) -> int:
    """Largest m worth trying: θ ≈ r/(√3·m) for small angles, so m ≈ r/(√3·θ)."""
    theta = math.radians(max(theta_min_deg, 1e-3))
    return max(2, int(2.0 * r / (math.sqrt(3) * theta)) + 2)


def list_commensurate(theta_min_deg: float, theta_max_deg: float,
                      r_values: tuple[int, ...] = (1,)) -> list[CommensurateCell]:
    """All cells with θ in [theta_min, theta_max], sorted by θ."""
    cells = []
    for r in r_values:
        for m in range(1, _max_m(theta_min_deg, r) + 1):
            if math.gcd(m, r) != 1:            # not coprime → duplicate of a smaller (m, r)
                continue
            cell = _cell(m, r)
            if theta_min_deg - 1e-9 <= cell.theta_deg <= theta_max_deg + 1e-9:
                cells.append(cell)
    return sorted(cells, key=lambda c: c.theta_deg)


def nearest_commensurate(theta_deg: float, r: int = 1) -> CommensurateCell:
    """Cell whose θ is closest to `theta_deg` (the builder reports the difference)."""
    if theta_deg <= 0:
        raise ValueError(f"twist angle must be > 0, got {theta_deg}")
    candidates = [_cell(m, r) for m in range(1, _max_m(theta_deg, r) + 1) if math.gcd(m, r) == 1]
    if not candidates:
        raise ValueError(f"no commensurate cell found near {theta_deg}° for r={r}")
    return min(candidates, key=lambda c: abs(c.theta_deg - theta_deg))


def moire_period_A(theta_deg: float, a: float) -> float:
    """Moiré period a / (2·sin(θ/2)) — handy for choosing scan sizes."""
    return a / (2.0 * math.sin(math.radians(theta_deg) / 2.0))
