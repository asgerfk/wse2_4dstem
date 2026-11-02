"""Bragg-spot bookkeeping for hexagonal lattices (any lattice constant).

Ported from the BSc ``common.py`` (``bragg_g_vectors_hbn``, ``integrate_bragg``, families),
generalised from hBN (a = 2.504 Å) to any hexagonal a. Index convention unchanged: 60° basis,
reciprocal metric h² − hk + k².
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from wse2_4dstem.structures.layers import lattice_vectors

if TYPE_CHECKING:
    from abtem.measurements import DiffractionPatterns

Index = tuple[int, int]

# Same family definitions as the BSc code (one ring per family).
FAMILIES: dict[str, list[Index]] = {
    "{1,0}": [(1, 0), (0, 1), (1, 1), (-1, 0), (0, -1), (-1, -1)],
    "{1,1}": [(1, -1), (-1, 1), (2, 1), (-2, -1), (1, 2), (-1, -2)],
    "{2,0}": [(2, 0), (0, 2), (2, 2), (-2, 0), (0, -2), (-2, -2)],
}

ALL_INDICES: tuple[Index, ...] = tuple(
    index for members in FAMILIES.values() for index in members
)


def reciprocal_vectors(a: float) -> np.ndarray:
    """Rows b1, b2 with bi·aj = δij (1/Å, no 2π — the abTEM convention).

    With A = column_stack([a1, a2]), the ROWS of inv(A) are b1 and b2. The BSc code had an
    extra transpose here at one point, which sent every aperture to the wrong spot.
    """
    basis = lattice_vectors(a)                       # rows a1, a2
    return np.linalg.inv(np.column_stack([basis[0], basis[1]]))


def hexagonal_g_vectors(a: float, indices: list[Index] | None = None) -> dict[Index, np.ndarray]:
    """In-plane reciprocal vectors (1/Å, no 2π) for the 60° basis."""
    b = reciprocal_vectors(a)
    chosen = ALL_INDICES if indices is None else indices
    return {tuple(index): index[0] * b[0] + index[1] * b[1] for index in chosen}


def family_of(index: Index) -> str | None:
    for name, members in FAMILIES.items():
        if tuple(index) in members:
            return name
    return None


def family_style(index: Index | str) -> dict[str, str]:
    """Colour/marker per Bragg family, as in the BSc figures."""
    styles = {
        "{1,0}": {"color": "tab:blue", "marker": "o"},
        "{1,1}": {"color": "tab:orange", "marker": "s"},
        "{2,0}": {"color": "tab:green", "marker": "^"},
    }
    key = index if isinstance(index, str) else family_of(index)
    return styles.get(key, {"color": "0.35", "marker": "x"})


def _q_grids(patterns: "DiffractionPatterns") -> tuple[np.ndarray, np.ndarray]:
    """Meshgrid of the pattern's reciprocal coordinates (1/Å), straight from abTEM."""
    qx, qy = (np.asarray(axis) for axis in patterns.coordinates)
    array = np.asarray(patterns.array)
    if array.shape[-2:] != (len(qx), len(qy)):
        raise ValueError(
            f"diffraction coordinates ({len(qx)}, {len(qy)}) do not match array shape "
            f"{array.shape[-2:]}; the abTEM layout has changed"
        )
    return np.meshgrid(qx, qy, indexing="ij")


def integrate_bragg(
    patterns: "DiffractionPatterns",
    g_vectors: dict[Index, np.ndarray],
    aperture_radius: float = 0.05,
) -> dict[Index, float]:
    """Sum intensity inside a disk (radius in 1/Å) around each spot, using the abTEM-provided
    q-grid (``patterns.coordinates``), as in the BSc code.

    Default radius is half the BSc 0.10 1/Å: WSe₂'s {1,0} ring is at 0.35 1/Å, and twisted
    samples later need apertures small enough to separate the two layers' spots.
    """
    array = np.asarray(patterns.array)
    if array.ndim != 2:
        raise ValueError(f"integrate_bragg expects one 2D pattern, got shape {array.shape}")

    qx, qy = _q_grids(patterns)
    squared = aperture_radius ** 2
    return {
        index: float(array[(qx - g[0]) ** 2 + (qy - g[1]) ** 2 < squared].sum())
        for index, g in g_vectors.items()
    }


def family_means(bragg: dict[Index, float],
                 families: dict[str, list[Index]] | None = None) -> dict[str, float]:
    families = families or FAMILIES
    return {
        name: float(np.mean([bragg[member] for member in members if member in bragg]))
        for name, members in families.items()
        if any(member in bragg for member in members)
    }


def check_spot_positions(
    patterns: "DiffractionPatterns",
    g_vectors: dict[Index, np.ndarray],
    aperture_radius: float,
) -> dict[Index, float]:
    """Drift of each spot's intensity maximum from its expected position (1/Å).

    Port of the BSc sanity check: under beam tilt abTEM returns patterns in the sample frame,
    so spots should not move; raise if any drift exceeds the aperture radius.
    """
    array = np.asarray(patterns.array)
    qx, qy = _q_grids(patterns)

    drifts: dict[Index, float] = {}
    for index, g in g_vectors.items():
        window = (qx - g[0]) ** 2 + (qy - g[1]) ** 2 < (3 * aperture_radius) ** 2
        if not window.any():
            raise RuntimeError(f"no pixels near g{index}; check the pattern's angular range")
        peak = np.unravel_index(np.argmax(np.where(window, array, -np.inf)), array.shape)
        drifts[index] = float(np.hypot(qx[peak] - g[0], qy[peak] - g[1]))

    worst = max(drifts.values())
    if worst > aperture_radius:
        culprit = max(drifts, key=drifts.get)
        raise RuntimeError(
            f"spot {culprit} drifted {worst:.3f} 1/Å from its expected position — more than the "
            f"aperture radius ({aperture_radius} 1/Å). Fixed-aperture integration would miss it; "
            f"re-centre the pattern or shift the apertures by k_in,perp."
        )
    return drifts
