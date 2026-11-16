"""Potentials with frozen phonons and per-atomic-plane slicing.

WSe₂ layers are three atomic planes (Se–W–Se) spread over ~3.3 Å. With one slice per layer
(fine for flat hBN) the planes are projected together, which is wrong once the beam is tilted
(the planes should be offset sideways by Δz·tan θ). ``slicing: atomic_planes`` puts every
plane in its own slice, via the tuple form of ``abtem.Potential(slice_thickness=...)``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from ase import Atoms

from wse2_4dstem.materials import Material

if TYPE_CHECKING:
    import abtem


@dataclass
class PotentialConfig:
    sampling_A: float = 0.05
    slicing: str | float = "atomic_planes"   # "atomic_planes" or a uniform slice thickness in Å
    n_frozen_phonons: int = 8                # 1 → static potential
    parametrization: str = "lobato"
    projection: str = "infinite"
    seed: int = 0


def atomic_planes(atoms: Atoms, merge_tol_A: float = 0.3) -> np.ndarray:
    """z of each atomic plane (atoms within `merge_tol_A` count as one plane)."""
    z_sorted = np.sort(atoms.get_positions()[:, 2])
    planes = [[z_sorted[0]]]
    for z in z_sorted[1:]:
        if z - planes[-1][-1] <= merge_tol_A:
            planes[-1].append(z)
        else:
            planes.append([z])
    return np.array([np.mean(plane) for plane in planes])


def atomic_plane_slices(atoms: Atoms, *, merge_tol_A: float = 0.3,
                        margin_A: float = 0.5) -> tuple[float, ...]:
    """Slice thicknesses with each atomic plane near the START of its own slice.

    abTEM applies a slice's potential at the slice entrance and then propagates through the
    whole slice, so an atom's effective height is the slice's lower boundary. Each boundary
    sits `margin_A` below its plane's lowest atom. The same margin for every plane shifts the
    whole specimen uniformly, so the plane-to-plane distances — which are what matter — stay
    exact, and frozen-phonon displacements (σ ≈ 0.07 Å, computed after slicing) cannot push
    atoms into the slice below. The first slice is the vacuum below the specimen and the last
    one ends at the cell top, so the thicknesses sum to the cell height.

    History: boundaries halfway between planes (until 2026-11-16) moved each plane to the
    midpoint below it, ~3 % off in multilayer Bragg intensities; boundaries 1e-4 Å below the
    planes were exact without frozen phonons but up to 5.5 % off with them.
    Planes closer than `merge_tol_A` share a slice (relaxed/rippled structures).
    """
    cell_height = float(atoms.cell[2, 2])
    if cell_height <= 0:
        raise ValueError("atoms must have a finite cell height along z")

    z_sorted = np.sort(atoms.get_positions()[:, 2])
    starts = z_sorted[np.concatenate([[True], np.diff(z_sorted) > merge_tol_A])]   # lowest atom of each plane
    gaps = np.diff(starts)
    if len(gaps) and gaps.min() <= margin_A + merge_tol_A:
        raise ValueError(f"atomic planes {gaps.min():.2f} Å apart are too close for a {margin_A} Å margin")
    boundaries = np.concatenate([[0.0], starts - margin_A, [cell_height]])
    thicknesses = np.diff(boundaries)
    if np.any(thicknesses <= 0):
        raise ValueError(
            "atomic planes are outside the cell or unsorted; wrap the structure before slicing"
        )
    return tuple(float(value) for value in thicknesses)


def build_potential(atoms: Atoms, cfg: PotentialConfig, material: Material,
                    extra_sigmas: dict[str, float] | None = None) -> "abtem.Potential":
    """abtem.Potential on `atoms`, wrapped in FrozenPhonons (sigmas from ``material.dw_sigmas_A``,
    plus `extra_sigmas` for other elements, e.g. a membrane) when ``n_frozen_phonons > 1``."""
    import abtem

    if cfg.slicing == "atomic_planes":
        slice_thickness: tuple[float, ...] | float = atomic_plane_slices(atoms)
    else:
        slice_thickness = float(cfg.slicing)

    ensemble: Atoms | abtem.FrozenPhonons = atoms
    if cfg.n_frozen_phonons > 1:
        ensemble = abtem.FrozenPhonons(
            atoms,
            num_configs=int(cfg.n_frozen_phonons),
            sigmas={**material.sigmas(), **(extra_sigmas or {})},
            seed=int(cfg.seed),
            ensemble_mean=True,
        )

    return abtem.Potential(
        ensemble,
        sampling=cfg.sampling_A,
        slice_thickness=slice_thickness,
        parametrization=cfg.parametrization,
        projection=cfg.projection,
    )
