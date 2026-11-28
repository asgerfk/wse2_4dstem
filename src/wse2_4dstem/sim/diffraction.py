"""Plane-wave (SAED-like) diffraction, including specimen tilt.

Port of the BSc ``common.simulate_diffraction``, with the tilt implementation made explicit
because it turned out to matter (measured here, monolayer WSe₂, 80–300 kV):

``tilt_mode="shear_atoms"`` (default)
    Shear the structure — every atomic plane is displaced by (z − z₀)·tan θ — and run an
    untilted multislice. This is the same physics as a tilted beam in the specimen frame
    (both give a relrod sampled at s_z = g_y·tan θ), but the shear is applied to the atoms,
    so nothing depends on how the cell is sliced. Bragg intensities are unchanged from
    0.4 Å down to 0.05 Å slices.

``tilt_mode="beam"``
    abTEM's own tilt, applied to the Fresnel propagator. Convenient, but the potential inside
    each slice is still projected along z, so a thick slice smears the scattering sideways by
    up to Δz·tan θ. Measured at 12°: the monolayer {0,2} intensity ratio varies between 0.04
    and 1.09 depending only on the slicing (and even on how much vacuum the cell has, because
    that changes the first/last slice). Only use it with thin uniform slices, and never with
    ``slicing: atomic_planes``, whose vacuum-filled end slices are thick.

Both modes share the approximation that a shear is not a rotation: path lengths through the
specimen are short by 1/cos θ − 1 (0.5 % at 6°, 3.5 % at 15°).
``scripts/03b_tilt_rotated_check.py`` compares against a physically rotated flake.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from ase import Atoms

from wse2_4dstem.materials import Material
from wse2_4dstem.sim.potential import PotentialConfig, build_potential

if TYPE_CHECKING:
    from abtem.measurements import DiffractionPatterns

TiltMode = str   # "shear_atoms" | "beam"


def shear_atoms(atoms: Atoms, tilt_deg: float, axis: str = "x", z_pivot_A: float | None = None) -> Atoms:
    """Displace every atom by (z − z₀)·tan θ along the axis perpendicular to the tilt axis.

    For a tilt about x the displacement is along y, so a reflection g picks up the phase
    2π·g_y·Δz·tan θ between planes — exactly the relrod sampling of a tilted specimen.
    The in-plane lattice of each plane is unchanged, so the cell stays periodic and the
    Bragg spots stay exactly on their reciprocal-lattice positions. z₀ = `z_pivot_A`, or the
    mean height of the atoms if None.
    """
    if axis != "x":
        raise NotImplementedError("only tilt about x is implemented (s_z = g_y·tan θ)")
    return shear_atoms_along(atoms, tilt_deg, (0.0, 1.0), z_pivot_A)


def shear_atoms_along(atoms: Atoms, tilt_deg: float, direction_xy, z_pivot_A: float | None = None) -> Atoms:
    """`shear_atoms` with the displacement along any in-plane unit direction (normalised here),
    i.e. a tilt about the in-plane axis perpendicular to it; wrapped into the cell, which stays
    periodic because each plane only translates."""
    direction = np.asarray(direction_xy, float)
    norm = float(np.linalg.norm(direction))
    if direction.shape != (2,) or norm == 0:
        raise ValueError(f"direction_xy must be a non-zero 2-vector, got {direction_xy!r}")
    sheared = atoms.copy()
    positions = sheared.get_positions()
    z0 = positions[:, 2].mean() if z_pivot_A is None else float(z_pivot_A)
    offset = (positions[:, 2] - z0) * np.tan(np.radians(float(tilt_deg)))
    positions[:, :2] += offset[:, None] * (direction / norm)
    sheared.set_positions(positions)
    sheared.wrap()
    return sheared


def simulate_diffraction(
    atoms: Atoms,
    material: Material,
    potential: PotentialConfig,
    *,
    energy_eV: float,
    tilt_deg: float = 0.0,
    tilt_mode: TiltMode = "shear_atoms",
    max_angle_mrad: float = 120.0,
    block_direct: bool = False,
) -> "DiffractionPatterns":
    """Frozen-phonon multislice with a tilted specimen; returns the averaged pattern, computed.

    Keeps the BSc detail: ``FrozenPhonons(ensemble_mean=True)`` does not average raw
    DiffractionPatterns, so the ensemble axis is averaged explicitly with ``.mean(0)``.
    """
    import abtem

    if tilt_mode == "shear_atoms":
        atoms = shear_atoms(atoms, tilt_deg)
        beam_tilt_mrad = (0.0, 0.0)
    elif tilt_mode == "beam":
        beam_tilt_mrad = (0.0, float(np.radians(tilt_deg) * 1000.0))
    else:
        raise ValueError(f"unknown tilt_mode {tilt_mode!r} (use 'shear_atoms' or 'beam')")

    array_potential = build_potential(atoms, potential, material)
    wave = abtem.PlaneWave(energy=float(energy_eV), tilt=beam_tilt_mrad)

    patterns = wave.multislice(array_potential).diffraction_patterns(
        max_angle=float(max_angle_mrad), block_direct=block_direct
    )
    while len(patterns.shape) > 2:                       # frozen-phonon (and any other) ensemble axes
        patterns = patterns.mean(0)
    return patterns.compute().to_cpu()       # CuPy → NumPy on GPU runs; no-op on the CPU
