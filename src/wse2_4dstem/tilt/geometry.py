"""Beam/tilt geometry.

A specimen tilted by θ about x (or a beam tilted by θ, same physics) samples the relrod of
an in-plane reflection g at

    s_z = g_y · tan θ + s_z0,     s_z0 = |g|² / (2·k0)   (Ewald-sphere curvature)

The BSc code used sin θ; the difference is 1/cos θ (0.5 % at 6°, 3.5 % at 15°), which
matters for the larger tilts WSe₂ needs.

Why tan: for a specimen tilted by θ, the reciprocal-lattice point g sits at
(g_y·cos θ, g_y·sin θ) in the beam frame and its relrod runs along the tilted surface normal,
so the flat Ewald plane cuts the relrod a distance g_y·tan θ from the lattice point. abTEM's
sheared beam tilt samples the same value: the sideways shift Δz·tan θ per slice gives each
beam a phase 2π·g_y·Δz·tan θ between layers.
"""
from __future__ import annotations

import numpy as np


def wavelength_A(energy_eV: float) -> float:
    """Relativistic electron wavelength (Å): 12.2643 / sqrt(E·(1 + 0.978476e-6·E))."""
    energy = float(energy_eV)
    return 12.2643 / np.sqrt(energy * (1.0 + 0.978476e-6 * energy))


def k0_from_energy(energy_eV: float) -> float:
    """k0 = 1/λ (1/Å). Ported from the BSc ``pristine_thickness.k0_from_energy``."""
    return 1.0 / wavelength_A(energy_eV)


def ewald_offset(g_mag: float | np.ndarray, energy_eV: float) -> float | np.ndarray:
    """s_z0 = |g|² / (2·k0)."""
    return np.asarray(g_mag) ** 2 / (2.0 * k0_from_energy(energy_eV))


def excitation_error(
    g_y: float | np.ndarray,
    g_mag: float | np.ndarray,
    tilt_rad: float | np.ndarray,
    energy_eV: float,
) -> np.ndarray:
    """s_z = g_y·tan θ + s_z0 (tilt about x)."""
    return np.asarray(g_y) * np.tan(np.asarray(tilt_rad)) + ewald_offset(g_mag, energy_eV)


def tilt_mrad_from_deg(theta_deg: float | np.ndarray) -> np.ndarray:
    return np.radians(np.asarray(theta_deg, dtype=float)) * 1000.0


def bragg_tilt_deg(g_y: float, g_mag: float, energy_eV: float) -> float:
    """Tilt at which s_z = 0 for this reflection (the exact Bragg condition)."""
    return float(np.degrees(np.arctan(-ewald_offset(g_mag, energy_eV) / g_y)))
