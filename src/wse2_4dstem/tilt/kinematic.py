"""Structure-aware kinematic diffraction vs tilt.

Why not the BSc sinc² model: hBN layers are flat and B/N scatter similarly, so a stack is
well described as N identical sheets of equal weight. WSe₂ is not:
- Se sits ±1.67 Å above and below the W plane, so a single layer's own scattering already
  changes along the relrod;
- neighbouring 2H layers are rotated 180°, which gives them different in-plane phases, so
  reflections do not all add up the same way: {1,1}-type spots are fully constructive while
  {1,0}-type spots are not (checked numerically; the layer-parity part of this is only a
  ~0.03 % wobble for WSe₂, so do not rely on it);
- each reflection sits a different distance off the Bragg condition through Ewald curvature
  (s_z0 = |g|²/2k₀ ∝ |g|²), so higher-order spots lose intensity faster as the stack grows.
  That is what makes intensity *ratios* depend on layer count: I{1,0}/I{1,1} runs from 0.68
  at 1 layer to 1.10 at 8 layers (80 kV, zero tilt).
Summing over the real atom positions captures all of this automatically:

    I(g, θ) ∝ | Σ_j f_j(|q|) · exp(−2π²σ_j²|q|²) · exp(2πi q·r_j) |²,   q = g + s_z(θ)·ẑ

with f_j from abTEM's Lobato parametrization (the same atomic scattering as the multislice),
``LobatoParametrization().scattering_factor(symbol)`` → f(k²), k² in 1/Å².
"""
from __future__ import annotations

import numpy as np
from ase import Atoms

from wse2_4dstem.materials import load_material
from wse2_4dstem.structures.stacks import build_2h_stack
from wse2_4dstem.tilt.bragg import Index
from wse2_4dstem.tilt.geometry import excitation_error


def scattering_factors(symbols: list[str], k2: np.ndarray) -> dict[str, np.ndarray]:
    """f(k²) per element from abTEM's Lobato parametrization."""
    from abtem.parametrizations import LobatoParametrization

    parametrization = LobatoParametrization()
    return {symbol: np.asarray(parametrization.scattering_factor(symbol)(np.asarray(k2)))
            for symbol in sorted(set(symbols))}


def structure_factor(atoms: Atoms, q: np.ndarray,
                     dw_sigmas_A: dict[str, float] | None = None) -> np.ndarray:
    """Complex structure factor of the whole cell at 3D scattering vectors q (…, 3), in 1/Å."""
    q = np.atleast_2d(np.asarray(q, dtype=float))
    k2 = (q ** 2).sum(axis=-1)

    positions = atoms.get_positions()
    symbols = atoms.get_chemical_symbols()
    factors = scattering_factors(symbols, k2)

    total = np.zeros(len(q), dtype=complex)
    for symbol, factor in factors.items():
        mask = np.array([s == symbol for s in symbols])
        amplitude = factor
        if dw_sigmas_A and symbol in dw_sigmas_A and dw_sigmas_A[symbol]:
            amplitude = amplitude * np.exp(-2 * np.pi ** 2 * float(dw_sigmas_A[symbol]) ** 2 * k2)
        phases = np.exp(2j * np.pi * (positions[mask] @ q.T))      # (atoms, q)
        total += amplitude * phases.sum(axis=0)
    return total


def intensity_vs_tilt(
    atoms: Atoms,
    g_vectors: dict[Index, np.ndarray],
    tilts_deg: np.ndarray,
    energy_eV: float,
    *,
    tilt_offset_deg: float = 0.0,
    dw_sigmas_A: dict[str, float] | None = None,
) -> dict[Index, np.ndarray]:
    """Kinematic I(θ) for each reflection (tilt about x, s_z from `geometry.excitation_error`)."""
    tilts = np.radians(np.asarray(tilts_deg, dtype=float) + float(tilt_offset_deg))

    intensities: dict[Index, np.ndarray] = {}
    for index, g in g_vectors.items():
        g = np.asarray(g, dtype=float)
        g_magnitude = float(np.linalg.norm(g))
        s_z = excitation_error(g[1], g_magnitude, tilts, energy_eV)
        q = np.column_stack([np.full(len(tilts), g[0]), np.full(len(tilts), g[1]), s_z])
        intensities[index] = np.abs(structure_factor(atoms, q, dw_sigmas_A)) ** 2
    return intensities


def model_library(
    n_layers: list[int],
    g_vectors: dict[Index, np.ndarray],
    tilts_deg: np.ndarray,
    energy_eV: float,
    material_name: str = "wse2",
    *,
    use_debye_waller: bool = True,
) -> dict[int, dict[Index, np.ndarray]]:
    """`intensity_vs_tilt` for 2H stacks of each N — the candidates the fit chooses between."""
    material = load_material(material_name)
    sigmas = None
    if use_debye_waller:
        try:
            sigmas = material.sigmas()
        except ValueError:
            sigmas = None                        # registry has no values yet → static atoms

    return {
        int(n): intensity_vs_tilt(
            build_2h_stack(int(n), material, vacuum_A=2.0), g_vectors, tilts_deg, energy_eV,
            dw_sigmas_A=sigmas,
        )
        for n in n_layers
    }
