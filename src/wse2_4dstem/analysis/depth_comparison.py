"""Task 5c — how deep a twist relaxation reaches: graphite vs diamond (vs WSe₂), against θ.

Input: one 2c run per relaxed twisted stack (``groundtruth.npz``) and, optionally, the 5b
elastic constants of its force field. For every case and block:

- **measured profile** w_j = ⟨u_j · u_0⟩ / ⟨u_0 · u_0⟩, j = layers from the interface, from
  `bragg_library.depth_weights_from_groundtruth` (the definition the WSe₂ numbers use), with
  how much of each layer's field the scaled interface pattern explains;
- **depth** of layer j in layers, in Å (reference-plane heights from 2c) and in moiré periods L;
- **decay length**, one-step ℓ₁ = −1/ln w₁ (as in the WSe₂ notes) and from a log fit over the
  layers with w ≥ `w_floor`;
- **interface strength**: rms reconstruction of the interface layer and its local-twist spread;
- **prediction** (if elastic constants are given): the discrete chain of `relax.elastic` with
  X = (C66/C44)(q d)² and a free outer surface after the block's n layers,
    first_harmonic: q = 4π/(√3 L) only,
    spectral:       each moiré harmonic G of u_0 decays with its own λ(|G|), weighted by
                    |u_0(G)|² — sharp domain walls (diamond) put weight on higher harmonics,
  with no parameter fitted to the relaxation, so the comparison tests the elastic picture.

Wavenumbers here are angular (rad/Å, with 2π), unlike the abTEM reciprocal vectors elsewhere.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np


@dataclass
class DepthCase:
    label: str                         # e.g. "graphite 6+6 1°"
    groundtruth: str                   # 2c run directory or its groundtruth.npz
    elastic: str | None = None         # 5b run directory or its summary.json; None → no prediction
    group: str = ""                    # curves with the same group share a colour (e.g. "diamond twin")


@dataclass
class DepthComparisonConfig:
    """Config for scripts/05c_depth_comparison.py."""
    cases: list[DepthCase] = field(default_factory=list)
    samples: int = 60                  # grid per cell edge for the projections (as in 4c)
    w_floor: float = 0.01              # log fit uses layers with w ≥ this (below it, noise dominates)
    prediction: Literal["first_harmonic", "spectral", "both"] = "both"

    def __post_init__(self) -> None:
        """TODO(5c): turn the `cases` dicts from YAML into `DepthCase` (from_dict per entry)."""


def moire_wavenumber(theta_deg: float, a_A: float) -> float:
    """|G| of the first moiré star, 4π/(√3 L) with L = a / (2 sin(θ/2)), in rad/Å. TODO(5c)."""
    raise NotImplementedError("TODO(5c): moire_wavenumber")


def chain_decay(x: float) -> float:
    """λ of the semi-infinite chain: the root of λ + 1/λ − 2 = X with |λ| < 1. TODO(5c)."""
    raise NotImplementedError("TODO(5c): chain_decay")


def chain_profile(x: float, n_layers: int) -> np.ndarray:
    """w_j, j = 0..n−1, of an n-layer block driven at its interface layer (w_0 = 1) with a free
    outer surface: u_{j+1} + u_{j−1} − (2 + X) u_j = 0 inside, u_{n−2} − (1 + X) u_{n−1} = 0 at
    the surface (tridiagonal solve). Tends to λ^j for n → ∞ and to cosh-like for a block much
    thinner than the decay length. TODO(5c)."""
    raise NotImplementedError("TODO(5c): chain_profile")


def interface_spectrum(maps, layer: int, samples: int) -> tuple[np.ndarray, np.ndarray]:
    """(|G| in rad/Å, share of ⟨|u|²⟩) of the moiré harmonics of one layer's in-plane field,
    from an FFT on a `samples`² grid of the periodic cell (fractional grid, so the harmonics
    land on integer indices). TODO(5c)."""
    raise NotImplementedError("TODO(5c): interface_spectrum")


def predicted_profile(c66_GPa: float, c44_GPa: float, d_A: float, n_layers: int,
                      wavenumbers: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Σ_G weight_G · chain_profile(X(|G|), n) with X = (C66/C44)(|G| d)²; with a single
    wavenumber and weight 1 this is the first-harmonic prediction. TODO(5c)."""
    raise NotImplementedError("TODO(5c): predicted_profile")


def measure_case(case: DepthCase, cfg: DepthComparisonConfig) -> dict:
    """One case → {"label", "group", "material", "theta_deg", "moire_period_A", "n_bottom",
    "n_top", "interface", "blocks": {"bottom"|"top": {"w", "explained", "depth_layers",
    "depth_A", "depth_over_L", "decay_one_step_layers", "decay_one_step_A", "decay_fit_layers",
    "decay_fit_A", "predicted_first_harmonic", "predicted_spectral"}}, "interface_rms_A",
    "interface_twist_std_deg"}. Depth in Å from 2c's ``layer_heights_A`` when present, else
    j·material.d_interlayer_A (older WSe₂ runs). TODO(5c)."""
    raise NotImplementedError("TODO(5c): measure_case")


def compare(cfg: DepthComparisonConfig) -> dict:
    """``measure_case`` for every case → {"schema_version": 1, "cases": [...]}. TODO(5c)."""
    raise NotImplementedError("TODO(5c): compare")
