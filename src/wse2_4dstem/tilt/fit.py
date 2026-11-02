"""Layer-count fitting from intensity-vs-tilt curves.

Main method: integer-N model selection. For each candidate N, fit only an intensity scale per
reflection and a shared tilt offset (real flakes are never exactly at zero tilt), and pick the
N with the lowest residual. N is what gets compared with optical contrast, so fitting it
directly avoids converting a continuous thickness.

The residual of the best kinematic model is the dynamical-breakdown indicator (the BSc
"canary"): when it grows, multiple scattering has redistributed intensity and the kinematic
count can't be trusted. The BSc continuous sinc² fit is kept for comparison.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import curve_fit, minimize_scalar

from wse2_4dstem.tilt.bragg import Index
from wse2_4dstem.tilt.geometry import excitation_error


@dataclass
class FitConfig:
    n_candidates: list[int] = field(default_factory=lambda: list(range(1, 11)))
    fit_tilt_offset: bool = True
    tilt_offset_bounds_deg: list[float] = field(default_factory=lambda: [-3.0, 3.0])
    reflections: list[list[int]] = field(default_factory=lambda: [[0, 1], [1, -1], [0, 2]])   # as in the BSc fits


@dataclass
class LayerCountResult:
    n_best: int
    residual_by_n: dict[int, float]
    tilt_offset_deg: float
    scales: dict[Index, float]
    residual_rel: float                      # relative RMS of the best model (breakdown indicator)
    details: dict = field(default_factory=dict)


def _shifted_model(model: np.ndarray, model_tilts: np.ndarray, tilts: np.ndarray,
                   offset_deg: float) -> np.ndarray:
    """Model sampled at the measured tilts, assuming the data sits `offset_deg` off zero."""
    return np.interp(tilts - offset_deg, model_tilts, model)


def _residual(measured: dict[Index, np.ndarray], model: dict[Index, np.ndarray],
              model_tilts: np.ndarray, tilts: np.ndarray, offset_deg: float
              ) -> tuple[float, dict[Index, float]]:
    """Relative RMS residual after the optimal per-reflection intensity scale."""
    squared_error = 0.0
    squared_signal = 0.0
    scales: dict[Index, float] = {}
    for index, data in measured.items():
        curve = _shifted_model(model[index], model_tilts, tilts, offset_deg)
        denominator = float((curve ** 2).sum())
        scale = float((data * curve).sum() / denominator) if denominator > 0 else 0.0
        scales[index] = scale
        squared_error += float(((data - scale * curve) ** 2).sum())
        squared_signal += float((data ** 2).sum())
    if squared_signal <= 0:
        return float("inf"), scales
    return float(np.sqrt(squared_error / squared_signal)), scales


def fit_layer_count(
    measured: dict[Index, np.ndarray],
    tilts_deg: np.ndarray,
    models: dict[int, dict[Index, np.ndarray]],
    cfg: FitConfig,
    model_tilts_deg: np.ndarray | None = None,
) -> LayerCountResult:
    """Model selection over N (see module docstring). `measured` can be simulated or
    experimental integrated intensities.

    `model_tilts_deg` is the grid the models were evaluated on; it should extend past the
    measured range by the offset bounds so the shifted model stays interpolated. It defaults
    to `tilts_deg`.
    """
    tilts = np.asarray(tilts_deg, dtype=float)
    model_tilts = np.asarray(model_tilts_deg if model_tilts_deg is not None else tilts_deg, dtype=float)

    wanted = [tuple(index) for index in cfg.reflections] if cfg.reflections else list(measured)
    selected = {index: np.asarray(measured[index], dtype=float) for index in wanted if index in measured}
    if not selected:
        raise ValueError(f"none of the requested reflections {wanted} are in the measured data")

    low, high = (float(value) for value in cfg.tilt_offset_bounds_deg)

    residual_by_n: dict[int, float] = {}
    best_state: dict[int, tuple[float, dict[Index, float]]] = {}
    for n, model in models.items():
        if not all(index in model for index in selected):
            continue
        if cfg.fit_tilt_offset:
            grid = np.linspace(low, high, 25)
            scores = [_residual(selected, model, model_tilts, tilts, offset)[0] for offset in grid]
            start = float(grid[int(np.argmin(scores))])
            span = (high - low) / 24.0
            refined = minimize_scalar(
                lambda offset: _residual(selected, model, model_tilts, tilts, offset)[0],
                bounds=(max(low, start - span), min(high, start + span)), method="bounded",
            )
            offset = float(refined.x)
        else:
            offset = 0.0
        residual, scales = _residual(selected, model, model_tilts, tilts, offset)
        residual_by_n[int(n)] = residual
        best_state[int(n)] = (offset, scales)

    if not residual_by_n:
        raise ValueError("no model covers the requested reflections")

    n_best = int(min(residual_by_n, key=residual_by_n.get))
    offset, scales = best_state[n_best]
    return LayerCountResult(
        n_best=n_best,
        residual_by_n=residual_by_n,
        tilt_offset_deg=offset,
        scales=scales,
        residual_rel=residual_by_n[n_best],
        details={"reflections": list(selected), "n_candidates": sorted(residual_by_n)},
    )


def fit_sinc2_thickness(
    intensities: np.ndarray,
    tilts_deg: np.ndarray,
    g_y: float,
    g_mag: float,
    energy_eV: float,
    t_init_A: float,
) -> dict:
    """BSc relrod fit I0·sinc²(π·t·s_z), with s_z from `geometry.excitation_error` (tan θ)
    and the free tilt offset added. Kept for comparison with the hBN results."""
    tilts = np.asarray(tilts_deg, dtype=float)
    data = np.asarray(intensities, dtype=float)

    def model(theta_deg, thickness, amplitude, offset_deg):
        s_z = excitation_error(g_y, g_mag, np.radians(theta_deg + offset_deg), energy_eV)
        return amplitude * np.sinc(thickness * s_z) ** 2

    amplitude_init = float(max(data.max(), 1e-30))
    try:
        popt, pcov = curve_fit(
            model, tilts, data,
            p0=[max(float(t_init_A), 1.0), amplitude_init, 0.0],
            bounds=([0.1, 0.0, -5.0], [2000.0, 100.0 * amplitude_init + 1e-30, 5.0]),
            maxfev=20_000,
        )
    except (RuntimeError, ValueError) as exc:
        return {"fit_ok": False, "reason": repr(exc)}

    residuals = data - model(tilts, *popt)
    return {
        "fit_ok": True,
        "t_fit_A": float(popt[0]),
        "t_fit_err_A": float(np.sqrt(np.diag(pcov))[0]),
        "I0_fit": float(popt[1]),
        "tilt_offset_deg": float(popt[2]),
        "residual_rms_rel": float(np.sqrt(np.mean(residuals ** 2)) / max(data.max(), 1e-30)),
    }
