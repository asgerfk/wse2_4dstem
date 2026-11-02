"""Tilt geometry, Bragg bookkeeping, kinematic model and layer-count fit (task 3a)."""
from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from wse2_4dstem.materials import load_material
from wse2_4dstem.structures.stacks import build_2h_stack
from wse2_4dstem.tilt import kinematic as kin
from wse2_4dstem.tilt.bragg import FAMILIES, family_of, hexagonal_g_vectors
from wse2_4dstem.tilt.fit import FitConfig, fit_layer_count, fit_sinc2_thickness
from wse2_4dstem.tilt.geometry import (ewald_offset, excitation_error, k0_from_energy,
                                       wavelength_A)
from wse2_4dstem.tilt.series import TiltSweep, tilt_angles_deg

ENERGY = 80e3


@pytest.fixture(scope="module")
def material():
    return load_material("wse2")


@pytest.fixture(scope="module")
def g_vectors(material):
    return hexagonal_g_vectors(material.a_A)


def test_wavelength_at_80kV():
    """λ(80 keV) ≈ 0.04176 Å (value used in the BSc code)."""
    assert wavelength_A(80e3) == pytest.approx(0.04176, abs=1e-5)
    assert wavelength_A(300e3) == pytest.approx(0.01969, abs=1e-5)
    assert k0_from_energy(80e3) == pytest.approx(1 / 0.04176, rel=1e-4)


def test_excitation_error_uses_tan():
    g_y, g_mag, tilt = 0.5, 0.6, np.radians(15.0)
    expected = g_y * np.tan(tilt) + ewald_offset(g_mag, ENERGY)
    assert excitation_error(g_y, g_mag, tilt, ENERGY) == pytest.approx(expected)
    # tan vs sin: 3.5 % at 15°, the reason the BSc formula was changed
    assert np.tan(tilt) / np.sin(tilt) == pytest.approx(1.035, abs=2e-3)


def test_hexagonal_ring_radii(material, g_vectors):
    """|g| of the {1,0} ring = 2 / (√3·a); {1,1} ring = 2 / a."""
    for index in FAMILIES["{1,0}"]:
        assert np.linalg.norm(g_vectors[index]) == pytest.approx(2 / (np.sqrt(3) * material.a_A))
    for index in FAMILIES["{1,1}"]:
        assert np.linalg.norm(g_vectors[index]) == pytest.approx(2 / material.a_A)
    assert family_of((0, 2)) == "{2,0}"


def test_kinematic_point_layers_give_n_slit_function(material):
    """With point-like layers the model reduces to sin²(πNds_z) / sin²(πds_z)."""
    spacing = material.d_interlayer_A
    s_z = np.array([0.004, 0.011, 0.023, 0.037])
    q = np.column_stack([np.zeros_like(s_z), np.zeros_like(s_z), s_z])
    for n_layers in (2, 3, 5):
        atoms = Atoms("W" * n_layers, positions=[[0, 0, i * spacing] for i in range(n_layers)],
                      cell=[3.282, 3.282, 100.0], pbc=True)
        got = np.abs(kin.structure_factor(atoms, q)) ** 2
        factor = np.asarray(kin.scattering_factors(["W"], s_z ** 2)["W"])
        want = factor ** 2 * (np.sin(np.pi * n_layers * spacing * s_z) / np.sin(np.pi * spacing * s_z)) ** 2
        assert got == pytest.approx(want, rel=1e-9)


def test_intensity_ratio_tracks_layer_count(material, g_vectors):
    """I{1,0}/I{1,1} at zero tilt grows with N (Ewald curvature costs the higher ring more).

    This is the zero-tilt part of the thickness signal; the layer-parity effect of 2H
    stacking is only a ~0.03 % wobble for WSe₂, so nothing relies on it.
    """
    selection = {index: g_vectors[index] for index in [(1, 0), (1, -1)]}
    ratios = []
    for n_layers in (1, 2, 4, 8):
        intensities = kin.intensity_vs_tilt(build_2h_stack(n_layers, material, vacuum_A=2.0),
                                            selection, np.array([0.0]), ENERGY)
        ratios.append(float(intensities[(1, 0)][0] / intensities[(1, -1)][0]))
    assert ratios == sorted(ratios)
    assert ratios[0] == pytest.approx(0.68, abs=0.02)
    assert ratios[-1] == pytest.approx(1.10, abs=0.05)


@pytest.mark.parametrize("n_true, offset_true", [(2, -0.7), (4, 1.2), (8, 0.0)])
def test_fit_recovers_layer_count_and_tilt_offset(material, g_vectors, n_true, offset_true):
    """Kinematic 'data' for N layers with a tilt offset → the fit finds both."""
    tilts = np.arange(-8.0, 8.01, 0.5)
    model_tilts = np.arange(-12.0, 12.01, 0.125)
    models = kin.model_library(list(range(1, 11)), g_vectors, model_tilts, ENERGY)

    measured = {
        index: 3.7 * values
        for index, values in kin.intensity_vs_tilt(
            build_2h_stack(n_true, material, vacuum_A=2.0), g_vectors, tilts, ENERGY,
            tilt_offset_deg=-offset_true, dw_sigmas_A=material.sigmas()).items()
    }
    result = fit_layer_count(measured, tilts, models, FitConfig(), model_tilts_deg=model_tilts)
    assert result.n_best == n_true
    assert result.tilt_offset_deg == pytest.approx(offset_true, abs=0.05)
    assert result.residual_rel < 0.02


def test_fit_survives_five_percent_noise(material, g_vectors):
    tilts = np.arange(-8.0, 8.01, 0.5)
    model_tilts = np.arange(-12.0, 12.01, 0.125)
    models = kin.model_library(list(range(1, 11)), g_vectors, model_tilts, ENERGY)
    truth = kin.intensity_vs_tilt(build_2h_stack(6, material, vacuum_A=2.0), g_vectors, tilts,
                                  ENERGY, dw_sigmas_A=material.sigmas())
    rng = np.random.default_rng(0)
    noisy = {index: values * (1 + 0.05 * rng.standard_normal(values.shape))
             for index, values in truth.items()}
    assert fit_layer_count(noisy, tilts, models, FitConfig(), model_tilts_deg=model_tilts).n_best == 6


def test_sinc2_fit_recovers_thickness_of_point_layers(material, g_vectors):
    """The ported BSc relrod fit still works on data that matches its own model."""
    index = (0, 2)
    g = g_vectors[index]
    tilts = np.arange(-8.0, 8.01, 0.25)
    thickness = 5 * material.d_interlayer_A
    s_z = excitation_error(g[1], float(np.linalg.norm(g)), np.radians(tilts), ENERGY)
    data = 2.0 * np.sinc(thickness * s_z) ** 2

    fit = fit_sinc2_thickness(data, tilts, float(g[1]), float(np.linalg.norm(g)), ENERGY,
                              t_init_A=20.0)
    assert fit["fit_ok"]
    assert fit["t_fit_A"] == pytest.approx(thickness, rel=1e-3)
    assert fit["tilt_offset_deg"] == pytest.approx(0.0, abs=1e-2)


def test_tilt_angles_symmetric_with_fine_steps_near_zero():
    angles = tilt_angles_deg(TiltSweep(max_deg=8.0, step_deg=1.0, fine_below_deg=2.0, fine_step_deg=0.5))
    assert angles == sorted(angles)
    assert angles[0] == -8.0 and angles[-1] == 8.0
    assert set(np.round(np.abs(angles), 6)) >= {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 8.0}
    assert np.allclose(angles, -np.array(angles)[::-1])
