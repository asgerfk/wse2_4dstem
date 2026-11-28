"""Experiment design at 200 kV (submission/design_200kV_series.sh): configs, specimen tilt in
4a/4c, shot noise and the disk-separation check in 4b."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from wse2_4dstem.analysis import bragg_interferometry as bi
from wse2_4dstem.sim import moire
from wse2_4dstem.structures import LAYER, SUBLAYER
from wse2_4dstem.structures.twisted import TwistedStackConfig, build_twisted_stack
from wse2_4dstem.tilt.geometry import wavelength_A


@pytest.fixture(scope="module")
def ortho():
    """Rigid 5° 1+1 cell, as in test_moire: small."""
    return moire.prepare_cell(build_twisted_stack(TwistedStackConfig(theta_deg=5.0, n_bottom=1, n_top=1)))


def _load(*overrides, config="fourdstem_moire/design_200kV.yaml"):
    from wse2_4dstem.cli import load_driver_config, parse_driver_args
    argv = [config] + [arg for override in overrides for arg in ("--set", override)]
    return load_driver_config(parse_driver_args("test", argv), moire.MoireFourDSTEMConfig)


def _wrapped(delta, length):
    return (delta + 0.5 * length) % length - 0.5 * length


def test_design_config_is_200kV_with_membrane_and_untilted():
    cfg = _load()
    assert cfg.energy_eV == 200000 and cfg.scan.step_A == 3.0 and cfg.probe.semiangle_mrad == 2.0
    assert cfg.membrane is not None and cfg.membrane.thickness_A == 200     # from small_alpha_membrane
    assert cfg.potential.slicing == 0.5 and cfg.potential.n_frozen_phonons == 2   # production
    assert cfg.tilt.angle_mrad == 0.0 and cfg.tilt.pivot == "interface"
    with pytest.raises(KeyError, match="angle"):
        _load("tilt.angle=5")


def test_200kV_disk_geometry_matches_the_hand_numbers():
    """Independent of the code under design: relativistic λ and the disk-separation limit
    quoted in the configs (λ|g₁₀|/2 = 4.4 mrad, {1,0} at 8.8 and {1,1} at 15.2 mrad)."""
    lam = wavelength_A(200e3)
    assert lam == pytest.approx(0.02508, rel=1e-3)
    g10 = 2 / (math.sqrt(3) * 3.282)
    assert lam * g10 * 1e3 == pytest.approx(8.82, abs=0.02)
    assert lam * math.sqrt(3) * g10 * 1e3 == pytest.approx(15.28, abs=0.03)
    assert lam * g10 * 1e3 / 2 == pytest.approx(4.41, abs=0.01)


def test_zero_tilt_leaves_the_cell_untouched(ortho):
    assembled = moire.assemble(ortho, None)
    tilted = moire.apply_specimen_tilt(assembled, moire.SpecimenTiltConfig())
    assert tilted is assembled and "specimen_tilt_mrad" not in tilted.info


def test_bad_tilt_settings_raise(ortho):
    with pytest.raises(ValueError, match="axis"):
        moire.apply_specimen_tilt(ortho, moire.SpecimenTiltConfig(axis="y"))
    with pytest.raises(ValueError, match="pivot"):
        moire.apply_specimen_tilt(ortho, moire.SpecimenTiltConfig(pivot="top"))


def test_tilt_keeps_the_interface_fixed_and_shears_by_tan(ortho):
    """Every atom moves (z − z_pivot)·tan θ along y (mod the cell), x and z unchanged; the pivot
    is midway between the interface metal planes and is recorded."""
    assembled = moire.assemble(ortho, None)
    tilted = moire.apply_specimen_tilt(assembled, moire.SpecimenTiltConfig(angle_mrad=10.0))
    pivot = moire.interface_height(assembled)
    before, after = assembled.get_positions(), tilted.get_positions()
    width, height = float(assembled.cell[0, 0]), float(assembled.cell[1, 1])
    assert np.allclose(_wrapped(after[:, 0] - before[:, 0], width), 0.0, atol=1e-9)
    assert np.allclose(after[:, 2], before[:, 2])
    expected = (before[:, 2] - pivot) * math.tan(10e-3)
    assert np.allclose(_wrapped(after[:, 1] - before[:, 1], height), expected, atol=1e-9)
    assert tilted.info["specimen_tilt_mrad"] == 10.0 and tilted.info["tilt_pivot_A"] == pytest.approx(pivot)
    layer, sublayer = assembled.arrays[LAYER], assembled.arrays[SUBLAYER]
    metal_z = [before[(layer == index) & (sublayer == 1), 2].mean() for index in (0, 1)]
    assert pivot == pytest.approx(0.5 * sum(metal_z))


def test_a_membrane_does_not_move_the_flake_with_the_interface_pivot(ortho):
    """With the pivot at the interface the flake shears the same with or without SiNx; with the
    mean height as pivot the membrane drags the flake sideways (the reason for the pivot)."""
    bare = moire.assemble(ortho, moire.MembraneConfig(thickness_A=0.0))
    supported = moire.assemble(ortho, moire.MembraneConfig(thickness_A=40.0))
    height = float(bare.cell[1, 1])

    def flake_shift(atoms, pivot):
        tilted = moire.apply_specimen_tilt(atoms, moire.SpecimenTiltConfig(angle_mrad=10.0, pivot=pivot))
        keep = atoms.arrays[LAYER] != moire.LAYER_MEMBRANE
        return _wrapped(tilted.get_positions()[keep, 1] - atoms.get_positions()[keep, 1], height)

    assert np.allclose(flake_shift(bare, "interface"), flake_shift(supported, "interface"), atol=1e-9)
    drift = float(np.mean(flake_shift(supported, "mean") - flake_shift(supported, "interface")))
    assert abs(drift) > 0.1                       # ≈ 20 Å × 10 mrad


def test_tilted_planes_pick_up_the_excitation_error_phase(ortho):
    """Physics pin (CLAUDE.md): two planes Δz apart get the relative phase 2π·g_y·Δz·tan θ =
    2π·s_z·Δz. Checked on the structure factors of the two Se planes of the bottom layer (same
    in-plane sites, Δz ≈ 3.3 Å) at its strongest {1,0}-like reflection with g_y ≠ 0 among the
    cell's reciprocal vectors (wrapping must not change it: the sheared cell stays periodic)."""
    assembled = moire.assemble(ortho, None)
    tilted = moire.apply_specimen_tilt(assembled, moire.SpecimenTiltConfig(angle_mrad=10.0))
    width, height = float(assembled.cell[0, 0]), float(assembled.cell[1, 1])
    layer, sublayer = assembled.arrays[LAYER], assembled.arrays[SUBLAYER]
    planes = [(layer == 0) & (sublayer == index) for index in (0, 2)]

    def factor(atoms, keep, g):
        return np.sum(np.exp(-2j * np.pi * atoms.get_positions()[keep, :2] @ g))

    g10 = 2 / (math.sqrt(3) * 3.282)
    candidates = [np.array([m / width, n / height]) for m in range(-20, 21) for n in range(1, 40)]
    candidates = [g for g in candidates if abs(np.linalg.norm(g) - g10) < 0.05 * g10 and g[1] > 0.5 * g10]
    g = max(candidates, key=lambda g: abs(factor(assembled, planes[0], g)))
    assert abs(factor(assembled, planes[0], g)) > 0.9 * planes[0].sum()    # a real Bragg reflection

    phases = [np.angle(factor(tilted, keep, g) / factor(assembled, keep, g)) for keep in planes]
    z = [assembled.get_positions()[keep, 2].mean() for keep in planes]
    measured = np.angle(np.exp(1j * (phases[1] - phases[0])))
    assert measured == pytest.approx(-2 * np.pi * g[1] * (z[1] - z[0]) * math.tan(10e-3), abs=1e-9)
    assert abs(measured) > 0.01                                          # the test can fail


def test_shot_noise_has_poisson_mean_and_variance():
    intensity, dose = np.full(200_000, 0.02), 1.0e4
    noisy, other = bi.add_shot_noise([intensity, intensity[:10]], dose, seed=1)
    assert noisy.shape == intensity.shape and other.shape == (10,)
    assert noisy.mean() == pytest.approx(0.02, abs=4 * math.sqrt(0.02 / dose / noisy.size))
    assert noisy.var() == pytest.approx(0.02 / dose, rel=0.02)
    assert np.array_equal(bi.add_shot_noise([intensity], dose, seed=1)[0], noisy)
    assert np.allclose(noisy * dose, np.round(noisy * dose))           # whole counts


def test_shot_noise_rejects_a_bad_dose_and_negative_intensity():
    with pytest.raises(ValueError, match="dose"):
        bi.add_shot_noise([np.ones(3)], 0.0, seed=0)
    with pytest.raises(ValueError, match="non-negative"):
        bi.add_shot_noise([np.array([-0.1])], 10.0, seed=0)


def test_noise_is_off_by_default():
    assert bi.BraggInterferometryConfig().noise.dose_e is None


def test_disk_separation_limit():
    bi.check_disk_separation(4.0, wavelength_A(200e3), 3.282)
    with pytest.raises(ValueError, match="overlap"):
        bi.check_disk_separation(4.5, wavelength_A(200e3), 3.282)
    bi.check_disk_separation(7.2, wavelength_A(80e3), 3.282)
    with pytest.raises(ValueError, match="overlap"):
        bi.check_disk_separation(7.4, wavelength_A(80e3), 3.282)


@pytest.mark.parametrize("flipped", [False, True])
def test_library_shear_direction_is_the_scan_y_axis(flipped):
    """Undo the library's turn-over and map back to the 4a frame: 4a's +y."""
    from wse2_4dstem.analysis.bragg_library import library_shear_direction
    frame = {"frame_rotation_deg": 17.0, "flipped_about_x": flipped}
    direction = library_shear_direction(frame)
    structure = direction * (np.array([1.0, -1.0]) if flipped else 1.0)
    assert np.allclose(bi.to_scan_frame(structure, frame), [0.0, 1.0])


def test_library_tilt_mismatch_only_warns():
    from abtem.core.energy import energy2wavelength

    from wse2_4dstem.analysis.bragg_library import BraggLibraryConfig, check_matches, specimen_tilt_of
    info = {"n_bottom": 1, "n_top": 1, "interface": "parallel", "a_used": 3.282, "theta_actual": 2.0}
    library = SimpleNamespace(meta={"structure_info": info, "flipped": True, "energy_eV": 200e3,
                                    "tilts_mrad": [[0, 0]], "semiangle_mrad": 2.0},
                              a_A=3.282, intensity=np.ones((2, 2)))
    scan = SimpleNamespace(structure_info=info, frame={"flipped_about_x": True, "specimen_tilt_mrad": 5.0},
                           wavelength_A=energy2wavelength(200e3), semiangle_mrad=2.0)
    with pytest.warns(UserWarning, match="specimen tilt"):
        check_matches(library, scan)
    library.meta["specimen_tilt_mrad"] = 5.0
    check_matches(library, scan)                                       # matched: no warning
    source = {"specimen_tilt_mrad": 5.0}
    assert specimen_tilt_of(BraggLibraryConfig(), source) == 5.0
    assert specimen_tilt_of(BraggLibraryConfig(specimen_tilt_mrad=0.0), source) == 0.0
