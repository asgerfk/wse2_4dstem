"""abTEM wrappers (tasks 1a / 1b)."""
from __future__ import annotations

import numpy as np
import pytest

from wse2_4dstem.materials import load_material
from wse2_4dstem.sim import fourdstem
from wse2_4dstem.sim.diffraction import shear_atoms, simulate_diffraction
from wse2_4dstem.sim.potential import PotentialConfig, atomic_plane_slices, atomic_planes, build_potential
from wse2_4dstem.structures.stacks import StackSpec, build_2h_stack, build_from_spec
from wse2_4dstem.tilt.bragg import check_spot_positions, hexagonal_g_vectors, integrate_bragg


@pytest.fixture(scope="module")
def material():
    return load_material("wse2")


def test_atomic_plane_slices_put_each_plane_in_its_own_slice(material):
    atoms = build_from_spec(StackSpec(n_layers=3, lateral_extent_A=8, vacuum_A=8))
    planes = atomic_planes(atoms)
    slices = atomic_plane_slices(atoms)

    assert len(planes) == 9                      # 3 layers x (Se, W, Se)
    assert len(slices) == len(planes) + 1        # plus the vacuum slice below the specimen
    assert sum(slices) == pytest.approx(atoms.cell[2, 2])
    assert all(thickness > 0 for thickness in slices)
    # each plane sits a fixed 0.5 Å above the start of its slice (where abTEM applies the
    # potential), so each slice spans exactly the gap to the next plane
    assert np.cumsum(slices)[:-1] == pytest.approx(planes - 0.5, abs=1e-3)
    assert slices[1] == pytest.approx(material.chalcogen_height_A, abs=1e-6)       # Se → W
    assert slices[3] == pytest.approx(material.d_interlayer_A - 2 * material.chalcogen_height_A,
                                      abs=1e-6)                                      # Se → next Se


@pytest.mark.slow
@pytest.mark.parametrize("n_frozen_phonons", [1, 4])
def test_atomic_plane_slicing_matches_the_thin_slice_limit(material, n_frozen_phonons):
    """Bragg intensities of a 3-layer stack with one slice per atomic plane agree with 0.1 Å
    uniform slices (the multislice thin-slice limit), also with frozen phonons (same seed) —
    midpoint boundaries were ~3 % off, boundaries right at the planes up to 5.5 % with phonons."""
    from wse2_4dstem.sim.diffraction import simulate_diffraction
    from wse2_4dstem.structures.io import to_abtem
    from wse2_4dstem.structures.stacks import build_2h_stack
    from wse2_4dstem.tilt.bragg import family_means, hexagonal_g_vectors, integrate_bragg

    atoms = to_abtem(build_2h_stack(3, material, vacuum_A=6.0), repeat=(3, 3))
    g_vectors = hexagonal_g_vectors(material.a_A)

    def means(slicing):
        cfg = PotentialConfig(sampling_A=0.05, slicing=slicing, n_frozen_phonons=n_frozen_phonons)
        patterns = simulate_diffraction(atoms, material, cfg, energy_eV=80e3, max_angle_mrad=120.0)
        return family_means(integrate_bragg(patterns, g_vectors, 0.05))

    planes, thin = means("atomic_planes"), means(0.1)
    for family in thin:
        assert planes[family] == pytest.approx(thin[family], rel=0.005)     # old slicing: ~3 % off


def test_frozen_phonons_need_debye_waller_values():
    atoms = build_from_spec(StackSpec(n_layers=1, lateral_extent_A=8, vacuum_A=6))
    incomplete = load_material("wse2")
    incomplete.dw_sigmas_A = {"W": None, "Se": None}
    with pytest.raises(ValueError, match="Debye-Waller"):
        build_potential(atoms, PotentialConfig(n_frozen_phonons=4), incomplete)


def test_shear_atoms_displaces_planes_but_keeps_z(material):
    atoms = build_2h_stack(2, material)
    sheared = shear_atoms(atoms, 10.0)
    assert np.allclose(sheared.get_positions()[:, 2], atoms.get_positions()[:, 2])

    positions, original = sheared.get_positions(), atoms.get_positions()
    height = positions[:, 2] - original[:, 2].mean()
    shift = (positions[:, 1] - original[:, 1]) % atoms.cell[1, 1]
    expected = (height * np.tan(np.radians(10.0))) % atoms.cell[1, 1]
    assert np.allclose(shift, expected, atol=1e-6)


@pytest.mark.slow
def test_bragg_spots_land_on_their_reciprocal_lattice_positions(material):
    atoms = build_from_spec(StackSpec(n_layers=2, lateral_extent_A=14, vacuum_A=8))
    patterns = simulate_diffraction(atoms, material, PotentialConfig(sampling_A=0.1, n_frozen_phonons=1),
                                    energy_eV=80e3, max_angle_mrad=120)
    drifts = check_spot_positions(patterns, hexagonal_g_vectors(material.a_A), 0.05)
    assert max(drifts.values()) < 1e-9


@pytest.mark.slow
def test_intensity_falls_off_with_tilt_in_both_modes(material):
    """Both tilt implementations reduce a stack's Bragg intensity away from zone axis."""
    atoms = build_from_spec(StackSpec(n_layers=3, lateral_extent_A=14, vacuum_A=8))
    g_vectors = hexagonal_g_vectors(material.a_A)
    potential = PotentialConfig(sampling_A=0.1, slicing=0.5, n_frozen_phonons=1)

    for mode in ("shear_atoms", "beam"):
        values = [
            integrate_bragg(simulate_diffraction(atoms, material, potential, energy_eV=80e3,
                                                 tilt_deg=tilt, tilt_mode=mode, max_angle_mrad=120),
                            g_vectors, 0.05)[(0, 2)]
            for tilt in (0.0, 6.0)
        ]
        assert values[1] < values[0]


@pytest.mark.slow
def test_prism_matches_multislice():
    cfg = fourdstem.FourDSTEMConfig(
        energy_eV=80e3,
        structure=StackSpec(n_layers=1, lateral_extent_A=16, vacuum_A=6),
        potential=PotentialConfig(sampling_A=0.1, n_frozen_phonons=1),
        probe=fourdstem.ProbeConfig(semiangle_mrad=3.0),
        scan=fourdstem.ScanConfig(region="unit_cell", gpts=[2, 2]),
        detector=fourdstem.DetectorConfig(max_angle_mrad=60, virtual={}),
        method="multislice",
    )
    atoms = build_from_spec(cfg.structure)
    multislice = np.asarray(fourdstem.run_scan(atoms, cfg).array)
    cfg.method = "prism"
    prism = np.asarray(fourdstem.run_scan(atoms, cfg).array)
    assert prism.shape == multislice.shape
    assert np.abs(prism - multislice).max() / multislice.max() < 1e-4


@pytest.mark.slow
def test_scan_shapes_virtual_images_and_size_estimate():
    cfg = fourdstem.FourDSTEMConfig(
        energy_eV=80e3,
        structure=StackSpec(n_layers=1, lateral_extent_A=16, vacuum_A=6),
        potential=PotentialConfig(sampling_A=0.1, n_frozen_phonons=1),
        probe=fourdstem.ProbeConfig(semiangle_mrad=20.0),
        scan=fourdstem.ScanConfig(region="unit_cell", step_A=1.0),
        detector=fourdstem.DetectorConfig(max_angle_mrad=100,
                                          virtual={"bf": [0, 20], "adf": [40, 100]}),
    )
    atoms = build_from_spec(cfg.structure)
    _, _, gpts = fourdstem.scan_region(atoms, cfg)
    patterns = fourdstem.run_scan(atoms, cfg)

    assert np.asarray(patterns.array).shape[:2] == gpts
    predicted = np.array(fourdstem.pattern_shape(atoms, cfg))
    assert np.allclose(predicted, np.asarray(patterns.array).shape[-2:], rtol=0.05)

    images = fourdstem.virtual_images(patterns, cfg.detector.virtual)
    assert set(images) == {"bf", "adf"}
    assert images["bf"].mean() > images["adf"].mean()          # most intensity stays in the BF disk

    com_x, com_y = fourdstem.center_of_mass(patterns, cfg.energy_eV)
    assert com_x.shape == gpts and np.isfinite(com_x).all() and np.isfinite(com_y).all()

    assert fourdstem.downsample(patterns, 32).array.shape[-2:] == (32, 32)
