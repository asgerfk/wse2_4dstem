"""Structure builders and the structure contract (tasks 1b and 2a)."""
from __future__ import annotations

import numpy as np
import pytest

from wse2_4dstem.materials import load_material
from wse2_4dstem.structures import LAYER, SUBLAYER, SUBLAYER_METAL, SUBLAYER_X_BOTTOM
from wse2_4dstem.structures.commensurate import (commensurate_angle_deg, moire_period_A,
                                                 n_sites_per_layer, nearest_commensurate,
                                                 supercell_matrix)
from wse2_4dstem.structures.fabrication import interface_for
from wse2_4dstem.structures.io import read_structure, validate_structure, write_structure
from wse2_4dstem.structures.layers import CHALCOGEN_OFFSET, build_monolayer, lattice_vectors
from wse2_4dstem.structures.stacks import StackSpec, build_2h_stack, build_from_spec
from wse2_4dstem.structures.twisted import (TwistedStackConfig, build_twisted_stack,
                                            measure_interface, measure_twist_deg)


@pytest.fixture(scope="module")
def material():
    return load_material("wse2")


def test_monolayer_positions_for_both_orientations(material):
    """Orientation 0: chalcogens at (1/3, 1/3); 180: at (2/3, 2/3); heights ± chalcogen_height."""
    basis = lattice_vectors(material.a_A)
    for orientation in (0, 180):
        atoms = build_monolayer(material, orientation=orientation, z_metal=5.0)
        positions = atoms.get_positions()
        sublayers = atoms.arrays[SUBLAYER]

        metal = positions[sublayers == SUBLAYER_METAL][0]
        chalcogen = positions[sublayers == SUBLAYER_X_BOTTOM][0]
        assert metal[2] == pytest.approx(5.0)
        assert chalcogen[2] == pytest.approx(5.0 - material.chalcogen_height_A)
        expected = np.asarray(CHALCOGEN_OFFSET[orientation]) @ basis
        assert chalcogen[:2] == pytest.approx(expected)


def test_2h_stack_metal_sits_over_chalcogen(material):
    """Natural 2H: each layer's metal above the chalcogens of the layer below, and vice versa."""
    atoms = build_2h_stack(4, material)
    positions, layers, sublayers = atoms.get_positions(), atoms.arrays[LAYER], atoms.arrays[SUBLAYER]
    for lower in range(3):
        metal_above = positions[(layers == lower + 1) & (sublayers == SUBLAYER_METAL)][:, :2]
        chalcogen = positions[(layers == lower) & (sublayers == SUBLAYER_X_BOTTOM)][:, :2]
        assert np.linalg.norm(metal_above[:, None] - chalcogen[None], axis=-1).min() == pytest.approx(0.0, abs=1e-9)


def test_commensurate_angles_known_values():
    """(m, r=1) = 33 → 0.987°, 7 → 4.41°, 6 → 5.09°."""
    assert commensurate_angle_deg(33) == pytest.approx(0.9874, abs=1e-3)
    assert commensurate_angle_deg(7) == pytest.approx(4.4085, abs=1e-3)
    assert commensurate_angle_deg(6) == pytest.approx(5.0858, abs=1e-3)


def test_supercell_site_count():
    """|det(supercell)| = 3m² + 3mr + r² for gcd(r, 3) = 1."""
    for m in (1, 6, 7, 33):
        assert round(abs(np.linalg.det(supercell_matrix(m, 1)))) == n_sites_per_layer(m, 1)


def test_nearest_commensurate_picks_the_closest_angle():
    cell = nearest_commensurate(2.0)
    assert abs(cell.theta_deg - 2.0) < 0.05
    assert commensurate_angle_deg(cell.m, cell.r) == pytest.approx(cell.theta_deg)


def test_moire_period_matches_small_angle_formula():
    assert moire_period_A(1.0, 3.282) == pytest.approx(3.282 / np.radians(1.0), rel=1e-4)


@pytest.mark.parametrize("interface", ["parallel", "antiparallel"])
def test_twisted_stack_geometry(interface):
    """Atom count, measured twist and measured interface type all match what was requested."""
    cfg = TwistedStackConfig(theta_deg=5.0, interface=interface, n_bottom=2, n_top=1)
    atoms = build_twisted_stack(cfg)

    expected = 3 * n_sites_per_layer(atoms.info["m"], atoms.info["r"]) * 3
    assert len(atoms) == expected
    assert measure_twist_deg(atoms, 1, 2) == pytest.approx(atoms.info["theta_actual"], abs=1e-3)
    assert measure_interface(atoms) == interface


def test_twisted_blocks_are_internally_untwisted():
    atoms = build_twisted_stack(TwistedStackConfig(theta_deg=5.0, n_bottom=2, n_top=2))
    assert measure_twist_deg(atoms, 0, 1) == pytest.approx(0.0, abs=1e-3)
    assert measure_twist_deg(atoms, 2, 3) == pytest.approx(0.0, abs=1e-3)


def test_no_atoms_too_close_under_pbc():
    atoms = build_twisted_stack(TwistedStackConfig(theta_deg=5.0, n_bottom=1, n_top=1))
    distances = atoms.get_all_distances(mic=True)
    np.fill_diagonal(distances, np.inf)
    assert distances.min() > 1.0


def test_max_atoms_guard():
    with pytest.raises(ValueError, match="max_atoms"):
        build_twisted_stack(TwistedStackConfig(theta_deg=0.5, n_bottom=4, n_top=4, max_atoms=1000))


def test_fabrication_rules():
    """vertical_split → antiparallel; lateral_tear: odd n → parallel, even n → antiparallel."""
    assert interface_for("vertical_split") == "antiparallel"
    assert interface_for("lateral_tear", 1) == "parallel"
    assert interface_for("lateral_tear", 3) == "parallel"
    assert interface_for("lateral_tear", 2) == "antiparallel"
    with pytest.raises(ValueError):
        interface_for("lateral_tear")


def test_structure_roundtrip_keeps_contract(tmp_path, material):
    atoms = build_2h_stack(3, material)
    path = write_structure(atoms, tmp_path / "s.extxyz")
    back = read_structure(path)
    assert len(back) == len(atoms)
    assert back.info["material"] == "wse2"
    assert np.allclose(back.arrays["positions_rigid"], atoms.arrays["positions_rigid"])


def test_validate_structure_reports_missing_arrays(material):
    atoms = build_2h_stack(1, material)
    del atoms.arrays["positions_rigid"]
    with pytest.raises(ValueError, match="positions_rigid"):
        validate_structure(atoms)


def test_build_from_spec_gives_an_orthogonal_cell_large_enough_for_abtem():
    atoms = build_from_spec(StackSpec(n_layers=2, lateral_extent_A=25))
    cell = np.asarray(atoms.cell)
    assert cell[0, 1] == pytest.approx(0.0) and cell[1, 0] == pytest.approx(0.0)
    assert cell[0, 0] >= 25 and cell[1, 1] >= 25
    assert set(atoms.arrays) >= {"layer", "block", "sublayer"}
