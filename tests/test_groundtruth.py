"""Ground-truth fields (task 2c)."""
from __future__ import annotations

import numpy as np
import pytest

from wse2_4dstem.groundtruth.fields import (GroundTruthConfig, compute_all, load_maps,
                                            make_grid, save_maps)
from wse2_4dstem.structures import LAYER
from wse2_4dstem.structures.twisted import TwistedStackConfig, build_twisted_stack


@pytest.fixture(scope="module")
def rigid():
    """Small twisted cell: big enough (≈37 Å) for gradients, small enough to stay fast."""
    return build_twisted_stack(TwistedStackConfig(theta_deg=5.0, n_bottom=1, n_top=1))


@pytest.fixture(scope="module")
def config():
    return GroundTruthConfig(grid_spacing_A=1.5)


def _middle(field: np.ndarray) -> np.ndarray:
    """Interior of a map, away from the interpolation edges."""
    trim = 2
    return field[trim:-trim, trim:-trim]


def test_rigid_structure_gives_zero_displacement_and_uniform_spacing(rigid, config):
    maps = compute_all(rigid, config)
    assert np.nanmax(np.abs(_middle(maps.fields["displacement"][0][0]))) < 1e-9
    assert np.nanmax(np.abs(_middle(maps.fields["local_rotation"][0]))) < 1e-9

    spacing = _middle(maps.fields["interlayer_spacing"][0])
    assert np.nanmean(spacing) == pytest.approx(rigid.info.get("d", 6.48), abs=1e-6)
    assert np.nanstd(spacing) < 1e-9


def test_uniform_rotation_is_recovered_as_local_twist(rigid, config):
    angle = 0.2
    relaxed = rigid.copy()
    positions = relaxed.get_positions()
    centre = np.asarray(relaxed.cell)[:2, :2].sum(axis=0) / 2
    mask = np.asarray(relaxed.arrays[LAYER]) == 1

    radians = np.radians(angle)
    rotation = np.array([[np.cos(radians), -np.sin(radians)], [np.sin(radians), np.cos(radians)]])
    positions[mask, :2] = (positions[mask, :2] - centre) @ rotation.T + centre
    relaxed.set_positions(positions)
    relaxed.wrap()

    maps = compute_all(relaxed, config)
    assert np.nanmedian(_middle(maps.fields["local_rotation"][1])) == pytest.approx(angle, abs=0.02)
    assert np.nanmedian(np.abs(_middle(maps.fields["local_rotation"][0]))) < 1e-6
    assert np.nanmedian(np.abs(_middle(maps.fields["dilation"][1]))) < 1e-3


def test_uniform_spacing_change_is_recovered(rigid, config):
    relaxed = rigid.copy()
    positions = relaxed.get_positions()
    positions[np.asarray(relaxed.arrays[LAYER]) == 1, 2] += 0.15
    relaxed.set_positions(positions)

    maps = compute_all(relaxed, config)
    spacing = _middle(maps.fields["interlayer_spacing"][0])
    assert np.nanmean(spacing) == pytest.approx(6.48 + 0.15, abs=1e-6)
    assert np.nanmax(np.abs(_middle(maps.fields["displacement"][1][2]) - 0.15)) < 1e-6


def test_stacking_map_is_a_fraction_and_varies_across_the_moire(rigid, config):
    maps = compute_all(rigid, config)
    stacking = maps.fields["stacking"][0]
    assert stacking.shape[0] == 2
    finite = stacking[np.isfinite(stacking)]
    assert finite.min() >= 0.0 and finite.max() <= 1.0
    assert np.nanstd(stacking[0]) > 0.05          # registry really changes across the moiré


def test_maps_roundtrip_npz(tmp_path, rigid, config):
    maps = compute_all(rigid, config)
    path = save_maps(maps, tmp_path / "gt.npz")
    back = load_maps(path)
    assert set(back.fields) == set(maps.fields)
    assert np.allclose(back.x, maps.x)
    assert back.meta["interfaces"] == maps.meta["interfaces"]
    assert back.units["interlayer_spacing"] == "A"


def test_grid_covers_the_cell(rigid):
    x, y = make_grid(rigid, 1.0)
    corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]) @ np.asarray(rigid.cell)[:2, :2]
    assert x[0] <= corners[:, 0].min() and x[-1] >= corners[:, 0].max() - 1.0
    assert y[0] <= corners[:, 1].min() and y[-1] >= corners[:, 1].max() - 1.0


# --- depth profile --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def rigid_2p2():
    """2+2 layers, so there is an interface on each side of the twisted one."""
    return build_twisted_stack(TwistedStackConfig(theta_deg=5.0, n_bottom=2, n_top=2))


def _wave(atoms, layer: int) -> tuple[np.ndarray, np.ndarray]:
    """(mask of `layer`, cos/sin phase 2π g·r) for g = the first reciprocal vector of the cell,
    so the wave is periodic in the supercell."""
    from wse2_4dstem.structures import POSITIONS_RIGID
    g = np.linalg.inv(np.asarray(atoms.cell)[:2, :2]).T[0]
    mask = np.asarray(atoms.arrays[LAYER]) == layer
    phase = 2 * np.pi * np.asarray(atoms.arrays[POSITIONS_RIGID])[mask, :2] @ g
    return mask, phase, g


def _profile(atoms, layers=None):
    """Depth profile; `layers` limits the work to what a test looks at (the stacking map is
    the slow part, and the twisted interface 1-2 must stay included)."""
    cfg = GroundTruthConfig(grid_spacing_A=1.5, layers=layers)
    return compute_all(atoms, cfg).meta["summary"]["depth_profile"]


@pytest.fixture(scope="module")
def rigid_profile(rigid_2p2):
    return _profile(rigid_2p2)


def test_depth_positions_are_symmetric_about_the_twisted_interface(rigid_profile):
    profile = rigid_profile
    assert profile["twisted_interface"] == 1
    assert [row["position"] for row in profile["layers"]] == [-1.5, -0.5, 0.5, 1.5]
    assert [row["position"] for row in profile["interfaces"]] == [-1, 0, 1]


def test_rigid_structure_has_a_flat_depth_profile(rigid_profile):
    profile = rigid_profile
    for row in profile["layers"]:
        assert row["local_rotation_std_deg"] < 1e-9
        assert row["inplane_displacement_rms_A"] < 1e-9
        assert row["vertical_displacement_std_A"] < 1e-9
    for row in profile["interfaces"]:
        assert row["spacing_std_A"] < 1e-9


def test_known_corrugation_is_recovered(rigid_2p2):
    amplitude = 0.05
    atoms = rigid_2p2.copy()
    mask, phase, _ = _wave(atoms, 3)
    positions = atoms.get_positions()
    positions[mask, 2] += amplitude * np.cos(phase)
    atoms.set_positions(positions)

    profile = _profile(atoms, layers=[1, 2, 3])        # layers 1-3, interfaces 1-2 and 2-3
    expected = amplitude / np.sqrt(2)
    top, *others = profile["layers"][::-1]
    assert top["layer"] == 3
    assert top["vertical_displacement_std_A"] == pytest.approx(expected, rel=0.03)
    assert all(row["vertical_displacement_std_A"] < 1e-9 for row in others)
    twisted, upper = profile["interfaces"]
    assert upper["spacing_std_A"] == pytest.approx(expected, rel=0.03)
    assert twisted["spacing_std_A"] < 1e-9


def test_known_inplane_wave_gives_the_analytic_twist_spread(rigid_2p2):
    amplitude = 0.02
    atoms = rigid_2p2.copy()
    mask, phase, g = _wave(atoms, 2)
    direction = np.array([-g[1], g[0]]) / np.linalg.norm(g)          # ⟂ g: pure rotation, no dilation
    positions = atoms.get_positions()
    positions[mask, :2] += amplitude * np.sin(phase)[:, None] * direction
    atoms.set_positions(positions)

    row = _profile(atoms, layers=[1, 2])["layers"][1]
    assert row["layer"] == 2
    twist_std = np.degrees(np.pi * np.linalg.norm(g) * amplitude / np.sqrt(2))
    # linear interpolation between metal sites (3.3 Å apart) and finite differences flatten
    # the wave slightly, so the measured spread is a few % low
    assert row["local_rotation_std_deg"] == pytest.approx(twist_std, rel=0.08)
    assert row["inplane_displacement_rms_A"] == pytest.approx(amplitude / np.sqrt(2), rel=0.03)


def test_depth_profile_is_none_without_the_twisted_interface(rigid_2p2):
    maps = compute_all(rigid_2p2, GroundTruthConfig(grid_spacing_A=1.5, layers=[0, 1]))
    assert maps.meta["summary"]["depth_profile"] is None
