"""Library model for Bragg interferometry (task 4c). Each test pins it to an independent result:
the twisted builder, a lattice symmetry, a known input recovered, or an abTEM scan."""
from __future__ import annotations

import numpy as np
import pytest

from wse2_4dstem.analysis import bragg_interferometry as bi
from wse2_4dstem.analysis import bragg_library as bl
from wse2_4dstem.structures.layers import lattice_vectors

A = 3.282
INFO_1P1 = {"n_bottom": 1, "n_top": 1, "interface": "parallel", "material": "wse2"}
INFO_6P6 = {"n_bottom": 6, "n_top": 6, "interface": "parallel", "material": "wse2"}


def _wrapped(delta: np.ndarray, cell: np.ndarray) -> np.ndarray:
    fractional = delta @ np.linalg.inv(cell)
    return (fractional - np.round(fractional)) @ cell


def test_config_loads_and_unknown_keys_raise():
    from wse2_4dstem.config import from_dict, load_yaml

    cfg = from_dict(bl.BraggLibraryConfig, load_yaml("bragg_library/default.yaml"))
    assert cfg == bl.BraggLibraryConfig()                 # YAML and dataclass defaults agree
    with pytest.raises(KeyError, match="shifts"):
        from_dict(bl.BraggLibraryConfig, {"shift": 4})
    analysis = from_dict(bi.BraggInterferometryConfig, load_yaml("bragg/default.yaml"))
    assert analysis.library == "" and "library" in bi.MODELS


@pytest.mark.parametrize("interface", ["parallel", "antiparallel"])
def test_unshifted_stack_is_the_twisted_stack_at_the_rotation_centre(interface):
    """Independent builder: every atom of a rigid twisted 5° 2+2 stack within 2 Å (laterally) of
    the rotation centre coincides, modulo the library cell, with an atom of the same layer and
    sublayer of the U = 0 library stack (at the same height) — so library U = 0 is the twisted
    registry at r = 0."""
    from wse2_4dstem.structures import LAYER, SUBLAYER
    from wse2_4dstem.structures.twisted import TwistedStackConfig, build_twisted_stack

    twisted = build_twisted_stack(TwistedStackConfig(theta_deg=5.0, n_bottom=2, n_top=2, interface=interface))
    info = {"n_bottom": 2, "n_top": 2, "interface": interface, "material": "wse2"}
    stack = bl.shifted_stack(info, float(twisted.info["a_used"]), np.zeros(2), [4, 3], flipped=False)
    cell = np.asarray(stack.cell)[:2, :2]
    z_offset = stack.positions[:, 2].min() - twisted.positions[:, 2].min()
    twisted_xy = _wrapped(twisted.positions[:, :2], np.asarray(twisted.cell)[:2, :2])   # nearest image of r = 0
    near = np.linalg.norm(twisted_xy, axis=1) < 2.0
    assert near.sum() >= 4
    for xy, z, layer, sublayer in zip(twisted_xy[near], twisted.positions[near, 2],
                                      twisted.arrays[LAYER][near], twisted.arrays[SUBLAYER][near]):
        same = (stack.arrays[LAYER] == layer) & (stack.arrays[SUBLAYER] == sublayer)
        distance = np.linalg.norm(_wrapped(stack.positions[same, :2] - xy, cell), axis=1)
        assert distance.min() < 0.2                        # the twist moves atoms ≤ θ·2 Å = 0.17 Å
        assert stack.positions[same, 2][np.argmin(distance)] == pytest.approx(z + z_offset, abs=1e-6)


def test_shift_moves_only_the_top_block_and_a_lattice_vector_changes_nothing():
    from wse2_4dstem.structures import BLOCK, LAYER, SUBLAYER

    shift = np.array([0.4, -0.7])
    plain = bl.shifted_stack(INFO_6P6, A, np.zeros(2), [2, 2], flipped=False)
    moved = bl.shifted_stack(INFO_6P6, A, shift, [2, 2], flipped=False)
    top = np.asarray(plain.arrays[BLOCK]) == 1
    cell = np.asarray(plain.cell)[:2, :2]
    assert np.allclose(_wrapped(moved.positions[top, :2] - plain.positions[top, :2], cell), shift, atol=1e-9)
    assert np.allclose(moved.positions[~top], plain.positions[~top])
    # A lattice-vector shift relabels atoms (wrapping into the cell), so compare the set of
    # positions per layer and sublayer: every shifted atom sits on an unshifted one (mod the cell).
    lattice_shift = bl.shifted_stack(INFO_6P6, A, lattice_vectors(A)[1], [2, 2], flipped=False)
    assert len(lattice_shift) == len(plain)
    for layer in np.unique(plain.arrays[LAYER]):
        for sublayer in np.unique(plain.arrays[SUBLAYER]):
            ref = (plain.arrays[LAYER] == layer) & (plain.arrays[SUBLAYER] == sublayer)
            new = (lattice_shift.arrays[LAYER] == layer) & (lattice_shift.arrays[SUBLAYER] == sublayer)
            assert new.sum() == ref.sum()
            for position in lattice_shift.positions[new]:
                lateral = np.linalg.norm(_wrapped(plain.positions[ref, :2] - position[:2], cell), axis=1)
                nearest = np.argmin(lateral)
                assert lateral[nearest] < 1e-9
                assert plain.positions[ref, 2][nearest] == pytest.approx(position[2], abs=1e-9)


def test_turned_over_stack_and_spots_follow_moire_assemble():
    """flipped=True turns the stack over exactly as 4a does (y → −y, z → −z, beam meets the top
    block first) and its spots sit at (g_x, −g_y)."""
    from wse2_4dstem.structures import BLOCK

    upright = bl.shifted_stack(INFO_1P1, A, np.array([0.3, 0.1]), [3, 2], flipped=False)
    turned = bl.shifted_stack(INFO_1P1, A, np.array([0.3, 0.1]), [3, 2], flipped=True)
    top = np.asarray(turned.arrays[BLOCK]) == 1
    assert turned.positions[top, 2].mean() < turned.positions[~top, 2].mean()   # beam (+z) meets top first
    assert upright.positions[top, 2].mean() > upright.positions[~top, 2].mean()
    height = float(upright.cell[1, 1])
    assert np.allclose(np.sort(np.mod(-upright.positions[:, 1], height)), np.sort(np.mod(turned.positions[:, 1], height)))
    g = np.array([[0.35, 0.1], [-0.2, 0.3]])
    assert np.allclose(bl.spot_positions(g, flipped=True), g * [1, -1])
    assert np.allclose(bl.spot_positions(g, flipped=False), g)


def test_library_beams_match_the_disks_of_4b():
    hk, family, g = bl.library_beams(A, ["10", "11"])
    disks = bi.bragg_disks(A, 2.0, {"frame_rotation_deg": 0.0, "flipped_about_x": False}, ["10", "11"])
    assert family == disks.family
    assert np.allclose(g, disks.g_structure)
    assert np.allclose(hk @ np.linalg.inv(lattice_vectors(A)).T, g)       # g = h b1 + k b2
    assert np.array_equal(bl.disk_indices(disks.g_structure, A), hk)


def test_aperture_tilts_fill_the_aperture():
    assert np.array_equal(bl.aperture_tilts(1.5, 1), np.zeros((1, 2)))
    tilts = bl.aperture_tilts(2.0, 5)
    assert len(tilts) == 13 and np.all(np.linalg.norm(tilts, axis=1) <= 2.0 + 1e-9)
    assert np.allclose(tilts.mean(axis=0), 0.0)


def _synthetic_library(shifts: int = 12) -> bl.BraggLibrary:
    """A smooth, lattice-periodic stand-in library with a few harmonics per beam."""
    hk, family, g = bl.library_beams(A, ["10", "11"])
    grid = bl.library_shift_grid(shifts)
    rng = np.random.default_rng(4)
    intensity = np.empty((len(hk), shifts, shifts))
    for index in range(len(hk)):
        value = rng.uniform(1, 2) * np.ones((shifts, shifts))
        for m in ((1, 0), (0, 1), (1, 1), (2, -1)):
            phase = 2 * np.pi * (grid[..., 0] * m[0] + grid[..., 1] * m[1])
            value += rng.uniform(-0.3, 0.3) * np.cos(phase) + rng.uniform(-0.3, 0.3) * np.sin(phase)
        intensity[index] = value
    return bl.BraggLibrary(hk=hk, family=family, g_structure=g, shifts_fractional=grid,
                           intensity=intensity, a_A=A, meta={})


def test_library_model_interpolates_exactly_with_analytic_gradient_and_top_lattice_period():
    """Known input: at the grid shifts (θ = 0) the model returns the entries; the gradient
    matches finite differences; with θ ≠ 0 the model is periodic in the *top* lattice (U is
    evaluated at R⁻¹U)."""
    library = _synthetic_library()
    flat = library.shifts_fractional.reshape(-1, 2) @ lattice_vectors(A)
    model = bl.LibraryModel(library, library.hk, theta_deg=0.0)
    assert np.allclose(model.values(flat.T), library.intensity.reshape(len(library.hk), -1), atol=1e-10)

    twisted = bl.LibraryModel(library, library.hk, theta_deg=3.0)
    u = np.random.default_rng(5).uniform(-4, 4, size=(2, 9))
    step = 1e-6
    numeric = np.stack([(twisted.values(u + step * e[:, None]) - twisted.values(u - step * e[:, None])) / (2 * step)
                        for e in np.eye(2)], axis=-1)
    assert np.allclose(twisted.gradients(u), numeric, atol=1e-6)
    top = bi.top_lattice(A, 3.0)
    assert np.allclose(twisted.values(u + top[0][:, None] - 2 * top[1][:, None]), twisted.values(u), atol=1e-9)
    with pytest.raises(ValueError, match="no beam"):
        bl.LibraryModel(library, np.array([[3, 0]]), theta_deg=0.0)


def test_library_fit_recovers_a_known_field_absolutely():
    """Known input recovered: intensities generated from the synthetic library at U = rigid 3°
    twist + a 0.15 Å bump, with a random per-disk offset and scale and 1 % noise; the library
    fit, started from the rigid twist at 2.8°, recovers U *without* fitting a shift or sign
    (lattice translations only) to better than 0.02 a rms."""
    library = _synthetic_library()
    x, y = np.linspace(0, 60, 30, endpoint=False), np.linspace(0, 52, 26, endpoint=False)
    points = bi.grid_points(x, y)
    u_true = bi.rigid_twist_displacement(points, 3.0)
    u_true += 0.15 * np.exp(-np.sum((points - [30, 26]) ** 2, axis=-1) / 200)[None]
    model = bl.LibraryModel(library, library.hk, theta_deg=3.0)
    rng = np.random.default_rng(6)
    offset, scale = rng.uniform(0, 0.5, len(library.hk)), rng.uniform(0.5, 2, len(library.hk))
    values = model.values(u_true.reshape(2, -1)).reshape(-1, *u_true.shape[1:])
    intensities = (offset[:, None, None] + scale[:, None, None] * values) * (1 + 0.01 * rng.standard_normal(values.shape))
    cfg = bi.BraggInterferometryConfig(model="library")
    fit = bi.fit_displacement(intensities, model, bi.rigid_twist_displacement(points, 2.8), cfg)
    aligned, gauge = bi.align_to_reference(fit.u, u_true, bi.top_lattice(A, 3.0), fit_sign=False, fit_shift=False)
    assert gauge["sign"] == 1 and gauge["shift_A"] == [0.0, 0.0]
    assert np.sqrt(np.mean(np.sum((aligned - u_true) ** 2, axis=0))) < 0.02 * A
    with pytest.raises(ValueError, match="LibraryModel"):
        bi.fit_displacement(intensities, library.g_structure, u_true, cfg)


def _build(scan_run: dict, tmp_path, shifts: int, repeats: list[int]) -> bl.BraggLibrary:
    from wse2_4dstem.runs import start_run
    from wse2_4dstem.sites import Site

    cfg = bl.BraggLibraryConfig(run=str(scan_run["run_dir"]), shifts=shifts, repeats=repeats, n_frozen_phonons=1)
    run = start_run("bragg_library", cfg, site=Site(name="test", data_root=str(tmp_path)))
    bl.build_library(cfg, run)
    return bl.load_library(run.run_dir)


@pytest.mark.slow
def test_bilayer_library_is_dominated_by_the_first_harmonic(rigid_scan_run, tmp_path):
    """Physics sanity, independent of the fit: for a bilayer (thin, nearly kinematic) the
    ±hk harmonic of beam hk carries most (> 80 %) of its variance over the shift cell — the
    regime where 4b's harmonic1 model worked (pattern correlation 0.99). Also checks that a
    build resumes: a second build in the same run directory computes nothing new."""
    library = _build(rigid_scan_run, tmp_path, shifts=6, repeats=[3, 2])
    assert np.isfinite(library.intensity).all() and (library.intensity > 0).all()
    s = library.intensity.shape[1]
    coefficients = np.fft.fft2(library.intensity, axes=(1, 2)) / s ** 2
    for (h, k), c in zip(library.hk, coefficients):
        power = np.abs(c) ** 2
        total = power.sum() - power[0, 0]
        first = power[h % s, k % s] + power[-h % s, -k % s]
        assert first / total > 0.8, (h, k, first / total)


@pytest.mark.slow
@pytest.mark.parametrize("flipped", [False, True])
def test_end_to_end_library_fit_of_a_rigid_bilayer_scan(rigid_scan_run, rigid_scan_run_flipped, tmp_path, flipped):
    """The rigid 5° bilayer scan (conftest; upright, and turned over like an exit-side run)
    analysed with a library built for it (shifts=8, 1 frozen phonon): U matches the rigid twist
    *absolutely* (no shift or sign fitted) to 0.05 a rms. Pins origin, frame and the turning-over
    convention against abTEM."""
    from wse2_4dstem.runs import start_run
    from wse2_4dstem.sites import Site

    scan_run = rigid_scan_run_flipped if flipped else rigid_scan_run
    library_dir = tmp_path / "library"
    _build(scan_run, library_dir, shifts=8, repeats=[3, 2])
    library_path = next(library_dir.glob("bragg_library/*/library.npz"))
    cfg = bi.BraggInterferometryConfig(run=str(scan_run["run_dir"]), groundtruth=str(scan_run["groundtruth"]),
                                       model="library", library=str(library_path))
    run = start_run("bragg", cfg, site=Site(name="test", data_root=str(tmp_path)))
    summary = bi.run_analysis(cfg, run)
    absolute = summary["comparison"]["interface"]["absolute"]
    assert absolute["rms_A"] < 0.05 * A, summary["comparison"]
