"""Bragg interferometry (task 4b). Each test pins the analysis to an independent result:
an analytic geometry, a known input recovered, or an independent calculation (2c, abTEM)."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from wse2_4dstem.analysis import bragg_interferometry as bi
from wse2_4dstem.structures.layers import lattice_vectors

A = 3.282


@pytest.fixture(scope="module")
def rigid_bilayer():
    """Rigid 5° parallel bilayer (moiré period ≈ 37.6 Å)."""
    from wse2_4dstem.structures.twisted import TwistedStackConfig, build_twisted_stack

    return build_twisted_stack(TwistedStackConfig(theta_deg=5.0, n_bottom=1, n_top=1))


def test_config_loads_and_unknown_keys_raise():
    from wse2_4dstem.config import from_dict, load_yaml

    cfg = from_dict(bi.BraggInterferometryConfig, load_yaml("bragg/default.yaml"))
    assert cfg == bi.BraggInterferometryConfig()          # YAML and dataclass defaults agree
    with pytest.raises(KeyError, match="families"):
        from_dict(bi.BraggInterferometryConfig, {"familes": ["10"]})


@pytest.mark.parametrize("flipped", [False, True])
def test_frame_maps_match_moire_and_invert(rigid_bilayer, flipped):
    from wse2_4dstem.sim import moire

    ortho = moire.prepare_cell(rigid_bilayer)
    ortho.info["flipped_about_x"] = flipped
    points = np.random.default_rng(0).uniform(-50, 50, size=(7, 2))
    assert np.allclose(bi.to_structure(points, ortho.info), moire.to_structure_frame(points, ortho))
    assert np.allclose(bi.to_scan_frame(bi.to_structure(points, ortho.info), ortho.info), points)


def test_lattice_constant_from_the_moire_period(rigid_bilayer):
    info = {key: rigid_bilayer.info[key] for key in ("theta_actual", "moire_period_A")}
    assert bi.lattice_constant(info) == pytest.approx(float(rigid_bilayer.info["a_used"]), rel=1e-12)


@pytest.mark.parametrize("flipped", [False, True])
def test_bragg_disks_are_the_two_rotated_reciprocal_lattices(flipped):
    """|g10| = 2/(√3 a), |g11| = √3 |g10|; top = bottom rotated by θ in the structure frame;
    the bottom set is integer combinations of the reciprocal of lattice_vectors."""
    theta = 2.0
    frame = {"frame_rotation_deg": 31.0, "flipped_about_x": flipped}
    disks = bi.bragg_disks(A, theta, frame, ["10", "11"])
    g10 = 2 / (math.sqrt(3) * A)
    family = np.array(disks.family)
    norms = np.linalg.norm(disks.g_bottom, axis=1)
    assert len(family) == 12
    assert np.allclose(norms[family == "10"], g10)
    assert np.allclose(norms[family == "11"], math.sqrt(3) * g10)
    assert np.allclose(bi.to_structure(disks.g_bottom, frame), disks.g_structure)
    assert np.allclose(bi.to_structure(disks.g_top, frame), disks.g_structure @ bi.rotation(theta).T)
    angles = np.degrees(np.arctan2(np.cross(disks.g_bottom, disks.g_top),
                                   np.einsum("ij,ij->i", disks.g_bottom, disks.g_top)))
    assert np.allclose(angles, -theta if flipped else theta)   # a mirror reverses the twist sense
    reciprocal = np.linalg.inv(lattice_vectors(A)).T            # rows b1, b2 with a_i·b_j = δ_ij
    integer = np.linalg.solve(reciprocal.T, disks.g_structure.T).T
    assert np.allclose(integer, np.round(integer), atol=1e-9)


def test_overlap_mask_area_is_the_lens_area():
    """Area of the overlap mask on a fine k-grid ≈ analytic lens area of two circles of
    radius r at distance d: 2r²·acos(d/2r) − (d/2)·√(4r² − d²)."""
    r, d = 0.04, 0.03
    disks = bi.DiskSet(family=["10"], g_bottom=np.array([[0.30, 0.0]]),
                       g_top=np.array([[0.30, d]]), g_structure=np.array([[0.30, 0.0]]))
    k = np.linspace(-0.5, 0.5, 2001)
    mask = bi.disk_masks(disks, k, k, r, "overlap")[0]
    lens = 2 * r**2 * math.acos(d / (2 * r)) - (d / 2) * math.sqrt(4 * r**2 - d**2)
    assert mask.sum() * (k[1] - k[0]) ** 2 == pytest.approx(lens, rel=0.01)
    union = bi.disk_masks(disks, k, k, r, "union")[0]
    assert union.sum() * (k[1] - k[0]) ** 2 == pytest.approx(2 * math.pi * r**2 - lens, rel=0.01)
    with pytest.raises(ValueError, match="overlap"):
        bi.disk_masks(disks, k, k, d / 3, "overlap")
    background = bi.background_masks(disks, k, k, r, "overlap")[0]
    assert background.sum() == pytest.approx(mask.sum(), rel=0.02) and not (background & mask).any()


def test_integrate_disks_sums_the_masked_pixels():
    rng = np.random.default_rng(3)
    patterns = rng.random((4, 3, 9, 8)).astype(np.float32)
    masks = rng.random((2, 9, 8)) > 0.5
    expected = np.array([[[patterns[i, j][m].sum() for j in range(3)] for i in range(4)] for m in masks])
    assert np.allclose(bi.integrate_disks(patterns, masks), expected, rtol=1e-6)


@pytest.mark.parametrize("model", ["harmonic1", "cos2"])
def test_fit_recovers_a_known_displacement_field(model):
    """Synthetic I_g from a smooth U (rigid 3° twist + a 0.15 Å reconstruction-like bump) with
    random A, B, C (C = 0 for cos2) and 1 % noise; started from a rigid twist at the wrong angle
    (2.8°) and origin, the fit, aligned to the input, recovers U to better than 0.02 a rms."""
    rng = np.random.default_rng(0)
    x, y = np.linspace(0, 60, 30, endpoint=False), np.linspace(0, 52, 26, endpoint=False)
    points = bi.grid_points(x, y)
    u_true = bi.rigid_twist_displacement(points, 3.0)
    u_true += 0.15 * np.exp(-np.sum((points - [30, 26]) ** 2, axis=-1) / 200)[None]
    frame = {"frame_rotation_deg": 0.0, "flipped_about_x": False}
    g = bi.bragg_disks(A, 3.0, frame, ["10", "11"]).g_top
    phase = 2 * np.pi * np.einsum("nk,kxy->nxy", g, u_true)
    params = np.column_stack([rng.uniform(1, 2, len(g)), rng.uniform(0.3, 0.8, len(g)),
                              rng.uniform(-0.5, 0.5, len(g)) if model == "harmonic1" else np.zeros(len(g))])
    intensities = (params[:, :1, None] + params[:, 1:2, None] * np.cos(phase)
                   + params[:, 2:3, None] * np.sin(phase))
    intensities *= 1 + 0.01 * rng.standard_normal(intensities.shape)
    start = bi.rigid_twist_displacement(points, 2.8, origin=(7.0, -4.0))
    fit = bi.fit_displacement(intensities, g, start, bi.BraggInterferometryConfig(model=model))
    aligned, _ = bi.align_to_reference(fit.u, u_true, bi.top_lattice(A, 3.0))
    assert np.sqrt(np.mean(np.sum((aligned - u_true) ** 2, axis=0))) < 0.02 * A
    assert np.sqrt(np.mean(fit.residual ** 2)) < 0.02                    # the 1 % noise, roughly


def test_align_to_reference_undoes_sign_shift_and_lattice_translation():
    rng = np.random.default_rng(1)
    reference = rng.normal(scale=0.5, size=(2, 8, 7))
    lattice = bi.top_lattice(A, 2.0)
    translation = 2 * lattice[0] - lattice[1]
    shifted = -(reference + np.array([0.4, -0.2])[:, None, None]) + translation[:, None, None]
    aligned, gauge = bi.align_to_reference(shifted, reference, lattice)
    assert gauge["sign"] == -1
    assert np.allclose(aligned, reference, atol=1e-9)
    assert gauge["rms_A"] < 1e-9


def _groundtruth(atoms):
    from wse2_4dstem.groundtruth.fields import GroundTruthConfig, compute_all

    return compute_all(atoms, GroundTruthConfig(grid_spacing_A=1.0))


def test_groundtruth_of_shifted_blocks_is_rigid_twist_plus_the_shifts(rigid_bilayer):
    """Known input: move the top block by t_t and the bottom one by t_b (positions_rigid kept),
    so 2c sees uniform displacements; U = (R − 1) r + t_t − R t_b at any point, inside or
    outside the cell."""
    from wse2_4dstem.structures import BLOCK

    atoms = rigid_bilayer.copy()
    t_top, t_bottom = np.array([0.31, -0.17]), np.array([-0.12, 0.08])
    block = np.asarray(atoms.arrays[BLOCK])
    positions = atoms.get_positions()
    positions[block == 1, :2] += t_top
    positions[block == 0, :2] += t_bottom
    atoms.set_positions(positions)
    maps = _groundtruth(atoms)

    theta = float(atoms.info["theta_actual"])
    points = np.random.default_rng(2).uniform(-60, 90, size=(5, 4, 2))
    expected = (np.moveaxis(bi.rigid_twist_displacement(points, theta), 0, -1)
                + t_top - t_bottom @ bi.rotation(theta).T)
    references = bi.groundtruth_displacements(maps, points)
    for reference in references.values():
        assert np.allclose(np.moveaxis(reference, 0, -1), expected, atol=1e-6)


def test_rigid_twist_has_the_sign_of_the_2c_registry(rigid_bilayer):
    """Independent calculation: 2c's stacking field (nearest upper metal site of each lower one)
    changes between points 3 Å apart by (R − 1)Δr, not (1 − R)Δr — this pins the sense of
    `rigid_twist_displacement` (and so of the whole reference)."""
    maps = _groundtruth(rigid_bilayer)
    theta = float(rigid_bilayer.info["theta_actual"])
    registry = np.moveaxis(maps.fields["stacking"][0], 0, -1) @ lattice_vectors(float(rigid_bilayer.info["a_used"]))
    lower = np.asarray(lattice_vectors(float(rigid_bilayer.info["a_used"])))
    for axis, delta in ((1, np.array([3.0, 0.0])), (0, np.array([0.0, 3.0]))):   # registry is [y, x]
        step = 3                                                                  # 3 grid points of 1 Å
        difference = np.take(registry, range(step, registry.shape[axis]), axis=axis) \
            - np.take(registry, range(registry.shape[axis] - step), axis=axis)
        fractional = difference.reshape(-1, 2) @ np.linalg.inv(lower)
        difference = (fractional - np.round(fractional)) @ lower
        expected = np.moveaxis(bi.rigid_twist_displacement(delta, theta), 0, -1)
        assert np.median(np.linalg.norm(difference - expected, axis=1)) < 0.03
        assert np.median(np.linalg.norm(difference + expected, axis=1)) > 0.3


@pytest.mark.slow
def test_end_to_end_on_a_rigid_bilayer_scan(rigid_bilayer, tmp_path):
    """Multislice 4D-STEM scan of the rigid 5° bilayer (no membrane, 1 frozen phonon, coarse) →
    zarr → `load_scan` → `run_analysis` with its 2c maps. The predicted disks must be bright
    and the fit must stay on the rigid twist; refitted from a start at the wrong angle (4°) it
    must find it again. Catches frame/sign conventions of abTEM's k axes that synthetic data can't."""
    from wse2_4dstem.cli import apply_overrides
    from wse2_4dstem.config import from_dict, load_yaml, to_dict
    from wse2_4dstem.groundtruth.fields import save_maps
    from wse2_4dstem.materials import load_material
    from wse2_4dstem.runs import start_run
    from wse2_4dstem.sim import fourdstem, moire
    from wse2_4dstem.sites import Site
    from wse2_4dstem.storage import save_json, save_zarr

    cfg = from_dict(moire.MoireFourDSTEMConfig, apply_overrides(load_yaml("fourdstem_moire/small_alpha.yaml"), [
        "potential.sampling_A=0.1", "potential.slicing=1.0", "potential.n_frozen_phonons=1",
        "probe.semiangle_mrad=2.5", "scan.step_A=3.0", "detector.max_angle_mrad=40"]))
    cell = moire.assemble(moire.prepare_cell(rigid_bilayer), None)
    start, end, gpts = moire.scan_region(cell, cfg)
    patterns = fourdstem.simulate_scan(cell, load_material("wse2"), cfg, start, end, gpts)

    run_dir = tmp_path / "fourdstem_moire" / "rigid"
    save_zarr(patterns, run_dir / "patterns.zarr")
    save_json(run_dir / "run.json", {"config": to_dict(cfg)})
    save_json(run_dir / "summary.json", {
        "structure": "",
        "structure_info": {key: rigid_bilayer.info[key] for key in ("n_bottom", "n_top", "theta_actual", "moire_period_A")},
        "frame": {key: cell.info[key] for key in ("frame_rotation_deg", "orthogonalisation_shear", "flipped_about_x")}})
    save_maps(_groundtruth(rigid_bilayer), tmp_path / "groundtruth.npz")

    analysis_cfg = bi.BraggInterferometryConfig(run=str(run_dir), groundtruth=str(tmp_path / "groundtruth.npz"))
    run = start_run("bragg", analysis_cfg, site=Site(name="test", data_root=str(tmp_path)))
    summary = bi.run_analysis(analysis_cfg, run)
    assert min(disk["disk_over_background"] for disk in summary["disks"]) > 5
    assert summary["comparison"]["interface"]["rms_A"] < 0.05 * A

    fit = bi.load_fit(run.run_dir / "bragg_fit.npz")
    scan_points = bi.grid_points(fit["x"], fit["y"])
    frame = json.loads(json.dumps(summary))   # plain copy
    wrong = bi.rigid_twist_displacement(bi.to_structure(scan_points, cell.info), 4.0)
    wrong_scan = np.moveaxis(bi.to_scan_frame(np.moveaxis(wrong, 0, -1), cell.info), -1, 0)
    refit = bi.fit_displacement(fit["intensity"], fit["g_top"], wrong_scan, bi.BraggInterferometryConfig())
    refit_structure = np.moveaxis(bi.to_structure(np.moveaxis(refit.u, 0, -1), cell.info), -1, 0)
    reference = fit["u_groundtruth__interface"]
    aligned, _ = bi.align_to_reference(refit_structure, reference, bi.top_lattice(frame["a_A"], frame["theta_deg"]))
    assert np.sqrt(np.mean(np.sum((aligned - reference) ** 2, axis=0))) < 0.05 * A
