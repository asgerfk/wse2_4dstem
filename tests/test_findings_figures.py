"""Findings figures. The numerical helpers are pinned to known fields and to the stored comparison;
the figures are drawn from a small synthetic results tree."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from wse2_4dstem.analysis import bragg_interferometry as bi
from wse2_4dstem.analysis import bragg_library as bl
from wse2_4dstem.analysis import disk_maps as dm
from wse2_4dstem.config import from_dict, load_yaml
from wse2_4dstem.plotting import findings as ff
from wse2_4dstem.structures.layers import lattice_vectors

A, THETA = 3.2889, 2.0
FRAME = {"frame_rotation_deg": 0.0, "flipped_about_x": False}
STAMP = "20260101-000000"


def _field(nx: int = 14, ny: int = 12) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Scan axes, rigid twist and a known smooth reconstruction (2, nx, ny)."""
    x, y = np.linspace(0, 90, nx), np.linspace(0, 80, ny)
    points = bi.grid_points(x, y)
    rigid = bi.rigid_twist_displacement(points, THETA)
    part = 0.12 * np.stack([np.sin(2 * np.pi * points[..., 0] / 90), np.cos(2 * np.pi * points[..., 1] / 80)])
    return x, y, rigid, part


def _library() -> bl.BraggLibrary:
    hk, family, g = bl.library_beams(A, ["10", "11"])
    grid = bl.library_shift_grid(8)
    phase = 2 * np.pi * (hk[:, 0, None, None] * grid[..., 0] + hk[:, 1, None, None] * grid[..., 1])
    return bl.BraggLibrary(hk=hk, family=family, g_structure=g, shifts_fractional=grid,
                           intensity=1.0 + 0.3 * np.cos(phase), a_A=A, meta={"schema_version": 2})


def test_config_file_matches_the_defaults():
    cfg = from_dict(ff.FindingsConfig, load_yaml("findings/default.yaml"))
    assert cfg == ff.FindingsConfig()
    assert list(cfg.model_steps.values()) == ["", "_lib", "_libdepth", "_libheights"]
    assert set(cfg.figures) == set(ff.FIGURES) and set(cfg.alphas) == set(ff.ALPHA_COLOURS)
    with pytest.raises(KeyError, match="map_alpha"):
        from_dict(ff.FindingsConfig, {"map_alpha_mrad": 2})


@pytest.mark.parametrize("change, message", [({"figures": ["nope"]}, "unknown figures"),
                                             ({"formats": ["gif"]}, "formats"), ({"formats": []}, "formats"),
                                             ({"map_alpha": "a3"}, "map_alpha"), ({"low_registry_A": 0.0}, "low_registry"),
                                             ({"untwisted_stackings": ["AA"]}, "untwisted"),
                                             ({"map_stacking": "XM", "untwisted_stackings": ["MX"]}, "map_stacking")])
def test_invalid_config_raises(change, message):
    with pytest.raises(ValueError, match=message):
        ff.validate_config(ff.FindingsConfig(**change))


def test_find_run_matches_the_exact_stem_and_takes_the_newest(tmp_path):
    for name in ("case_a1_20260101-000000", "case_a1_20260102-000000", "case_a1p5_20260103-000000",
                 "case_a1_nomem_20260104-000000"):
        (tmp_path / "bragg" / name).mkdir(parents=True)
    assert ff.find_run(tmp_path, "bragg", "case_a1").name == "case_a1_20260102-000000"
    assert ff.find_run(tmp_path, "bragg", "case_a2", required=False) is None
    with pytest.raises(FileNotFoundError, match="case_a2"):
        ff.find_run(tmp_path, "bragg", "case_a2")


@pytest.mark.parametrize("arguments, expected", [
    (("6p6", "2deg", "a2", False, "_libdepth"), "par_6p6_2deg_sub0p2_a2_nomem_libdepth"),
    (("1p1", "3deg", "a1p5", True, "_lib"), "par_1p1_3deg_sub0p2_a1p5_lib"),
    (("6p6", "2deg", "a1", True, ""), "par_6p6_2deg_sub0p2_a1")])
def test_fit_stem_reproduces_the_real_run_names(arguments, expected):
    assert ff.fit_stem(*arguments) == expected


def test_registry_distance_at_known_sites():
    """0 at metal-over-metal and at any top-lattice vector, a/√3 at the hollow site."""
    basis = lattice_vectors(A)
    rotation = bi.rotation(THETA)
    sites = np.array([[0.0, 0.0], basis[0], basis[0] + 2 * basis[1], (basis[0] + basis[1]) / 3]) @ rotation.T
    distance = ff.registry_distance(sites.T, A, THETA)
    assert distance[:3] == pytest.approx(0.0, abs=1e-9)
    assert distance[3] == pytest.approx(A / math.sqrt(3.0), rel=1e-9)


def test_metrics_of_a_known_field():
    """A fit equal to c × the true reconstruction has correlation 1 and slope c; a top-lattice
    vector changes nothing; a field rotated by 90° has correlation 0."""
    _, _, rigid, part = _field()
    truth = rigid + part
    scaled = ff.reconstruction_metrics(rigid + 1.3 * part, truth, rigid, A, THETA, 0.8)
    assert scaled["correlation"] == pytest.approx(1.0, abs=1e-9) and scaled["slope"] == pytest.approx(1.3, abs=1e-9)
    vector = bi.top_lattice(A, THETA)[0][:, None, None]
    moved = ff.reconstruction_metrics(rigid + 1.3 * part + vector, truth, rigid, A, THETA, 0.8)
    assert moved["rms_A"] == pytest.approx(scaled["rms_A"], abs=1e-9) and moved["slope"] == pytest.approx(1.3, abs=1e-9)
    centred = part - part.reshape(2, -1).mean(axis=1)[:, None, None]
    rotated = np.stack([-centred[1], centred[0]])
    assert ff.reconstruction_metrics(rigid + part.mean(axis=(1, 2), keepdims=True) + rotated, truth, rigid, A, THETA,
                                     0.8)["correlation"] == pytest.approx(0.0, abs=1e-9)


def test_metrics_reuse_the_stored_comparison():
    _, _, rigid, part = _field()
    truth, fit = rigid + part, rigid + 0.8 * part + 0.01
    numbers = ff.reconstruction_metrics(fit, truth, rigid, A, THETA, 0.8)
    reference = bi.compare(fit, truth, rigid, A)
    for key, value in reference.items():
        assert numbers[key] == pytest.approx(value, rel=1e-9)


def test_low_registry_share_of_a_known_error():
    """All error placed at known near-U = 0 positions gives share 1 and their true area."""
    _, _, rigid, part = _field(40, 36)
    truth = rigid + part
    near = ff.registry_distance(truth, A, THETA) < 0.8
    assert 0 < near.mean() < 1
    numbers = ff.reconstruction_metrics(truth + 0.05 * near[None], truth, rigid, A, THETA, 0.8)
    assert numbers["low_registry_area"] == pytest.approx(float(near.mean()))
    assert numbers["low_registry_error_share"] == pytest.approx(1.0)


def test_residual_at_truth_vanishes_for_data_from_the_model(tmp_path):
    library = _library()
    path = bl.save_library(library, tmp_path / "library.npz")
    _, _, rigid, part = _field()
    truth = rigid + part
    disks = bi.bragg_disks(A, THETA, FRAME, ["10", "11"])
    model = bl.LibraryModel(library, bl.disk_indices(disks.g_structure, A), THETA)
    values = model.values(truth.reshape(2, -1)).reshape(12, *truth.shape[1:])
    scale = np.linspace(0.5, 2.0, 12)[:, None, None]
    fit = {"intensity": 0.2 + scale * values, "u_groundtruth__interface": truth,
           "meta": {"a_A": A, "theta_deg": THETA, "config": {"families": ["10", "11"]}}}
    assert ff.residual_at_truth(fit, path, FRAME) == pytest.approx(0.0, abs=1e-9)
    assert ff.residual_at_truth({**fit, "u_groundtruth__interface": rigid}, path, FRAME) > 0.01


def test_membrane_correlations():
    rng = np.random.default_rng(1)
    first = rng.normal(size=(12, 8, 7))
    family = np.array(["10"] * 6 + ["11"] * 6)
    case = {"intensity": first, "g_top": np.ones((12, 2)), "family": family}
    same = ff.membrane_correlations({**case, "intensity": 3 * first + 1}, case)
    assert set(same) == {"10", "11"} and np.allclose(np.concatenate(list(same.values())), 1.0)
    with pytest.raises(ValueError, match="same disks"):
        ff.membrane_correlations({**case, "g_top": np.zeros((12, 2))}, case)


@pytest.fixture(scope="module")
def results_tree(tmp_path_factory):
    """A small results directory: fits for every case and model step except `_libheights`, one
    rigid library, a 4a summary, and a 2+2 relaxed structure with depth weights (1, 0.3)."""
    from wse2_4dstem.groundtruth.fields import GroundTruthConfig, compute_all, save_maps
    from wse2_4dstem.storage import save_json
    from wse2_4dstem.structures import LAYER, POSITIONS_RIGID
    from wse2_4dstem.structures.io import write_structure
    from wse2_4dstem.structures.twisted import TwistedStackConfig, build_twisted_stack

    root = tmp_path_factory.mktemp("results")
    library = _library()
    bl.save_library(library, root / "bragg_library" / "lib_rigid" / "library.npz")
    save_json_path = root / "fourdstem_moire" / "scan"
    save_json_path.mkdir(parents=True)
    save_json(save_json_path / "summary.json", {"frame": FRAME})

    x, y, rigid, part = _field()
    truth = rigid + part
    disks = bi.bragg_disks(A, THETA, FRAME, ["10", "11"])
    model = bl.LibraryModel(library, bl.disk_indices(disks.g_structure, A), THETA)
    clean = model.values(truth.reshape(2, -1)).reshape(12, *truth.shape[1:])
    rng = np.random.default_rng(0)
    for stack in ("1p1", "6p6"):
        for alpha in ("a1", "a1p5", "a2"):
            for membrane in (False, True):
                intensity = clean + rng.normal(0.0, 0.08 if membrane else 0.01, clean.shape)
                for suffix in ("", "_lib", "_libdepth"):
                    interface: dict = {"error_over_reconstruction": 0.5}
                    meta = {"a_A": A, "theta_deg": THETA, "config": {"families": ["10", "11"]},
                            "run": "/work3/data/fourdstem_moire/scan", "library": None}
                    arrays = {"x": x, "y": y, "family": np.asarray(disks.family), "g_top": disks.g_top,
                              "intensity": intensity, "u_rigid_structure": rigid, "u_groundtruth__interface": truth}
                    if suffix:
                        interface["absolute"] = {"error_over_reconstruction": 0.4}
                        meta["library"] = {"path": "/work3/data/bragg_library/lib_rigid/library.npz"}
                        arrays["u_absolute__interface"] = rigid + 0.9 * part
                    if suffix == "_libdepth":
                        interface["residual_at_reference"] = 0.1
                        meta["library"] = {"path": "/work3/data/bragg_library/not_here/library.npz"}
                    meta["comparison"] = {"interface": interface}
                    directory = root / "bragg" / f"{ff.fit_stem(stack, '2deg', alpha, membrane, suffix)}_{STAMP}"
                    directory.mkdir(parents=True)
                    np.savez(directory / "bragg_fit.npz", meta=json.dumps(meta), **arrays)

    atoms = build_twisted_stack(TwistedStackConfig(theta_deg=5.0, n_bottom=2, n_top=2, interface="parallel"))
    flat = np.asarray(atoms.arrays[POSITIONS_RIGID])[:, :2]
    displacement = 0.12 * np.sin(2 * np.pi * flat @ np.linalg.inv(np.asarray(atoms.cell)[:2, :2]))
    layer = np.asarray(atoms.arrays[LAYER])
    weight = np.array([1.0, 0.3])[np.where(layer >= 2, layer - 2, 1 - layer)] * np.where(layer >= 2, 1.0, -1.0)
    positions = atoms.get_positions()
    positions[:, :2] += weight[:, None] * displacement
    atoms.set_positions(positions)
    write_structure(atoms, root / "relax" / f"par_6p6_2deg_sub0p2_{STAMP}" / "relaxed.extxyz")
    save_maps(compute_all(atoms, GroundTruthConfig(grid_spacing_A=1.5)),
              root / "groundtruth" / f"depth_case_{STAMP}" / "groundtruth.npz")

    # untwisted references: MX only, at the default map α, so 2H and XM stay "not run"
    write_structure(atoms, root / "relax" / f"{ff.untwisted_stem('MX', '6p6', '2deg')}_{STAMP}" / "relaxed.extxyz")
    for stack in ("1p1", "6p6"):
        for membrane in (False, True):
            flat = 1.0 + rng.normal(0.0, 0.02 if membrane else 0.001, clean.shape)
            maps = dm.DiskMaps(x=x, y=y, family=list(disks.family), g_bottom=disks.g_bottom, intensity=flat, meta={})
            dm.save_disk_maps(maps, root / "disk_maps" / f"{ff.untwisted_stem('MX', stack, '2deg', 'a2', membrane)}_{STAMP}"
                              / "disk_maps.npz")
    return root


def test_model_ladder_leaves_out_missing_steps(results_tree):
    """Without `_libheights` fits the step is absent; the rest are complete, the residual comes
    from the stored value, the local library, or stays None; harmonic points are gauge-fitted."""
    rows = ff.ladder_rows(ff.FindingsConfig(results=str(results_tree)))
    steps = {row["step"] for row in rows}
    assert "depth + relaxed heights" not in steps
    assert steps == {"first harmonic", "rigid library", "depth library", ff.REFERENCE_STEP}
    assert len(rows) == 4 * 3 * 2
    by_step = {step: [row for row in rows if row["step"] == step] for step in steps}
    assert all(row["gauge_fitted"] and row["residual_at_truth"] is None for row in by_step["first harmonic"])
    assert all(row["residual_at_truth"] == pytest.approx(0.1) for row in by_step["depth library"])
    assert all(row["residual_at_truth"] > 0 and not row["gauge_fitted"] for row in by_step["rigid library"])


def test_untwisted_run_names():
    assert ff.untwisted_stem("MX", "6p6", "2deg") == "untw_MX_6p6_cell2deg_sub0p2"
    assert ff.untwisted_stem("2H", "1p1", "2deg", "a1p5", True) == "untw_2H_1p1_cell2deg_sub0p2_a1p5"
    assert ff.untwisted_stem("XM", "6p6", "2deg", "a2", False) == "untw_XM_6p6_cell2deg_sub0p2_a2_nomem"


def test_contrast_rows_leave_out_references_that_were_not_run(results_tree):
    """Twisted and MX exist in the tree, 2H and XM do not; the MX maps have their known noise."""
    rows = ff.contrast_rows(ff.FindingsConfig(results=str(results_tree)))
    assert {row["case"] for row in rows} == {"twisted", "MX"}
    assert len(rows) == 2 * 2 * 2 * 2                                  # stack, membrane, family, case
    free = [row for row in rows if row["case"] == "MX" and not row["membrane"]]
    assert all(np.allclose(row["contrast"], 0.001, atol=3e-4) for row in free)
    alone = ff.contrast_rows(ff.FindingsConfig(results=str(results_tree), untwisted_stackings=["2H"], map_stacking="2H"))
    assert {row["case"] for row in alone} == {"twisted"}


@pytest.mark.slow
def test_every_figure_writes_its_files(results_tree, tmp_path):
    from wse2_4dstem.runs import start_run
    from wse2_4dstem.sites import Site

    cfg = ff.FindingsConfig(results=str(results_tree), formats=["png"],
                            depth_runs={"5° (test)": "depth_case"})
    written = ff.make_figures(cfg, start_run("figures", cfg, site=Site(name="test", data_root=str(tmp_path))))
    assert [path.name for path in written] == [f"{index + 1:02d}_{name}.png" for index, name in enumerate(ff.DEFAULT_FIGURES)]
    assert all(path.stat().st_size > 1000 for path in written)
