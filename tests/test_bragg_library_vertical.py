"""Library plane heights (4c, `vertical.source`). Each test pins them to an independent result:
chosen heights recovered, the stack builder's own geometry, or the spacing maps of 2c."""
from __future__ import annotations

import numpy as np
import pytest

from wse2_4dstem.analysis import bragg_library as bl
from wse2_4dstem.config import from_dict, load_yaml, to_dict
from wse2_4dstem.materials import load_material
from wse2_4dstem.sim.moire import VACUUM_A
from wse2_4dstem.structures import LAYER, POSITIONS_RIGID, SUBLAYER
from wse2_4dstem.structures.io import write_structure
from wse2_4dstem.structures.twisted import TwistedStackConfig, build_twisted_stack

A = 3.282
GAPS = np.array([6.60, 6.90, 6.55])
BELOW = np.array([1.60, 1.62, 1.64, 1.66])
ABOVE = np.array([1.61, 1.63, 1.65, 1.67])
PROFILE = bl.VerticalProfile(GAPS, BELOW, ABOVE)
INFO = {"n_bottom": 2, "n_top": 2, "interface": "parallel", "material": "wse2"}


def _twisted_with_heights(profile: bl.VerticalProfile, corrugation_A: float = 0.0):
    """A 5° 2+2 stack with the planes at `profile`, plus a zero-mean sinusoidal corrugation of the
    supercell on every atom of the top block (so plane means stay at the profile)."""
    atoms = build_twisted_stack(TwistedStackConfig(theta_deg=5.0, n_bottom=2, n_top=2, interface="parallel"))
    metal = 5.0 + np.concatenate([[0.0], np.cumsum(profile.gaps_A)])
    layer, sublayer = np.asarray(atoms.arrays[LAYER]), np.asarray(atoms.arrays[SUBLAYER])
    offset = np.choose(sublayer, [-profile.below_A[layer], np.zeros(len(atoms)), profile.above_A[layer]])
    fractional = np.asarray(atoms.arrays[POSITIONS_RIGID])[:, :2] @ np.linalg.inv(np.asarray(atoms.cell)[:2, :2])
    positions = atoms.get_positions()
    positions[:, 2] = metal[layer] + offset + corrugation_A * (layer >= 2) * np.sin(2 * np.pi * fractional[:, 0])
    atoms.set_positions(positions)
    return atoms


def _upright(stack):
    """A library stack with the turning-over along z undone (layer 0 lowest again)."""
    upright = stack.copy()
    positions = upright.get_positions()
    positions[:, 2] = -positions[:, 2]
    upright.set_positions(positions)
    return upright


def _assert_profile(found: bl.VerticalProfile, expected: bl.VerticalProfile, abs_tol: float = 1e-9) -> None:
    assert found.gaps_A == pytest.approx(expected.gaps_A, abs=abs_tol)
    assert found.below_A == pytest.approx(expected.below_A, abs=abs_tol)
    assert found.above_A == pytest.approx(expected.above_A, abs=abs_tol)


def test_vertical_config_defaults_to_material_heights():
    cfg = from_dict(bl.BraggLibraryConfig, load_yaml("bragg_library/default.yaml"))
    assert cfg.vertical == bl.VerticalConfig() and cfg.vertical.source == "material"
    relaxed = from_dict(bl.BraggLibraryConfig, load_yaml("bragg_library/depth_relaxed_heights.yaml"))
    assert relaxed.vertical.source == "relaxed" and relaxed.depth.profile == "groundtruth"
    with pytest.raises(KeyError, match="sourc"):
        from_dict(bl.VerticalConfig, {"sources": "relaxed"})


def test_material_source_changes_nothing():
    profile, record = bl.vertical_profile(bl.VerticalConfig(), {})
    assert profile is None and record == {"source": "material"}
    with pytest.raises(ValueError, match="unknown vertical source"):
        bl.vertical_profile(bl.VerticalConfig(source="2c"), {})


def test_profile_recovers_known_plane_heights():
    """Chosen, different heights per layer are recovered despite a corrugated top block."""
    _assert_profile(bl.vertical_profile_from_atoms(_twisted_with_heights(PROFILE, corrugation_A=0.08)), PROFILE)


def test_profile_rejects_planes_out_of_order():
    atoms = _twisted_with_heights(PROFILE)
    with pytest.raises(ValueError, match="not in order"):
        bl.vertical_profile_from_atoms(_upright(atoms))


@pytest.mark.parametrize("interface", ["parallel", "antiparallel"])
@pytest.mark.parametrize("flipped", [False, True])
def test_material_values_as_a_profile_reproduce_the_default_stack(interface, flipped):
    material = load_material("wse2")
    profile = bl.VerticalProfile(np.full(3, material.d_interlayer_A), np.full(4, material.chalcogen_height_A),
                                 np.full(4, material.chalcogen_height_A))
    info = {**INFO, "interface": interface}
    shift = np.array([0.7, -0.3])
    default = bl.shifted_stack(info, A, shift, [2, 2], flipped)
    built = bl.shifted_stack(info, A, shift, [2, 2], flipped, profile)
    assert np.allclose(built.get_positions(), default.get_positions(), rtol=0.0, atol=1e-9)
    assert np.allclose(np.asarray(built.cell), np.asarray(default.cell), rtol=0.0, atol=1e-9)
    assert np.array_equal(built.numbers, default.numbers)


@pytest.mark.parametrize("flipped", [False, True])
@pytest.mark.parametrize("kind", ["rigid", "depth"])
def test_applied_profile_is_measured_back_from_the_stack(kind, flipped):
    """Both stack types carry the profile (also turned over), keep their in-plane positions, and
    the taller stack fits its cell: no plane is wrapped across z."""
    tall = bl.VerticalProfile(GAPS + 1.5, BELOW, ABOVE)
    v, d = np.array([0.6, 0.4]), np.array([0.1, -0.05])
    weights = bl.DepthWeights(np.array([1.0, 0.3]), np.array([1.0, 0.3]), 0.5)

    def build(vertical):
        if kind == "rigid":
            return bl.shifted_stack(INFO, A, v, [2, 2], flipped, vertical)
        return bl.depth_shifted_stack(INFO, A, v, d, weights, [2, 2], flipped, vertical)

    stack, default = build(tall), build(None)
    _assert_profile(bl.vertical_profile_from_atoms(_upright(stack) if flipped else stack), tall)
    assert np.allclose(stack.get_positions()[:, :2], default.get_positions()[:, :2], rtol=0.0, atol=1e-9)
    z = stack.get_positions()[:, 2]
    assert z.min() == pytest.approx(VACUUM_A) and float(stack.cell[2, 2]) == pytest.approx(z.max() + VACUUM_A)


def test_apply_rejects_a_profile_of_another_stack():
    with pytest.raises(ValueError, match="height profile"):
        bl.shifted_stack({**INFO, "n_top": 3}, A, np.zeros(2), [2, 2], False, PROFILE)


@pytest.mark.parametrize("change", [{"n_bottom": 3}, {"n_top": 1}, {"interface": "antiparallel"}, {"material": "mos2"}])
def test_relaxed_source_rejects_another_stack(tmp_path, change):
    path = write_structure(_twisted_with_heights(PROFILE), tmp_path / "relaxed.extxyz")
    profile, record = bl.vertical_profile(bl.VerticalConfig(source="relaxed"), {"info": INFO, "structure": str(path)})
    _assert_profile(profile, PROFILE)
    assert record["source"] == "relaxed" and record["structure"] == str(path)
    with pytest.raises(ValueError, match="another stack"):
        bl.vertical_profile(bl.VerticalConfig(source="relaxed", structure=str(path)), {"info": {**INFO, **change}})


def test_relaxed_source_needs_a_readable_structure(tmp_path):
    with pytest.raises(ValueError, match="vertical.structure"):
        bl.vertical_profile(bl.VerticalConfig(source="relaxed"), {"info": INFO, "structure": ""})
    with pytest.raises(FileNotFoundError, match="vertical.structure"):
        bl.vertical_profile(bl.VerticalConfig(source="relaxed", structure=str(tmp_path / "none.extxyz")), {"info": INFO})


def test_metal_gaps_agree_with_the_2c_spacing():
    """Two routes to the same number: plane means here, one-period means of the interpolated 2c
    spacing maps there (real 6+6 at 2°: 6.7840 vs 6.7836 Å at the interface)."""
    from wse2_4dstem.groundtruth.fields import GroundTruthConfig, compute_all

    atoms = _twisted_with_heights(PROFILE, corrugation_A=0.08)
    interfaces = compute_all(atoms, GroundTruthConfig(grid_spacing_A=1.0)).meta["summary"]["depth_profile"]["interfaces"]
    assert [row["spacing_mean_A"] for row in interfaces] == pytest.approx(bl.vertical_profile_from_atoms(atoms).gaps_A, abs=2e-3)


def _fake_run(root, structure: str):
    """A 4a run directory with just what `_read_source` reads."""
    from wse2_4dstem.sim.moire import MoireFourDSTEMConfig
    from wse2_4dstem.storage import save_json

    run_dir = root / "fourdstem_moire" / "fake"
    run_dir.mkdir(parents=True)
    config = to_dict(from_dict(MoireFourDSTEMConfig, load_yaml("fourdstem_moire/small_alpha.yaml")))
    config["structure"] = structure
    save_json(run_dir / "run.json", {"config": config})
    save_json(run_dir / "summary.json", {"structure": structure, "frame": {"flipped_about_x": False},
                                         "structure_info": {**INFO, "a_used": A, "theta_actual": 5.0}})
    return run_dir


@pytest.mark.parametrize("profile", ["none", "exponential"])
def test_library_records_heights_and_refuses_a_mismatched_resume(tmp_path, monkeypatch, profile):
    """Every simulated stack carries the relaxed heights, meta records them, a resume with other
    heights raises, and a material-height library has no "vertical" key (multislice replaced)."""
    from wse2_4dstem.runs import start_run
    from wse2_4dstem.sites import Site

    seen = []

    def fake_entry(stack, material, potential, energy_eV, spots, tilts):
        seen.append(bl.vertical_profile_from_atoms(stack))
        return np.ones(len(spots))

    monkeypatch.setattr(bl, "simulate_entry", fake_entry)
    structure = write_structure(_twisted_with_heights(PROFILE), tmp_path / "relaxed.extxyz")
    run_dir = _fake_run(tmp_path, str(structure))
    depth = bl.DepthConfig(profile=profile, d_points=2)
    common = {"run": str(run_dir), "shifts": 2, "repeats": [2, 2], "n_frozen_phonons": 1, "depth": depth}
    cfg = bl.BraggLibraryConfig(**common, vertical=bl.VerticalConfig(source="relaxed"))
    run = start_run("bragg_library", cfg, site=Site(name="test", data_root=str(tmp_path / "out")))
    library = bl.build_library(cfg, run)

    assert len(seen) == (4 if profile == "none" else 16)
    for found in seen:
        _assert_profile(found, PROFILE)
    stored = bl.load_library(run.run_dir).meta["vertical"]
    assert stored["source"] == "relaxed" and stored["structure"] == str(structure) and stored["theta_deg"] == pytest.approx(5.0, abs=0.2)
    assert stored["gaps_A"] == pytest.approx(GAPS.tolist(), abs=1e-9) and library.meta["vertical"] == stored

    material = bl.BraggLibraryConfig(**common)
    with pytest.raises(ValueError, match="other plane heights"):
        bl.build_library(material, run)
    other = start_run("bragg_library", material, site=Site(name="test", data_root=str(tmp_path / "other")))
    assert "vertical" not in bl.build_library(material, other).meta
