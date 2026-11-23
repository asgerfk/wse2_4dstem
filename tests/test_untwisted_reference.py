"""Untwisted reference stacks and disk maps. Each test pins them to an independent result: the
atoms over atoms, the pristine 2H builder, the force-field check's stackings, the twisted builder,
known contrast values, 4b's stored intensities, or an abTEM scan."""
from __future__ import annotations

import numpy as np
import pytest

from wse2_4dstem.analysis import bragg_interferometry as bi
from wse2_4dstem.analysis import disk_maps as dm
from wse2_4dstem.config import from_dict, load_yaml
from wse2_4dstem.materials import load_material
from wse2_4dstem.sim import moire
from wse2_4dstem.structures import BLOCK, LAYER, SUBLAYER
from wse2_4dstem.structures import untwisted as ut
from wse2_4dstem.structures.layers import lattice_vectors
from wse2_4dstem.structures.twisted import TwistedStackConfig, build_twisted_stack

A = 3.2889


def _stack(stacking: str = "MX", n: int = 2, theta: float = 5.0):
    return ut.build_untwisted_stack(ut.UntwistedStackConfig(n_bottom=n, n_top=n, stacking=stacking, cell_theta_deg=theta,
                                                            a_A=A, a_from_forcefield=None))


def test_configs_match_the_defaults_and_unknown_keys_raise():
    assert from_dict(ut.UntwistedStackConfig, load_yaml("untwisted/default.yaml")) == ut.UntwistedStackConfig()
    assert from_dict(dm.DiskMapsConfig, load_yaml("disk_maps/default.yaml")) == dm.DiskMapsConfig()
    with pytest.raises(KeyError, match="stacking"):
        from_dict(ut.UntwistedStackConfig, {"stackings": "MX"})


@pytest.mark.parametrize("change, message", [({"stacking": "AA"}, "unknown stacking"), ({"n_top": 0}, "at least one"),
                                             ({"cell_theta_deg": 0.0}, "cell_theta_deg")])
def test_invalid_config_raises(change, message):
    with pytest.raises(ValueError, match=message):
        ut.validate_config(ut.UntwistedStackConfig(**change))


@pytest.mark.parametrize("stacking", ut.STACKINGS)
@pytest.mark.parametrize("n", [1, 2, 3, 6])
def test_registry_is_atom_over_atom_for_odd_and_even_n(stacking, n):
    """The shift changes with the orientation of the lower interface layer; the atoms over atoms
    (read back from the positions alone) do not."""
    atoms = _stack(stacking, n)
    assert ut.measure_stacking(atoms) == stacking
    assert atoms.info["theta_actual"] == 0.0 and atoms.info["stacking"] == stacking
    assert atoms.info["interface"] == ("antiparallel" if stacking == "2H" else "parallel")


def test_shift_follows_the_lower_layer_orientation():
    assert ut.stacking_registry("MX", 1)[1] == pytest.approx((1 / 3, 1 / 3))
    assert ut.stacking_registry("MX", 2)[1] == pytest.approx((2 / 3, 2 / 3))
    assert ut.stacking_registry("XM", 1)[1] == pytest.approx((2 / 3, 2 / 3))
    assert ut.stacking_registry("XM", 2)[1] == pytest.approx((1 / 3, 1 / 3))


@pytest.mark.parametrize("n", [1, 2, 3])
def test_2h_reference_is_one_continuous_crystal(n):
    """N+N 2H has the sites and heights of a pristine 2N-layer 2H crystal, layer by layer."""
    from wse2_4dstem.structures.stacks import build_2h_stack

    atoms = _stack("2H", n)
    crystal = build_2h_stack(2 * n, load_material("wse2"), a=A, vacuum_A=20.0)
    inverse = np.linalg.inv(lattice_vectors(A))
    for layer in range(2 * n):
        for sublayer in range(3):
            site = crystal.positions[(crystal.arrays[LAYER] == layer) & (crystal.arrays[SUBLAYER] == sublayer)][0]
            chosen = atoms.positions[(atoms.arrays[LAYER] == layer) & (atoms.arrays[SUBLAYER] == sublayer)]
            fractional = (chosen[:, :2] - site[:2]) @ inverse
            assert np.allclose(fractional, np.round(fractional), atol=1e-7)
            assert np.allclose(chosen[:, 2], site[2], atol=1e-9)


@pytest.mark.parametrize("name, stacking", [("parallel_MX", "MX"), ("parallel_XM", "XM"), ("antiparallel_2H", "2H")])
def test_high_symmetry_bilayers_agree(name, stacking):
    """The force-field check builds these bilayers independently."""
    from wse2_4dstem.relax.validation import STACKINGS, high_symmetry_bilayers

    bilayer = high_symmetry_bilayers(load_material("wse2"), A)[name]
    assert ut.measure_stacking(bilayer) == stacking
    interface, shift = ut.stacking_registry(stacking, 1)
    assert interface == STACKINGS[name][0] and shift == pytest.approx(STACKINGS[name][2])


def test_measure_stacking_rejects_other_registries():
    from wse2_4dstem.relax.validation import high_symmetry_bilayers

    with pytest.raises(ValueError, match="none of"):
        ut.measure_stacking(high_symmetry_bilayers(load_material("wse2"), A)["parallel_AA"])


def test_cell_and_bottom_block_match_the_twisted_structure():
    atoms = _stack("MX", 2)
    twisted = build_twisted_stack(TwistedStackConfig(theta_deg=5.0, n_bottom=2, n_top=2, interface="parallel", a_A=A))
    assert np.allclose(np.asarray(atoms.cell), np.asarray(twisted.cell), atol=1e-9) and len(atoms) == len(twisted)
    assert atoms.info["m"] == twisted.info["m"] and atoms.info["moire_period_A"] == pytest.approx(twisted.info["moire_period_A"])
    bottom = np.asarray(atoms.arrays[BLOCK]) == 0
    assert np.array_equal(bottom, np.asarray(twisted.arrays[BLOCK]) == 0)
    assert np.allclose(atoms.positions[bottom], twisted.positions[bottom], atol=1e-9)


def test_scan_grid_frame_and_membrane_match_the_twisted_run():
    membrane = moire.MembraneConfig(thickness_A=20.0, side="exit")
    twisted = build_twisted_stack(TwistedStackConfig(theta_deg=5.0, n_bottom=2, n_top=2, interface="parallel", a_A=A))
    first, second = (moire.assemble(moire.prepare_cell(atoms), membrane) for atoms in (_stack("MX", 2), twisted))
    assert np.allclose(np.asarray(first.cell), np.asarray(second.cell), atol=1e-9)
    assert first.info["frame_rotation_deg"] == pytest.approx(second.info["frame_rotation_deg"])
    cfg = moire.MoireFourDSTEMConfig()
    assert moire.scan_region(first, cfg) == moire.scan_region(second, cfg)
    outer = (np.asarray(first.arrays[LAYER]) == moire.LAYER_MEMBRANE, np.asarray(second.arrays[LAYER]) == moire.LAYER_MEMBRANE)
    assert outer[0].sum() == outer[1].sum() > 0
    assert np.allclose(first.positions[outer[0], :2], second.positions[outer[1], :2], atol=1e-9)


def test_contrast_of_known_maps():
    """A flat map has contrast 0; 1 + m·cos over whole periods has m/√2."""
    phase = 2 * np.pi * np.arange(40) / 40
    wave = 1.0 + 0.3 * np.cos(phase)[:, None] * np.ones((40, 10))
    stats = dm.contrast_statistics(np.stack([np.ones((40, 10)), wave]), ["10", "11"])
    assert stats["10"]["per_disk"] == pytest.approx([0.0], abs=1e-12)
    assert stats["11"]["mean"] == pytest.approx(0.3 / np.sqrt(2), rel=1e-9)
    with pytest.raises(ValueError, match="positive"):
        dm.contrast_statistics(np.zeros((1, 3, 3)), ["10"])


def test_disk_maps_roundtrip(tmp_path):
    maps = dm.DiskMaps(x=np.arange(3.0), y=np.arange(2.0), family=["10", "11"], g_bottom=np.ones((2, 2)),
                       intensity=np.ones((2, 3, 2)), meta={"schema_version": dm.DISK_MAPS_SCHEMA_VERSION})
    path = dm.save_disk_maps(maps, tmp_path / "run" / "disk_maps.npz")
    for source in (path, path.parent):
        back = dm.load_disk_maps(source)
        assert back.family == maps.family and back.meta == maps.meta and np.array_equal(back.intensity, maps.intensity)


def test_lattice_constant_needs_a_used_at_zero_twist():
    assert bi.lattice_constant({"a_used": A, "theta_actual": 0.0}) == A
    with pytest.raises(ValueError, match="a_used"):
        bi.lattice_constant({"theta_actual": 0.0, "moire_period_A": 94.0})


@pytest.mark.slow
def test_disk_maps_equal_the_4b_intensities(rigid_scan_run, tmp_path):
    """On the conftest rigid scan, 04d returns exactly the `intensity` that 4b stores."""
    from wse2_4dstem.runs import start_run
    from wse2_4dstem.sites import Site

    analysis = bi.BraggInterferometryConfig(run=str(rigid_scan_run["run_dir"]))
    bi.run_analysis(analysis, run := start_run("bragg", analysis, site=Site(name="test", data_root=str(tmp_path))))
    stored = bi.load_fit(run.path("bragg_fit.npz"))
    maps = dm.extract_disk_maps(dm.DiskMapsConfig(run=str(rigid_scan_run["run_dir"])))
    assert maps.family == [str(value) for value in stored["family"]]
    assert np.array_equal(maps.intensity, stored["intensity"])


@pytest.mark.slow
def test_untwisted_scan_has_flat_disks(rigid_bilayer, rigid_scan_run, tmp_path):
    """abTEM: an untwisted 2H stack in the same cell, scanned with the same settings and no
    membrane, has disks at least 10× flatter than the twisted bilayer."""
    from conftest import _scan_run

    atoms = ut.build_untwisted_stack(ut.UntwistedStackConfig(stacking="2H", cell_theta_deg=5.0, a_from_forcefield=None,
                                                             a_A=float(rigid_bilayer.info["a_used"])))
    flat = dm.extract_disk_maps(dm.DiskMapsConfig(run=str(_scan_run(tmp_path, atoms, flipped=False)["run_dir"])))
    moire_maps = dm.extract_disk_maps(dm.DiskMapsConfig(run=str(rigid_scan_run["run_dir"])))
    flat_stats, moire_stats = (dm.contrast_statistics(maps.intensity, maps.family) for maps in (flat, moire_maps))
    print({family: (flat_stats[family]["max"], moire_stats[family]["min"]) for family in flat_stats})
    for family in flat_stats:
        assert flat_stats[family]["max"] < 0.1 * moire_stats[family]["min"]
