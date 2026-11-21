"""4D-STEM of relaxed moiré cells (task 4a)."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial import cKDTree

from wse2_4dstem.sim import moire
from wse2_4dstem.structures import LAYER, SUBLAYER
from wse2_4dstem.structures.twisted import TwistedStackConfig, build_twisted_stack


@pytest.fixture(scope="module")
def hexagonal():
    """Rigid 5° bilayer (moiré period ≈ 37 Å): small, and its cell is rotated away from x."""
    return build_twisted_stack(TwistedStackConfig(theta_deg=5.0, n_bottom=1, n_top=1))


@pytest.fixture(scope="module")
def ortho(hexagonal):
    return moire.prepare_cell(hexagonal)


def _load(*overrides, config="fourdstem_moire/small_alpha.yaml"):
    from wse2_4dstem.cli import load_driver_config, parse_driver_args
    argv = [config] + [arg for override in overrides for arg in ("--set", override)]
    return load_driver_config(parse_driver_args("test", argv), moire.MoireFourDSTEMConfig)


def test_configs_load_and_unknown_keys_raise():
    plain = _load()
    assert plain.membrane is None and plain.potential.slicing == 0.5        # production
    assert plain.potential.sampling_A == 0.05            # from production/ via extends
    membrane = _load(config="fourdstem_moire/small_alpha_membrane.yaml").membrane
    assert membrane.composition == {"Si": 3.0, "N": 4.0} and membrane.side == "exit"
    with pytest.raises(KeyError, match="thickness"):
        _load("membrane.thickness=100", config="fourdstem_moire/small_alpha_membrane.yaml")


def test_prepared_cell_is_orthogonal_and_keeps_every_atom_type(hexagonal, ortho):
    period = float(np.linalg.norm(np.asarray(hexagonal.cell)[0]))
    assert np.allclose(np.asarray(ortho.cell)[:2, :2], [[period, 0], [0, period * math.sqrt(3)]], atol=1e-9)
    assert len(ortho) == 2 * len(hexagonal)
    for name in (LAYER, SUBLAYER):
        assert np.bincount(ortho.arrays[name]).tolist() == (2 * np.bincount(hexagonal.arrays[name])).tolist()

    # every atom maps back (rotation undone, wrapped into the hexagonal cell) onto an original atom
    cell = np.asarray(hexagonal.cell)[:2, :2]

    def wrapped(xy):
        fractional = np.linalg.solve(cell.T, np.asarray(xy).T).T
        return (fractional - np.floor(fractional + 1e-9)) @ cell

    back = np.column_stack([wrapped(moire.to_structure_frame(ortho.positions[:, :2], ortho)), ortho.positions[:, 2]])
    original = np.column_stack([wrapped(hexagonal.positions[:, :2]), hexagonal.positions[:, 2]])
    distance, _ = cKDTree(original).query(back)
    assert distance.max() < 1e-6


def test_membrane_has_the_requested_density_composition_and_spacing():
    cfg = moire.MembraneConfig(thickness_A=20.0, density_g_cm3=3.0, min_distance_A=1.6, seed=3)
    slab = moire.amorphous_membrane(np.array([[30.0, 0.0], [0.0, 30.0]]), cfg, z_top_A=50.0)

    mean_mass = (3 * 28.0855 + 4 * 14.0067) / 7                       # g/mol per atom, Si3N4
    expected = 3.0 / mean_mass * 6.02214076e23 * 1e-24 * 30 * 30 * 20   # atoms in the slab
    assert len(slab) == pytest.approx(expected, rel=0.02)
    symbols = np.array(slab.get_chemical_symbols())
    assert (symbols == "Si").sum() / (symbols == "N").sum() == pytest.approx(3 / 4, rel=0.02)

    z = slab.positions[:, 2]
    assert z.min() >= 30.0 and z.max() <= 50.0
    tree = cKDTree(slab.positions - [0, 0, 30.0], boxsize=[30.0, 30.0, 1000.0])
    assert not tree.query_pairs(1.6 - 1e-9)
    assert (np.asarray(slab.arrays[LAYER]) == moire.LAYER_MEMBRANE).all()

    again = moire.amorphous_membrane(np.array([[30.0, 0.0], [0.0, 30.0]]), cfg, z_top_A=50.0)
    assert np.array_equal(again.positions, slab.positions)


@pytest.mark.parametrize("side", ["exit", "entrance"])
def test_zero_thickness_membrane_is_the_same_flake_without_membrane_atoms(ortho, side):
    """Membrane-free references (moire_4dstem_series.sh MEMBRANE=0 [SIDE=entrance]) use
    thickness 0: the flake must be oriented and placed exactly as in the membrane run of the
    same side (same in-plane frame, same atom order for the frozen-phonon draws), with no
    membrane atoms."""
    real = moire.assemble(ortho, moire.MembraneConfig(thickness_A=20.0, side=side))
    empty = moire.assemble(ortho, moire.MembraneConfig(thickness_A=0.0, side=side))
    flake = np.asarray(real.arrays[LAYER]) >= 0

    assert len(empty) == len(ortho)
    assert empty.info["flipped_about_x"] == real.info["flipped_about_x"] == (side == "exit")
    assert (np.asarray(empty.arrays[LAYER]) >= 0).all()
    assert np.array_equal(empty.get_chemical_symbols(), np.asarray(real.get_chemical_symbols())[flake])
    assert flake[:len(ortho)].all()                       # flake first: same phonon draws per atom
    assert np.allclose(empty.cell[:2], real.cell[:2])
    # same in-plane positions; z only differs by the shift that puts vacuum under the lowest atom
    shift = real.positions[flake, 2] - empty.positions[:, 2]
    assert np.allclose(empty.positions[:, :2], real.positions[flake, :2])
    assert np.allclose(shift, shift[0])


@pytest.mark.parametrize("side", ["exit", "entrance"])
def test_membrane_sits_one_gap_beside_the_bottom_layer(ortho, side):
    cfg = moire.MembraneConfig(thickness_A=10.0, gap_A=3.0, side=side)
    atoms = moire.assemble(ortho, cfg)

    layer, sublayer = np.asarray(atoms.arrays[LAYER]), np.asarray(atoms.arrays[SUBLAYER])
    z = atoms.positions[:, 2]
    membrane_z = z[layer == moire.LAYER_MEMBRANE]
    contact_z = z[(layer == 0) & (sublayer == 0)]
    assert (layer >= 0).sum() == len(ortho)
    if side == "exit":                       # beam (+z) meets the flake first: membrane above it
        assert atoms.info["flipped_about_x"]
        assert membrane_z.min() - contact_z.max() == pytest.approx(3.0, abs=0.5)
        assert membrane_z.min() - contact_z.max() >= 3.0 - 1e-9
        assert z[layer == 1].max() < contact_z.min()          # the other layer is now below
    else:
        assert contact_z.min() - membrane_z.max() == pytest.approx(3.0, abs=0.5)
        assert contact_z.min() - membrane_z.max() >= 3.0 - 1e-9
    assert z.min() == pytest.approx(moire.VACUUM_A)
    assert float(atoms.cell[2, 2]) - z.max() == pytest.approx(moire.VACUUM_A)


def test_moire_period_region_covers_one_moire_cell(ortho):
    period = float(ortho.cell[0, 0])
    start, end, gpts = moire.scan_region(ortho, _load("scan.step_A=2.0"))
    area = (end[0] - start[0]) * (end[1] - start[1])
    assert area == pytest.approx(math.sqrt(3) / 2 * period ** 2, rel=1e-9)
    assert gpts == (math.ceil(period / 2.0), math.ceil(period * math.sqrt(3) / 2 / 2.0))

    _, end, _ = moire.scan_region(ortho, _load("scan.region=full"))
    assert end == pytest.approx((ortho.cell[0, 0], ortho.cell[1, 1]))
    with pytest.raises(ValueError, match="start_A"):
        moire.scan_region(ortho, _load("scan.region=custom"))


def test_cost_estimate_matches_the_pattern_and_scan_shape_and_guards_size(ortho, monkeypatch):
    cfg = _load("scan.step_A=4.0", "detector.downsample_to=64")
    cost = moire.estimate_cost(moire.assemble(ortho, None), cfg)
    _, _, gpts = moire.scan_region(ortho, cfg)
    assert cost["n_positions"] == gpts[0] * gpts[1]
    assert cost["dataset_GB"] == pytest.approx(gpts[0] * gpts[1] * 64 * 64 * 4 / 1e9)
    assert cost["n_atoms_flake"] == len(ortho) and cost["n_atoms_membrane"] == 0

    def must_not_run(*args, **kwargs):
        raise AssertionError("abTEM work started despite the size guard")

    monkeypatch.setattr(moire, "simulate_scan", must_not_run)
    with pytest.raises(ValueError, match="max_size_GB"):
        moire.run_moire_scan(moire.assemble(ortho, None), _load("max_size_GB=1.0e-9"))   # YAML reads 1e-9 as text


@pytest.mark.slow
def test_moire_scan_puts_the_first_ring_at_the_lattice_spacing(ortho):
    """One probe position, static potential: the strongest ring beyond the direct beam lies at
    |g₁₀| = 2/(√3·a) (independent of the simulation; resolution set by the cell size)."""
    from wse2_4dstem.tilt.bragg import _q_grids

    cfg = _load("method=multislice", "potential.n_frozen_phonons=1", "potential.sampling_A=0.1",
                "scan.region=custom", "scan.start_A=[10.0,10.0]", "scan.end_A=[11.0,11.0]",
                "scan.gpts=[1,1]", "detector.max_angle_mrad=30")
    patterns = moire.run_moire_scan(moire.assemble(ortho, None), cfg)
    pattern = patterns[0, 0]
    qx, qy = _q_grids(pattern)
    q, intensity = np.hypot(qx, qy).ravel(), np.asarray(pattern.array).ravel()
    edges = np.arange(0.1, 0.6, 0.02)
    profile = np.array([intensity[(q >= lo) & (q < hi)].mean() for lo, hi in zip(edges[:-1], edges[1:])])
    ring = (edges[:-1] + 0.01)[np.argmax(profile)]
    assert ring == pytest.approx(2 / (math.sqrt(3) * ortho.info["a_used"]), abs=0.02)
