"""Task 5 (side project): twisted graphite and diamond (111) twist boundaries.

Every test states what it pins.
Each one checks against an independent result (ideal-crystal geometry, an analytic limit, or
two routes to the same number), not against a re-run of the code.
"""
from __future__ import annotations

import numpy as np
import pytest
from ase.neighborlist import neighbor_list



# --- 5a: materials and builder -----------------------------------------------------------

def _twisted(material: str, n: int, interface: str = "parallel", theta: float = 5.0):
    import warnings

    from wse2_4dstem.structures.twisted import TwistedStackConfig, build_twisted_stack

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")            # 5° → 5.09°, the nearest commensurate cell
        return build_twisted_stack(TwistedStackConfig(material=material, n_bottom=n, n_top=n,
                                                      theta_deg=theta, interface=interface))


def _fingerprint(atoms) -> str:
    import hashlib

    digest = hashlib.sha256()
    digest.update(np.round(atoms.get_positions(), 8).tobytes())
    digest.update(np.round(np.asarray(atoms.cell), 8).tobytes())
    digest.update(" ".join(atoms.get_chemical_symbols()).encode())
    for name in ("layer", "block", "sublayer", "atom_uid"):
        digest.update(np.asarray(atoms.arrays[name]).astype(np.int64).tobytes())
    return digest.hexdigest()[:16]


def test_material_registry_loads_carbon():
    """graphite.yaml and diamond.yaml load; basis/stacking become dataclasses; an unknown key
    inside a basis entry raises; a basis without stacking raises; wse2 still loads without
    basis/stacking and gets the 1H basis."""
    from wse2_4dstem.config import from_dict
    from wse2_4dstem.materials import BasisAtom, Material, StackingStep, load_material

    graphite, diamond, wse2 = (load_material(name) for name in ("graphite", "diamond", "wse2"))
    assert all(isinstance(atom, BasisAtom) for atom in diamond.layer_basis())
    assert all(isinstance(step, StackingStep) for step in graphite.stacking_period())
    assert [atom.sublayer for atom in diamond.layer_basis()] == [1, 2]
    assert diamond.termination is not None and graphite.termination is None
    assert wse2.basis is None
    assert [(a.element, a.site, a.z_A, a.sublayer) for a in wse2.layer_basis()] == [
        ("Se", "offset", -1.67, 0), ("W", "lattice", 0.0, 1), ("Se", "offset", 1.67, 2)]

    atom = {"element": "C", "site": "lattice", "z_A": 0.0, "sublayer": 1}
    entry = {"name": "x", "formula": "C", "a_A": 2.5, "d_interlayer_A": 3.0,
             "basis": [atom], "stacking": [{"orientation": 0, "shift_thirds": 0}]}
    from_dict(Material, entry)
    with pytest.raises(KeyError, match=r"basis\[0\]\.charge"):
        from_dict(Material, {**entry, "basis": [{**atom, "charge": 0}]})
    with pytest.raises(ValueError, match="stacking"):
        from_dict(Material, {**entry, "stacking": None})


def test_wse2_unchanged_by_generic_builder():
    """The generic basis path reproduces the pre-task-5 WSe₂ output exactly (fingerprints of
    symbols, positions, cell, tags and order recorded with the old builder on 2026-11-28), and
    stacking_sequence with the 2H period equals the 2H recursion up to lattice vectors, for
    both starting orientations."""
    from wse2_4dstem.materials import load_material
    from wse2_4dstem.structures.layers import stacking_sequence

    recorded = {("parallel", 2, 5.0): "9337804e79f42a70", ("antiparallel", 2, 5.0): "fc1a6afd825b06c5"}
    for (interface, n, theta), expected in recorded.items():
        assert _fingerprint(_twisted("wse2", n, interface, theta)) == expected, interface

    period = load_material("wse2").stacking_period()
    for first in (0, 180):
        old = stacking_sequence(7, first)
        new = stacking_sequence(7, first, period)
        assert [o for o, _ in old] == [o for o, _ in new]
        difference = np.array([s for _, s in old]) - np.array([s for _, s in new])
        assert np.allclose(difference, np.round(difference), atol=1e-12)


def test_graphite_bernal_geometry():
    """The bottom block of a twisted 2+2 is a Bernal pair: every atom has 3 neighbours at
    a/√3; the layers are 3.354 Å apart; half the upper layer's atoms sit straight over an atom
    and the other half over a hexagon centre, a/√3 from the nearest atom below (AB, not AA)."""
    from wse2_4dstem.structures.twisted import minimum_image_xy

    atoms = _twisted("graphite", 2)
    a = float(atoms.info["a_used"])
    i, d = neighbor_list("id", atoms, 1.2 * a / np.sqrt(3))
    assert np.all(np.bincount(i, minlength=len(atoms)) == 3)
    assert np.allclose(d, a / np.sqrt(3), atol=1e-6)

    layers, positions = atoms.arrays["layer"], atoms.get_positions()
    lower, upper = positions[layers == 0], positions[layers == 1]
    assert upper[:, 2].mean() - lower[:, 2].mean() == pytest.approx(3.354, abs=1e-9)
    nearest = np.array([np.linalg.norm(minimum_image_xy(lower[:, :2] - p[:2], atoms.cell), axis=1).min()
                        for p in upper])
    on_top = nearest < 1e-6
    assert on_top.sum() == len(upper) // 2
    assert np.allclose(nearest[~on_top], a / np.sqrt(3), atol=1e-6)


def test_diamond_block_is_ideal_diamond():
    """Away from the twisted interface, a diamond slab is ideal diamond: every C in the two
    lowest bilayers has 4 neighbours at √3·a_c/4 (a_c = √2·a) with angles arccos(−1/3)
    = 109.47°, where a bottom-surface atom's fourth neighbour is its H cap, `bond_A` straight
    below. One cap per site on each surface."""
    from wse2_4dstem.materials import load_material

    atoms = _twisted("diamond", 3)
    a_c = float(atoms.info["a_used"]) * np.sqrt(2)
    bond = np.sqrt(3) * a_c / 4
    cap = load_material("diamond").termination.bond_A
    layers, sublayers = atoms.arrays["layer"], atoms.arrays["sublayer"]
    sites = int(((layers == 0) & (sublayers == 1)).sum())

    i, j, d, D = neighbor_list("ijdD", atoms, 1.75)
    for atom in np.flatnonzero((sublayers != 3) & (layers <= 1)):
        mine = i == atom
        assert mine.sum() == 4, atom
        is_cap = sublayers[j[mine]] == 3
        assert np.allclose(d[mine][~is_cap], bond, atol=2e-4)
        if is_cap.any():
            assert layers[atom] == 0 and sublayers[atom] == 1
            assert np.allclose(D[mine][is_cap], [[0.0, 0.0, -cap]], atol=1e-9)
        unit = D[mine] / d[mine][:, None]
        cosines = (unit @ unit.T)[np.triu_indices(4, 1)]
        assert np.allclose(cosines, -1 / 3, atol=2e-4)
    assert ((sublayers == 3) & (layers == 0)).sum() == sites
    assert ((sublayers == 3) & (layers == 5)).sum() == sites


def test_twisted_carbon_counts_angle_and_interface():
    """Twisted graphite 2+2 and diamond 3+3 at 5° (5.09°, m = 6, 127 sites): atom count =
    sites·len(basis)·layers (+ 2·sites H for diamond); measure_twist_deg matches theta_actual;
    measure_interface gives back parallel/antiparallel for diamond (the 1 → 2 offset plays
    the metal → chalcogen role)."""
    from wse2_4dstem.structures.commensurate import n_sites_per_layer
    from wse2_4dstem.structures.twisted import measure_interface, measure_twist_deg

    sites = n_sites_per_layer(6)
    graphite = _twisted("graphite", 2)
    assert len(graphite) == sites * 2 * 4
    assert measure_twist_deg(graphite, 1, 2) == pytest.approx(graphite.info["theta_actual"], abs=1e-6)
    for interface in ("parallel", "antiparallel"):
        diamond = _twisted("diamond", 3, interface)
        assert len(diamond) == sites * 2 * 6 + 2 * sites
        assert measure_twist_deg(diamond, 2, 3) == pytest.approx(diamond.info["theta_actual"], abs=1e-6)
        assert measure_interface(diamond) == interface


def test_validate_structure_generic_sublayers():
    """Carbon structures (sublayers 1, 2 and termination 3 in the outer layers) validate; caps
    tagged to a middle layer fail; a WSe₂ layer with a chalcogen plane removed still fails."""
    from wse2_4dstem.structures.io import validate_structure

    diamond = _twisted("diamond", 2)
    validate_structure(diamond)
    validate_structure(_twisted("graphite", 1))

    moved = diamond.copy()
    caps = np.flatnonzero(moved.arrays["sublayer"] == 3)
    moved.arrays["layer"][caps[:5]] = 1
    with pytest.raises(ValueError, match="termination"):
        validate_structure(moved)

    wse2 = _twisted("wse2", 2)
    keep = ~((wse2.arrays["layer"] == 1) & (wse2.arrays["sublayer"] == 2))
    with pytest.raises(ValueError, match="sublayers"):
        validate_structure(wse2[keep])


def test_pair_commands_carbon():
    """rebo_diamond → plain `pair_style rebo` and `pair_coeff * * …CH.rebo C … H` (no hybrid);
    rebo_ilp_graphite → hybrid/overlay rebo + ilp/graphene/hbn with every type mapped to C."""
    from wse2_4dstem.relax.forcefields import assign_types, load_forcefield, pair_commands

    ff = load_forcefield("rebo_diamond")
    table = assign_types(_twisted("diamond", 2), ff)
    # layer 0: C C H, layers 1 and 2: C C, layer 3: C C H
    assert [label for _, _, label in table.labels.values()] == ["C", "C", "H", "C", "C", "C", "C", "C", "C", "H"]
    commands = pair_commands(ff, table)
    assert commands == ["pair_style rebo",
                        f"pair_coeff * * {ff.params_path(ff.intralayer).as_posix()} C C H C C C C C C H"]

    ff = load_forcefield("rebo_ilp_graphite")
    commands = pair_commands(ff, assign_types(_twisted("graphite", 2), ff))
    carbons = " ".join(["C"] * 8)
    assert commands == ["pair_style hybrid/overlay rebo ilp/graphene/hbn 16.0 1",
                        f"pair_coeff * * rebo {ff.params_path(ff.intralayer).as_posix()} {carbons}",
                        f"pair_coeff * * ilp/graphene/hbn {ff.params_path(ff.interlayer).as_posix()} {carbons}"]


# --- 5b: elastic constants ---------------------------------------------------------------

def test_fit_shear_modulus_recovers_parabola():
    """Synthetic E(γ) = E0 + c1·γ + ½·C·V·γ² + c3·γ³ + c4·γ⁴ → C back to 1e-9 relative with a
    vanishing residual; the tetragonal factor 1 halves C; noise shows up in the residual."""
    from wse2_4dstem.relax.elastic import GPA_PER_EV_PER_A3, fit_shear_modulus

    strains = [-0.012, -0.008, -0.004, 0.0, 0.004, 0.008, 0.012]
    gamma = np.asarray(strains)
    volume, modulus = 250.0, 437.0
    curvature = 0.5 * modulus / GPA_PER_EV_PER_A3 * volume
    energy = -123.4 + 2e-3 * gamma + curvature * gamma ** 2 + 0.7 * gamma ** 3 - 40.0 * gamma ** 4
    fitted, residual = fit_shear_modulus(strains, energy, volume)
    assert fitted == pytest.approx(modulus, rel=1e-9) and residual < 1e-9
    assert fit_shear_modulus(strains, energy, volume, factor=1.0)[0] == pytest.approx(modulus / 2, rel=1e-9)
    noisy = energy + 1e-4 * curvature * gamma.max() ** 2 * np.array([1, -1, 1, -1, 1, -1, 1])
    assert fit_shear_modulus(strains, noisy, volume)[1] > 1e-5
    with pytest.raises(ValueError, match="6 strains"):
        fit_shear_modulus(strains[:5], energy[:5], volume)


@pytest.mark.parametrize("material, neighbours, bond", [
    ("diamond", 4, lambda a: np.sqrt(3) * a * np.sqrt(2) / 4),
    ("graphite", 3, lambda a: a / np.sqrt(3)),
])
def test_bulk_cell_closes_across_the_periodic_boundary(material, neighbours, bond):
    """The one-period bulk cell is the ideal crystal also across z: every diamond atom has 4
    neighbours at √3·a_c/4 (none missing at the cell's top and bottom, so ABC closes after 3
    bilayers) and every graphite atom 3 at a/√3 and, Bernal, half the atoms of each layer sit
    straight over an atom of the layer below, including layer 0 over the image of layer 1."""
    from wse2_4dstem.materials import load_material
    from wse2_4dstem.relax.elastic import bulk_cell

    entry = load_material(material)
    atoms = bulk_cell(entry, entry.a_A, entry.d_interlayer_A, 2)
    i, d = neighbor_list("id", atoms, 1.75)
    assert np.all(np.bincount(i, minlength=len(atoms)) == neighbours)
    assert np.allclose(d, bond(entry.a_A), atol=1e-4)
    if material == "graphite":
        i, j, D = neighbor_list("ijD", atoms, entry.d_interlayer_A + 0.01)
        vertical = (np.abs(D[:, 2]) > 1.0) & (np.linalg.norm(D[:, :2], axis=1) < 1e-6) & (D[:, 2] > 0)
        assert np.bincount(i[vertical], minlength=len(atoms)).sum() == len(atoms) // 2


def test_parse_strain_output():
    """EQ_CELL, EQ_ENERGY and STRAIN_ENERGY lines are found among LAMMPS' own output."""
    from wse2_4dstem.relax.elastic import parse_strain_output

    text = ("Step PotEng\n  0 -1.0\nEQ_CELL 7.5 13.0 6.7 0.0 0.0 0.0 650.25\nEQ_ENERGY -480.123456789012\n"
            "Loop time of 0.1\nSTRAIN_ENERGY xy -0.004 -480.1\nSTRAIN_ENERGY xy 0.0 -480.123\n"
            "STRAIN_ENERGY xz 0.004 -480.12\n")
    parsed = parse_strain_output(text)
    assert parsed["cell"]["vol"] == 650.25 and parsed["cell"]["lz"] == 6.7
    assert parsed["energy_eV"] == pytest.approx(-480.123456789012)
    assert parsed["energies"] == {"xy": {-0.004: -480.1, 0.0: -480.123}, "xz": {0.004: -480.12}}
    with pytest.raises(RuntimeError, match="EQ_CELL"):
        parse_strain_output("no cell here")


@pytest.mark.lammps
def test_diamond_111_shears_match_cubic_constants(tmp_path):
    """Two routes: C44' and C66' from shearing the [111] cell (`elastic.run`) vs
    (C11 − C12 + C44)/3 and (C11 − C12 + 4·C44)/6 from a cubic REBO cell (tetragonal strain
    → C11 − C12, xy shear → C44, ions relaxed in both). Agree within 1 %."""
    from ase.build import bulk

    from wse2_4dstem.relax.elastic import ElasticConfig, fit_shear_modulus, run, run_strains
    from wse2_4dstem.relax.forcefields import load_forcefield
    from wse2_4dstem.sites import current_site
    from wse2_4dstem.structures import BLOCK, LAYER, SUBLAYER

    site = current_site()
    strains = [-0.012, -0.008, -0.004, 0.0, 0.004, 0.008, 0.012]
    trigonal = run(ElasticConfig(material="diamond", forcefield="rebo_diamond", strains=strains, repeat_xy=3),
                   site, tmp_path / "trigonal")

    cubic = bulk("C", "diamond", a=3.5668, cubic=True).repeat((2, 2, 2))
    for name, value in ((LAYER, 0), (BLOCK, 0), (SUBLAYER, 1)):
        cubic.set_array(name, np.full(len(cubic), value, dtype=int))
    cubic.info.update(material="diamond", n_bottom=1, n_top=0, theta_actual=0.0)
    output = run_strains(cubic, load_forcefield("rebo_diamond"), site, tmp_path / "cubic",
                         ["tetragonal", "xy"], strains, 1e-8)
    volume = output["cell"]["vol"]
    c11_c12 = fit_shear_modulus(strains, [output["energies"]["tetragonal"][g] for g in strains], volume, factor=1.0)[0]
    c44 = fit_shear_modulus(strains, [output["energies"]["xy"][g] for g in strains], volume)[0]

    assert trigonal.c44_GPa == pytest.approx((c11_c12 + c44) / 3, rel=0.01)
    assert trigonal.c66_GPa == pytest.approx((c11_c12 + 4 * c44) / 6, rel=0.01)


# --- 5c: depth comparison ----------------------------------------------------------------

def _hex_cell(side: float) -> np.ndarray:
    return np.array([[side, 0.0], [side / 2, side * np.sqrt(3) / 2]])


def _star_field(xy: np.ndarray, cell: np.ndarray, order: int = 1) -> np.ndarray:
    """Divergence-free in-plane field Σ_G ẑ×Ĝ sin(G·r) over the `order`-th star of the
    hexagonal cell's reciprocal lattice (order 1: |G| = 4π/(√3 T); order 2: √3 times that)."""
    reciprocal = 2 * np.pi * np.linalg.inv(cell).T
    star = {1: [(1, 0), (0, 1), (1, 1)], 2: [(1, -1), (2, 1), (1, 2)]}[order]   # b1, b2 are 120° apart
    u = np.zeros(xy.shape[:-1] + (2,))
    for m1, m2 in star:
        g = m1 * reciprocal[0] + m2 * reciprocal[1]
        direction = np.array([-g[1], g[0]]) / np.linalg.norm(g)
        u += np.sin(xy @ g)[..., None] * direction
    return u


def test_chain_decay_limits():
    """λ + 1/λ − 2 = X holds; X = 2 gives λ = 2 − √3; X → 0 gives λ → exp(−√X); X = 0 gives 1."""
    from wse2_4dstem.analysis.depth_comparison import chain_decay

    for x in (1e-6, 0.53, 2.0, 40.0, 1e4):
        lam = chain_decay(x)
        assert 0 < lam < 1 and lam + 1 / lam - 2 == pytest.approx(x, rel=1e-9)
    assert chain_decay(2.0) == pytest.approx(2 - np.sqrt(3), rel=1e-12)
    assert chain_decay(1e-8) == pytest.approx(np.exp(-1e-4), rel=1e-9)
    assert chain_decay(0.0) == 1.0


@pytest.mark.parametrize("x, n", [(0.01, 6), (0.53, 6), (4.0, 24), (1e3, 48), (0.3, 1), (2.0, 2)])
def test_chain_profile_against_direct_solve(x, n):
    """Two routes: the closed form of `chain_profile` and a direct solve of the n-layer system
    (u_0 = 1; u_{j+1} + u_{j−1} − (2 + X) u_j = 0; free end u_{n−2} − (1 + X) u_{n−1} = 0).
    A long block tends to λ^j."""
    from wse2_4dstem.analysis.depth_comparison import chain_decay, chain_profile

    w = chain_profile(x, n)
    if n == 1:
        assert w.tolist() == [1.0]
        return
    matrix, rhs = np.zeros((n, n)), np.zeros(n)
    matrix[0, 0], rhs[0] = 1.0, 1.0
    for j in range(1, n - 1):
        matrix[j, j - 1], matrix[j, j], matrix[j, j + 1] = 1.0, -(2.0 + x), 1.0
    matrix[n - 1, n - 2], matrix[n - 1, n - 1] = 1.0, -(1.0 + x)
    assert np.allclose(w, np.linalg.solve(matrix, rhs), rtol=1e-9, atol=1e-300)
    long = chain_profile(x, 400)[:5]
    assert np.allclose(long, chain_decay(x) ** np.arange(5), rtol=1e-9)


def test_field_spectrum_of_known_harmonics():
    """A first-star field puts all its weight at 4π/(√3 T); adding a second-star field with
    half the amplitude gives shares 4/5 and 1/5 at |G| and √3·|G|."""
    from wse2_4dstem.analysis.depth_comparison import field_spectrum

    side, samples = 40.0, 36
    cell = _hex_cell(side)
    steps = (np.arange(samples) + 0.5) / samples
    xy = np.stack(np.meshgrid(steps, steps, indexing="ij"), axis=-1) @ cell
    first = 4 * np.pi / (np.sqrt(3) * side)

    magnitude, share = field_spectrum(_star_field(xy, cell), cell)
    assert share.sum() == pytest.approx(1.0) and np.allclose(magnitude, first)
    magnitude, share = field_spectrum(_star_field(xy, cell) + 0.5 * _star_field(xy, cell, 2), cell)
    assert share[np.isclose(magnitude, first)].sum() == pytest.approx(0.8)
    assert share[np.isclose(magnitude, np.sqrt(3) * first)].sum() == pytest.approx(0.2)


def test_measure_case_recovers_synthetic_profile(tmp_path):
    """Synthetic 2c maps (first-star field, u_j = λ^j·u_0 below the interface and μ^j above,
    layer heights 3 Å apart): w, the one-step and fitted decay lengths (layers and Å) and the
    depth in moiré periods come back for each block separately. For a pure first-star field
    the spectral prediction equals the first-harmonic one, which equals chain_profile."""
    import json

    from wse2_4dstem.analysis.depth_comparison import (DepthCase, DepthComparisonConfig, chain_profile,
                                                       measure_case, moire_wavenumber)
    from wse2_4dstem.groundtruth.fields import GroundTruthMaps, save_maps

    a, theta, n = 2.5, 3.0, 5
    period = a / (2 * np.sin(np.radians(theta) / 2))
    cell = _hex_cell(period)
    x = np.arange(0.0, 1.5 * period + 1.0, 1.0)
    y = np.arange(0.0, period * np.sqrt(3) / 2 + 1.0, 1.0)
    xy = np.stack(np.meshgrid(x, y, indexing="xy"), axis=-1)
    u0 = 0.2 * _star_field(xy, cell)
    lam, mu = 0.4, 0.25
    layers = list(range(2 * n))
    scale = [lam ** (n - 1 - layer) if layer < n else -(mu ** (layer - n)) for layer in layers]
    displacement = np.stack([np.concatenate([np.moveaxis(s * u0, -1, 0), np.zeros((1, *u0.shape[:2]))])
                             for s in scale])
    meta = {"layers": layers, "cell_xy_A": cell.tolist(), "layer_heights_A": [3.0 * layer for layer in layers],
            "structure_info": {"material": "graphite", "theta_actual": theta, "a_used": a, "n_bottom": n,
                               "n_top": n, "interface": "parallel", "moire_period_A": period},
            "summary": {}}
    save_maps(GroundTruthMaps(x=x, y=y, fields={"displacement": displacement}, units={}, meta=meta),
              tmp_path / "gt" / "groundtruth.npz")
    (tmp_path / "el").mkdir()
    elastic = {"c66_GPa": 270.0, "c44_GPa": 2.9, "d_A": 3.0, "a_A": a}
    (tmp_path / "el" / "summary.json").write_text(json.dumps(elastic))

    case = measure_case(DepthCase(label="synthetic", groundtruth="gt", elastic="el"),
                        DepthComparisonConfig(samples=48, w_floor=1e-3), tmp_path)
    for name, ratio in (("bottom", lam), ("top", mu)):
        block = case["blocks"][name]
        assert np.allclose(block["w"], ratio ** np.arange(n), atol=1e-6)
        assert block["decay_one_step_layers"] == pytest.approx(-1 / np.log(ratio), rel=1e-4)
        assert block["decay_fit_layers"] == pytest.approx(-1 / np.log(ratio), rel=1e-4)
        assert block["decay_fit_A"] == pytest.approx(-3.0 / np.log(ratio), rel=1e-4)
        assert np.allclose(block["depth_over_L"], 3.0 * np.arange(n) / period)
        x_first = elastic["c66_GPa"] / elastic["c44_GPa"] * (moire_wavenumber(theta, a) * 3.0) ** 2
        assert np.allclose(block["predicted_first_harmonic"], chain_profile(x_first, n), rtol=1e-9)
        assert np.allclose(block["predicted_spectral"], block["predicted_first_harmonic"], rtol=1e-3, atol=1e-6)
    assert case["depth_source"] == "layer_heights_A" and case["theta_deg"] == theta
