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


@pytest.mark.parametrize("material, neighbours, bond, periods", [
    ("diamond", 4, lambda a: np.sqrt(3) * a * np.sqrt(2) / 4, 1),
    ("graphite", 3, lambda a: a / np.sqrt(3), 1),
    ("graphite", 3, lambda a: a / np.sqrt(3), 3),
])
def test_bulk_cell_closes_across_the_periodic_boundary(material, neighbours, bond, periods):
    """The bulk cell is the ideal crystal also across z: every diamond atom has 4
    neighbours at √3·a_c/4 (none missing at the cell's top and bottom, so ABC closes after 3
    bilayers) and every graphite atom 3 at a/√3 and, Bernal, half the atoms of each layer sit
    straight over an atom of the layer below, including layer 0 over the image of the last
    layer, for one period and for the three that the ILP cutoff needs."""
    from wse2_4dstem.materials import load_material
    from wse2_4dstem.relax.elastic import bulk_cell

    entry = load_material(material)
    atoms = bulk_cell(entry, entry.a_A, entry.d_interlayer_A, 2, periods)
    assert len(set(atoms.arrays["layer"].tolist())) == periods * len(entry.stacking_period())
    i, d = neighbor_list("id", atoms, 1.75)
    assert np.all(np.bincount(i, minlength=len(atoms)) == neighbours)
    assert np.allclose(d, bond(entry.a_A), atol=1e-4)
    if material == "graphite":
        i, j, D = neighbor_list("ijD", atoms, entry.d_interlayer_A + 0.01)
        vertical = (np.abs(D[:, 2]) > 1.0) & (np.linalg.norm(D[:, :2], axis=1) < 1e-6) & (D[:, 2] > 0)
        assert np.bincount(i[vertical], minlength=len(atoms)).sum() == len(atoms) // 2


@pytest.mark.parametrize("material, forcefield, n_layers", [
    ("graphite", "rebo_ilp_graphite", 6), ("wse2", "swmod_ilp_wse2", 4), ("diamond", "rebo_diamond", 3)])
def test_bulk_cell_keeps_same_molecule_images_beyond_the_interlayer_cutoff(material, forcefield, n_layers):
    """ILP skips pairs with the same molecule ID (= layer), so no atom may lie within the cutoff
    of a z image of its own layer. Checked on the atoms, from a neighbour list over the z
    images; one period fewer must fail (the 2-layer cell of the first 5b runs did). Diamond has
    no interlayer term and keeps its one period."""
    from wse2_4dstem.materials import load_material
    from wse2_4dstem.relax.elastic import bulk_cell, interlayer_cutoff, stacking_periods
    from wse2_4dstem.relax.forcefields import load_forcefield

    entry, ff = load_material(material), load_forcefield(forcefield)
    periods = stacking_periods(entry, ff, entry.d_interlayer_A)
    assert periods * len(entry.stacking_period()) == n_layers
    cutoff = interlayer_cutoff(ff)
    if material == "diamond":
        assert cutoff is None and periods == 1
        return
    assert cutoff == 16.0

    def skipped_pairs(count: int) -> int:
        atoms = bulk_cell(entry, entry.a_A, entry.d_interlayer_A, 1, count)
        layer = atoms.arrays["layer"]
        i, j, shift = neighbor_list("ijS", atoms, cutoff)
        return int(np.sum((layer[i] == layer[j]) & (shift[:, 2] != 0)))

    assert skipped_pairs(periods) == 0
    assert skipped_pairs(periods - 1) > 0


def test_interlayer_cutoff_needs_a_number():
    """A force field whose interlayer arguments don't start with a cutoff raises instead of
    falling back to a cell that may be too short."""
    import dataclasses

    from wse2_4dstem.relax.elastic import interlayer_cutoff
    from wse2_4dstem.relax.forcefields import load_forcefield

    ff = load_forcefield("rebo_ilp_graphite")
    for args in ("", "taper 16.0"):
        broken = dataclasses.replace(ff, interlayer=dataclasses.replace(ff.interlayer, pair_style_args=args))
        with pytest.raises(ValueError, match="cutoff"):
            interlayer_cutoff(broken)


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
def test_graphite_bulk_spacing_matches_the_middle_of_a_free_slab(tmp_path):
    """Two routes to the layer spacing: 5b's periodic bulk cell vs the middle gap of a free
    8-layer Bernal slab relaxed by 2b, where every layer has its own molecule ID and the vacuum
    (20 Å) is wider than the ILP cutoff. Agree within 0.002 Å. The 2-layer bulk cell, which
    skipped the attraction between a layer and its own image, was 0.04 Å too wide."""
    from wse2_4dstem.materials import load_material
    from wse2_4dstem.relax.elastic import ElasticConfig, bulk_cell, run
    from wse2_4dstem.relax.forcefields import load_forcefield
    from wse2_4dstem.relax.lammps import RelaxConfig, relax
    from wse2_4dstem.relax.protocols import RelaxProtocol
    from wse2_4dstem.sites import current_site
    from wse2_4dstem.structures.io import finalize_structure

    site, ff, graphite = current_site(), load_forcefield("rebo_ilp_graphite"), load_material("graphite")
    bulk = run(ElasticConfig(material="graphite", forcefield=ff.name, repeat_xy=1), site, tmp_path / "bulk")

    slab = bulk_cell(graphite, ff.lattice_constant_A, graphite.d_interlayer_A, 1, periods=4)
    info = dict(slab.info)
    slab.center(vacuum=10.0, axis=2)                   # 20 Å between the outer layers across z
    info.pop("schema_version")
    slab = finalize_structure(slab, **info)            # positions_rigid follow the shift
    relaxed = relax(slab, RelaxConfig(forcefield=ff.name, protocol=RelaxProtocol(fire_tmax=3, ftol_eV_per_A=1e-6)),
                    site, tmp_path / "slab")
    z = relaxed.get_positions()[:, 2]
    heights = np.array([z[relaxed.arrays["layer"] == layer].mean() for layer in range(8)])

    assert bulk.n_layers == 6
    assert bulk.d_A == pytest.approx(heights[4] - heights[3], abs=0.002)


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


# --- 5d: depth prediction with C14 -------------------------------------------------------

CUBIC_GPA = (1066.0, 130.0, 720.0)          # REBO diamond C11, C12, C44 (rounded; only used as a consistent example)


def _rotated_cubic(c11: float, c12: float, c44: float, azimuth_deg: float = 0.0) -> np.ndarray:
    """Cubic stiffness tensor with z ∥ [111], x ∥ [1-10], then rotated by `azimuth_deg` about z.
    Independent of `anisotropic_depth`: it starts from the cubic axes."""
    identity = np.eye(3)
    c = (c12 * np.einsum("ij,kl->ijkl", identity, identity)
         + c44 * (np.einsum("ik,jl->ijkl", identity, identity) + np.einsum("il,jk->ijkl", identity, identity)))
    for k in range(3):
        c[k, k, k, k] += c11 - c12 - 2 * c44
    x, z = np.array([1.0, -1.0, 0.0]) / np.sqrt(2), np.ones(3) / np.sqrt(3)
    angle = np.radians(azimuth_deg)
    turn = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    r = turn @ np.array([x, np.cross(z, x), z])
    return np.einsum("ai,bj,ck,dl,ijkl->abcd", r, r, r, r, c)


def _trigonal_from_cubic(c11: float, c12: float, c44: float):
    """The textbook [111] relations, C14 positive (the orientation `bulk_cell` builds)."""
    from wse2_4dstem.analysis.anisotropic_depth import TrigonalStiffness

    return TrigonalStiffness(c11=(c11 + c12 + 2 * c44) / 2, c13=(c11 + 2 * c12 - 2 * c44) / 3,
                             c14=abs(c11 - c12 - 2 * c44) / (3 * np.sqrt(2)), c33=(c11 + 2 * c12 + 4 * c44) / 3,
                             c44=(c11 - c12 + c44) / 3, c66=(c11 - c12 + 4 * c44) / 6)


def _threefold_azimuth(vectors: np.ndarray) -> float:
    """Azimuth (deg, mod 120) shared by three-fold bond directions."""
    phase = np.exp(3j * np.arctan2(vectors[:, 1], vectors[:, 0]))
    assert abs(phase.mean()) > 0.999
    return float(np.degrees(np.angle(phase.mean())) / 3 % 120)


@pytest.mark.lammps
def test_full_stiffness_of_diamond_matches_rotated_cubic_constants(tmp_path):
    """Two routes: 5b with full_stiffness (strains of the [111] cell) vs the cubic REBO constants
    of a cube-oriented cell (C11 from xx, C11 − C12 from the tetragonal strain, C44 from xy),
    rotated to x ∥ [1-10], z ∥ [111]. Within 1 % (C13 is small: within 5 GPa):
      C11' = (C11 + C12 + 2·C44)/2      C33' = (C11 + 2·C12 + 4·C44)/3
      C13' = (C11 + 2·C12 − 2·C44)/3    C44' = (C11 − C12 + C44)/3    C66' = (C11 − C12 + 4·C44)/6
      |C14'| = |C11 − C12 − 2·C44|/(3√2) ≈ 119 GPa
    The sign is pinned too: positive for the orientation `bulk_cell` builds. The next test
    gets the same sign from the bonds."""
    from ase.build import bulk

    from wse2_4dstem.relax.elastic import ElasticConfig, fit_shear_modulus, run, run_strains
    from wse2_4dstem.relax.forcefields import load_forcefield
    from wse2_4dstem.sites import current_site
    from wse2_4dstem.structures import BLOCK, LAYER, SUBLAYER

    site = current_site()
    strains = [-0.012, -0.008, -0.004, 0.0, 0.004, 0.008, 0.012]
    result = run(ElasticConfig(material="diamond", forcefield="rebo_diamond", strains=strains, repeat_xy=2,
                               full_stiffness=True), site, tmp_path / "trigonal").stiffness_GPa

    cubic = bulk("C", "diamond", a=3.5668, cubic=True).repeat((2, 2, 2))
    for name, value in ((LAYER, 0), (BLOCK, 0), (SUBLAYER, 1)):
        cubic.set_array(name, np.full(len(cubic), value, dtype=int))
    cubic.info.update(material="diamond", n_bottom=1, n_top=0, theta_actual=0.0)
    output = run_strains(cubic, load_forcefield("rebo_diamond"), site, tmp_path / "cubic",
                         ["xx", "tetragonal", "xy"], strains, 1e-8)
    modulus = {kind: fit_shear_modulus(strains, [output["energies"][kind][g] for g in strains],
                                       output["cell"]["vol"], factor)[0]
               for kind, factor in (("xx", 0.5), ("tetragonal", 1.0), ("xy", 0.5))}
    expected = _trigonal_from_cubic(modulus["xx"], modulus["xx"] - modulus["tetragonal"], modulus["xy"])

    for name in ("c11", "c14", "c33", "c44", "c66"):
        assert result[name] == pytest.approx(getattr(expected, name), rel=0.01), name
    assert result["c13"] == pytest.approx(expected.c13, abs=5.0)
    assert result["c14"] > 100.0


def test_full_stiffness_from_known_moduli():
    """The strain table, checked without LAMMPS: the quadratic energies of a known tensor,
    contracted with each strain, give all six constants back, the sign of C14 included. Moduli
    that break M(xy_xz) + M(xy_xz_minus) = 2·(C66 + C44) raise."""
    import dataclasses

    from wse2_4dstem.analysis.anisotropic_depth import stiffness_tensor
    from wse2_4dstem.relax.elastic import full_stiffness

    def modulus(tensor, **gamma):                       # E/V = ½·M·γ² for unit engineering strains
        strain = np.zeros((3, 3))
        for key, value in gamma.items():
            i, j = "xyz".index(key[0]), "xyz".index(key[1])
            strain[i, j] = strain[j, i] = value if i == j else value / 2
        return float(np.einsum("ij,ijkl,kl->", strain, tensor, strain))

    positive = _trigonal_from_cubic(*CUBIC_GPA)
    for stiffness in (positive, dataclasses.replace(positive, c14=-positive.c14)):
        tensor = stiffness_tensor(stiffness)
        moduli = {"xy": modulus(tensor, xy=1), "xz": modulus(tensor, xz=1), "xx": modulus(tensor, xx=1),
                  "zz": modulus(tensor, zz=1), "xx_zz": modulus(tensor, xx=1, zz=1),
                  "xy_xz": modulus(tensor, xy=1, xz=1), "xy_xz_minus": modulus(tensor, xy=1, xz=-1)}
        constants = full_stiffness(moduli)
        assert constants == pytest.approx(dataclasses.asdict(stiffness), rel=1e-9)
        with pytest.raises(ValueError, match="inconsistent"):
            full_stiffness({**moduli, "xy_xz": moduli["xy_xz"] * 1.05})


def test_sign_of_c14_follows_the_bond_directions():
    """The sign of C14 from geometry, with no elastic calculation: rotate the cubic tensor to the
    frame where the in-bilayer bonds (lower → upper atom) point the same way as in the built
    structure. For `bulk_cell` and for both blocks of a parallel and an antiparallel twisted
    stack, `block_frame` + `stiffness_tensor` must give that tensor. The antiparallel top block
    has the opposite sign."""
    from wse2_4dstem.analysis.anisotropic_depth import block_frame, stiffness_tensor
    from wse2_4dstem.materials import load_material
    from wse2_4dstem.relax.elastic import bulk_cell

    # bond directions of the crystal behind _rotated_cubic(azimuth 0)
    x, z = np.array([1.0, -1.0, 0.0]) / np.sqrt(2), np.ones(3) / np.sqrt(3)
    frame = np.array([x, np.cross(z, x), z])
    bonds = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / 4 @ frame.T
    reference = _threefold_azimuth(-bonds[bonds[:, 2] < 0])              # lower → upper atom of a bilayer

    def tensor_from_bonds(atoms, layer: int) -> np.ndarray:
        layers, sublayers = atoms.arrays["layer"], atoms.arrays["sublayer"]
        i, j, vectors = neighbor_list("ijD", atoms, 1.75)
        inside = ((layers[i] == layer) & (layers[j] == layer) & (sublayers[i] < 3) & (sublayers[j] < 3)
                  & (vectors[:, 2] > 0.1))
        return _rotated_cubic(*CUBIC_GPA, _threefold_azimuth(vectors[inside]) - reference)

    stiffness = _trigonal_from_cubic(*CUBIC_GPA)
    entry = load_material("diamond")
    bulk = bulk_cell(entry, entry.a_A, entry.d_interlayer_A, 2)
    assert np.allclose(stiffness_tensor(stiffness), tensor_from_bonds(bulk, 1), atol=1e-3)

    for interface in ("parallel", "antiparallel"):
        stack = _twisted("diamond", 2, interface)
        for block, layer in (("bottom", 0), ("top", 3)):
            azimuth, orientation = block_frame(stack.info, block)
            assert orientation == (180 if (interface, block) == ("antiparallel", "top") else 0)
            assert azimuth == (pytest.approx(stack.info["theta_actual"]) if block == "top" else 0.0)
            ours = stiffness_tensor(stiffness, azimuth, orientation)
            assert np.allclose(ours, tensor_from_bonds(stack, layer), atol=1e-3)
            flipped = stiffness_tensor(stiffness, azimuth, 180 - orientation)
            assert not np.allclose(flipped, tensor_from_bonds(stack, layer), atol=1.0)


@pytest.mark.lammps
def test_graphite_has_no_c14(tmp_path):
    """Bernal graphite is hexagonal, so the xy ± xz strains must give |C14| < 1 % of C44: a case
    where the right answer is known to be zero. Uses the 2-layer cell for speed: it leaves out
    some ILP pairs (see `stacking_periods`), but keeps the symmetry."""
    from wse2_4dstem.materials import load_material
    from wse2_4dstem.relax.elastic import bulk_cell, fit_shear_modulus, run_strains
    from wse2_4dstem.relax.forcefields import load_forcefield
    from wse2_4dstem.sites import current_site

    graphite = load_material("graphite")
    strains = [-0.012, -0.008, -0.004, 0.0, 0.004, 0.008, 0.012]
    kinds = ["xy", "xz", "xy_xz", "xy_xz_minus"]
    output = run_strains(bulk_cell(graphite, graphite.a_A, graphite.d_interlayer_A, 1),
                         load_forcefield("rebo_ilp_graphite"), current_site(), tmp_path, kinds, strains, 1e-8)
    m = {kind: fit_shear_modulus(strains, [output["energies"][kind][g] for g in strains], output["cell"]["vol"])[0]
         for kind in kinds}
    assert abs(m["xy_xz"] - m["xy_xz_minus"]) / 4 < 0.01 * m["xz"]
    assert m["xy_xz"] + m["xy_xz_minus"] == pytest.approx(2 * (m["xy"] + m["xz"]), rel=0.01)


def test_stiffness_tensor_symmetry_and_rotation():
    """C_ijkl has the minor and major symmetries and equals the rotated cubic tensor (built
    from the cubic axes) with the sign of C14 that goes with a 180° turn; a 120° rotation
    leaves it unchanged; 180° only flips the sign of C14; orientation=180 equals
    azimuth_deg=180."""
    import dataclasses

    from wse2_4dstem.analysis.anisotropic_depth import stiffness_tensor

    stiffness = _trigonal_from_cubic(*CUBIC_GPA)
    c = stiffness_tensor(stiffness)
    for other in (c.transpose(1, 0, 2, 3), c.transpose(0, 1, 3, 2), c.transpose(2, 3, 0, 1)):
        assert np.allclose(c, other)
    assert np.allclose(c, _rotated_cubic(*CUBIC_GPA, 180.0))
    assert np.allclose(c, stiffness_tensor(stiffness, azimuth_deg=120.0))
    flipped = stiffness_tensor(dataclasses.replace(stiffness, c14=-stiffness.c14))
    assert np.allclose(stiffness_tensor(stiffness, azimuth_deg=180.0), flipped)
    assert np.allclose(stiffness_tensor(stiffness, orientation=180), flipped)
    assert not np.allclose(c, flipped)
    assert np.allclose(stiffness_tensor(stiffness, 23.0), _rotated_cubic(*CUBIC_GPA, 203.0))


def test_anisotropic_inputs_raise():
    """A 5b run without ``stiffness_GPa`` and unstable constants raise, and so do a 2H material
    (no single frame), an unknown interface or block, G = 0 and an empty block."""
    import dataclasses

    from wse2_4dstem.analysis.anisotropic_depth import (TrigonalStiffness, block_frame, slab_displacements,
                                                        stiffness_tensor)

    stiffness = _trigonal_from_cubic(*CUBIC_GPA)
    constants = dataclasses.asdict(stiffness)
    assert TrigonalStiffness.from_summary({"stiffness_GPa": constants}) == stiffness
    for summary in ({}, {"stiffness_GPa": None}):
        with pytest.raises(ValueError, match="full_stiffness"):
            TrigonalStiffness.from_summary(summary)
    for bad in ({"c44": -1.0}, {"c14": 600.0}, {"c13": 2000.0}, {"c33": -10.0}):
        with pytest.raises(ValueError, match="not mechanically stable"):
            TrigonalStiffness.from_summary({"stiffness_GPa": {**constants, **bad}})

    info = {"material": "diamond", "interface": "parallel", "theta_actual": 2.0}
    with pytest.raises(ValueError, match="different orientations"):
        block_frame({**info, "material": "wse2"}, "top")
    with pytest.raises(ValueError, match="interface"):
        block_frame({**info, "interface": "none"}, "top")
    with pytest.raises(ValueError, match="block"):
        block_frame(info, "middle")
    tensor = stiffness_tensor(stiffness)
    with pytest.raises(ValueError, match="zero"):
        slab_displacements(tensor, np.zeros(2), np.ones(3), 2.0, 4, "top")
    with pytest.raises(ValueError, match="at least one layer"):
        slab_displacements(tensor, np.array([0.1, 0.0]), np.ones(3), 2.0, 0, "top")


@pytest.mark.parametrize("n_layers", [1, 2, 6, 48])
def test_anisotropic_slab_reduces_to_the_chain(n_layers):
    """C14 = 0 and a transverse U_0: `slab_displacements` equals U_0 · `chain_profile` with
    X = (C66/C44)(q·d)² to 1e-10, for both blocks, any direction of G, and X from 0.01 to 10.
    The longitudinal and vertical parts stay zero."""
    import dataclasses

    from wse2_4dstem.analysis.anisotropic_depth import slab_displacements, stiffness_tensor
    from wse2_4dstem.analysis.depth_comparison import chain_profile

    stiffness = dataclasses.replace(_trigonal_from_cubic(*CUBIC_GPA), c14=0.0)
    d = 2.06
    for x in (0.01, 0.5, 10.0):
        q = np.sqrt(x * stiffness.c44 / stiffness.c66) / d
        for angle in np.radians([0.0, 17.0, 100.0]):
            g = q * np.array([np.cos(angle), np.sin(angle)])
            u0 = (0.3 + 0.2j) * np.array([-np.sin(angle), np.cos(angle), 0.0])
            expected = chain_profile(x, n_layers)[:, None] * u0
            for block in ("bottom", "top"):
                u = slab_displacements(stiffness_tensor(stiffness, 11.0), g, u0, d, n_layers, block)
                assert np.allclose(u, expected, rtol=0, atol=1e-10)


@pytest.mark.parametrize("block", ["bottom", "top"])
def test_anisotropic_slab_matches_continuum_modes(block):
    """C14 ≠ 0 and a block many decay lengths thick: the solution matches the three decaying modes
    of the anisotropic continuum (a 6×6 eigenvalue problem solved here) down to z = 3/q, for
    a general complex U_0. At q·d = 0.05 within 0.1 % of |U_0|, and the error falls 4× when d
    is halved (a second-order discretisation). With the other sign of C14 the continuum
    result differs by more than 5 %, so a sign mistake would be caught."""
    import dataclasses

    from wse2_4dstem.analysis.anisotropic_depth import slab_displacements, stiffness_tensor

    stiffness = _trigonal_from_cubic(*CUBIC_GPA)
    q, angle = 0.1, np.radians(37.0)
    g = q * np.array([np.cos(angle), np.sin(angle)])
    u0 = np.array([0.2 - 0.1j, 0.3 + 0.25j, -0.05 + 0.1j])
    direction = 1.0 if block == "top" else -1.0

    def continuum(tensor, z):                            # u(z) = Σ v_k·exp(p_k·q·z), decaying away from z = 0
        n, m = np.array([*(g / q), 0.0]), np.array([0.0, 0.0, 1.0])
        qq, rr, tt = (np.einsum("j,ijkl,l->ik", a, tensor, b) for a, b in ((n, n), (n, m), (m, m)))
        companion = np.block([[np.zeros((3, 3)), np.eye(3)],
                              [np.linalg.solve(tt, qq), -1j * np.linalg.solve(tt, rr + rr.T)]])
        p, vectors = np.linalg.eig(companion)
        decaying = p.real * direction < 0
        assert decaying.sum() == 3
        modes = vectors[:3, decaying]
        return modes @ (np.linalg.solve(modes, u0)[:, None] * np.exp(np.outer(p[decaying], q * z)))

    errors = []
    tensor = stiffness_tensor(stiffness)
    for qd in (0.1, 0.05):
        d, depth = qd / q, np.arange(round(3 / qd) + 1)
        u = slab_displacements(tensor, g, u0, d, round(20 / qd), block)[depth]
        errors.append(np.abs(u - continuum(tensor, direction * depth * d).T).max() / np.linalg.norm(u0))
    assert errors[1] < 1e-3
    assert errors[0] / errors[1] == pytest.approx(4.0, rel=0.1)

    z = direction * np.linspace(0, 3 / q, 20)
    other = stiffness_tensor(dataclasses.replace(stiffness, c14=-stiffness.c14))
    assert np.abs(continuum(tensor, z) - continuum(other, z)).max() > 0.05 * np.linalg.norm(u0)


def _synthetic_maps(cell: np.ndarray, layers: dict[int, dict[tuple[int, int], np.ndarray]], spacing: float,
                    shift=(0.0, 0.0, 0.0), **meta):
    """2c maps of u(r) = shift + Σ_m 2·Re(U_m·e^{iG_m·r}) per layer ({layer: {(m1, m2): U_m}})."""
    from wse2_4dstem.groundtruth.fields import GroundTruthMaps

    corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]) @ cell
    x = np.arange(corners[:, 0].min(), corners[:, 0].max() + spacing, spacing)
    y = np.arange(corners[:, 1].min(), corners[:, 1].max() + spacing, spacing)
    xy = np.stack(np.meshgrid(x, y, indexing="xy"), axis=-1)
    reciprocal = 2 * np.pi * np.linalg.inv(cell).T
    fields = []
    for harmonics in layers.values():
        u = np.zeros((*xy.shape[:2], 3)) + np.asarray(shift)
        for m, amplitude in harmonics.items():
            u += 2 * (np.exp(1j * xy @ (np.array(m) @ reciprocal))[..., None] * np.asarray(amplitude)).real
        fields.append(np.moveaxis(u, -1, 0))
    return GroundTruthMaps(x=x, y=y, fields={"displacement": np.stack(fields)}, units={},
                           meta={"layers": list(layers), "cell_xy_A": cell.tolist(), **meta})


@pytest.mark.parametrize("samples", [30, 31])
def test_interface_harmonics_recover_a_known_field(samples):
    """A synthetic 2c map with known complex x, y and z amplitudes (several harmonics, general
    phases, a skewed periodic cell, plus a uniform shift): amplitudes and G come back within
    the interpolation error, the shift is gone, G and −G are complex conjugates, and NaN or a
    missing layer raises. The in-plane power per |G| agrees with `interface_spectrum`. With an
    even and an odd number of samples."""
    from wse2_4dstem.analysis.anisotropic_depth import interface_harmonics
    from wse2_4dstem.analysis.depth_comparison import interface_spectrum

    cell = np.array([[40.0, 3.0], [-12.0, 37.0]])
    truth = {(1, 0): np.array([0.10 + 0.05j, -0.20 + 0.02j, 0.04 - 0.03j]),
             (0, 1): np.array([-0.07j, 0.15, 0.02j]),
             (2, -1): np.array([0.03, 0.01 - 0.02j, -0.01])}
    maps = _synthetic_maps(cell, {3: truth}, 0.25, shift=(0.5, -0.3, 1.2))
    g, u = interface_harmonics(maps, 3, samples, min_share=1e-4)
    assert len(g) == 2 * len(truth)
    reciprocal = 2 * np.pi * np.linalg.inv(cell).T
    for m, amplitude in truth.items():
        for sign, expected in ((1, amplitude), (-1, amplitude.conj())):
            match = np.flatnonzero(np.all(np.isclose(g, sign * np.array(m) @ reciprocal), axis=1))
            assert len(match) == 1 and np.allclose(u[match[0]], expected, atol=1e-3)

    magnitude, share = interface_spectrum(maps, 3, samples)
    power = (np.abs(u[:, :2]) ** 2).sum(axis=1)
    for value in np.unique(np.round(np.linalg.norm(g, axis=1), 9)):
        ours = power[np.isclose(np.linalg.norm(g, axis=1), value)].sum() / power.sum()
        assert ours == pytest.approx(share[np.isclose(magnitude, value)].sum(), abs=1e-3)

    with pytest.raises(ValueError, match="no layer"):
        interface_harmonics(maps, 0, samples)
    maps.fields["displacement"][0, 2, 5, 5] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        interface_harmonics(maps, 3, samples)


def test_measure_case_adds_the_anisotropic_prediction(tmp_path):
    """Synthetic 2c map of a diamond stack (both blocks in their own frame) whose deeper layers
    come from `slab_displacements` (C14 ≠ 0): with ``anisotropic: true`` the prediction matches
    the measured w in both blocks, the chain doesn't, and everything else is the same as
    without it. With ``anisotropic: false`` there is no new key. A 5b run without
    ``stiffness_GPa``, or no 5b run, raises."""
    import dataclasses
    import json

    from wse2_4dstem.analysis.anisotropic_depth import block_frame, slab_displacements, stiffness_tensor
    from wse2_4dstem.analysis.depth_comparison import DepthCase, DepthComparisonConfig, measure_case
    from wse2_4dstem.groundtruth.fields import save_maps

    a, theta, n, d = 2.52, 5.0, 12, 2.06
    period = a / (2 * np.sin(np.radians(theta) / 2))
    cell = _hex_cell(period)
    reciprocal = 2 * np.pi * np.linalg.inv(cell).T
    info = {"material": "diamond", "theta_actual": theta, "a_used": a, "n_bottom": n, "n_top": n,
            "interface": "parallel", "moire_period_A": period}
    stiffness = _trigonal_from_cubic(*CUBIC_GPA)
    start = {(1, 0): np.array([0.02j, 0.10, 0.01]), (0, 1): np.array([-0.09, 0.03j, 0.01j]),
             (1, 1): np.array([0.05, -0.06 + 0.02j, -0.01]), (2, 1): np.array([0.01, 0.02, 0.0])}
    layers = {layer: {} for layer in range(2 * n)}
    for block, order in (("bottom", range(n - 1, -1, -1)), ("top", range(n, 2 * n))):
        tensor = stiffness_tensor(stiffness, *block_frame(info, block))
        for m, amplitude in start.items():
            u = slab_displacements(tensor, np.array(m) @ reciprocal, amplitude, d, n, block)
            for j, layer in enumerate(order):
                layers[layer][m] = u[j]
    maps = _synthetic_maps(cell, layers, 0.1, layer_heights_A=[d * layer for layer in layers],
                           structure_info=info, summary={})
    save_maps(maps, tmp_path / "gt" / "groundtruth.npz")
    constants = dataclasses.asdict(stiffness)
    for name, extra in (("el", {"stiffness_GPa": constants}), ("chain_only", {})):
        (tmp_path / name).mkdir()
        (tmp_path / name / "summary.json").write_text(json.dumps(
            {"c66_GPa": stiffness.c66, "c44_GPa": stiffness.c44, "d_A": d, "a_A": a, **extra}))

    def measure(anisotropic: bool, elastic: str | None = "el") -> dict:
        return measure_case(DepthCase(label="synthetic", groundtruth="gt", elastic=elastic),
                            DepthComparisonConfig(samples=30, anisotropic=anisotropic), tmp_path)

    with_c14, without = measure(True), measure(False)
    for block in ("bottom", "top"):
        new = with_c14["blocks"][block].pop("predicted_anisotropic")
        assert "predicted_anisotropic" not in without["blocks"][block]
        w = np.array(with_c14["blocks"][block]["w"])
        assert new[0] == pytest.approx(1.0)
        assert np.allclose(new, w, atol=2e-3)
        chain = np.array(with_c14["blocks"][block]["predicted_spectral"])
        assert np.abs(chain - w).max() > 5 * np.abs(np.array(new) - w).max()
    assert with_c14 == without
    with pytest.raises(ValueError, match="full_stiffness"):
        measure(True, "chain_only")
    with pytest.raises(ValueError, match="needs an elastic run"):
        measure(True, None)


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
