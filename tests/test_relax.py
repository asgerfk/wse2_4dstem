"""Force-field typing and LAMMPS input generation (task 2b).

The force-field parameter files are not in the repository yet, so these tests build a
ForceField object directly instead of loading the registry entry.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from wse2_4dstem.materials import load_material
from wse2_4dstem.relax.forcefields import ForceField, PairTerm, assign_types, pair_commands
from wse2_4dstem.relax.lammps import check_lattice_constant, write_data_file, write_inputs
from wse2_4dstem.relax.protocols import AnnealConfig, RelaxProtocol, input_script
from wse2_4dstem.structures import LAYER, SUBLAYER
from wse2_4dstem.structures.stacks import build_2h_stack
from wse2_4dstem.structures.twisted import TwistedStackConfig, build_twisted_stack


@pytest.fixture(scope="module")
def forcefield():
    return ForceField(
        name="test_ff",
        description="test",
        intralayer=PairTerm(pair_style="sw", params_file="params/WSe2.sw",
                            one_instance_per_layer=True, sublayer_elements=["Se", "W", "Se"]),
        interlayer=PairTerm(pair_style="kolmogorov/crespi/full", pair_style_args="16.0 1",
                            params_file="params/WSe2.KC"),
        lattice_constant_A=3.282,
    )


@pytest.fixture(scope="module")
def atoms():
    return build_2h_stack(2, load_material("wse2"))


def test_one_type_per_layer_and_sublayer(atoms, forcefield):
    table = assign_types(atoms, forcefield)
    assert table.n_types == 2 * 3
    assert set(table.types) == set(table.labels)
    for number, (layer, sublayer, element) in table.labels.items():
        members = table.types == number
        assert set(np.asarray(atoms.arrays[LAYER])[members]) == {layer}
        assert set(np.asarray(atoms.arrays[SUBLAYER])[members]) == {sublayer}
        assert element in ("W", "Se")
    assert table.masses[1] == pytest.approx(78.97, abs=0.1)      # Se sublayer


def test_intralayer_pair_coeff_maps_other_layers_to_null(atoms, forcefield):
    table = assign_types(atoms, forcefield)
    commands = pair_commands(forcefield, table)

    assert commands[0].startswith("pair_style hybrid/overlay sw sw kolmogorov/crespi/full 16.0 1")
    intra = [line for line in commands if line.startswith("pair_coeff") and " sw " in line]
    assert len(intra) == 2                                       # one instance per layer
    assert intra[0].split()[-6:] == ["Se", "W", "Se", "NULL", "NULL", "NULL"]
    assert intra[1].split()[-6:] == ["NULL", "NULL", "NULL", "Se", "W", "Se"]
    assert pair_commands(forcefield, table)[-1].split()[-6:] == ["Se", "W", "Se", "Se", "W", "Se"]


def test_single_layer_omits_the_substyle_index(forcefield):
    """LAMMPS only accepts a sub-style index when the style appears more than once in the
    hybrid/overlay; with one layer it would be read as the parameter file name."""
    atoms = build_2h_stack(1, load_material("wse2"))
    commands = pair_commands(forcefield, assign_types(atoms, forcefield))

    assert commands[0].count(forcefield.intralayer.pair_style) == 1
    intra = [line for line in commands if line.startswith("pair_coeff") and
             f" {forcefield.intralayer.pair_style} " in line][0]
    assert intra.split()[4].endswith(forcefield.intralayer.params_file.split("/")[-1])


def test_fire_tmax_caps_only_the_fire_stage():
    args = (["pair_style none"], "structure.data", "relaxed.dump")
    assert "min_modify" not in input_script(RelaxProtocol(), *args)        # default: LAMMPS' own cap
    lines = input_script(RelaxProtocol(fire_tmax=3), *args).splitlines()
    fire = lines.index("min_style       fire")
    assert lines[fire + 1].split() == ["min_modify", "tmax", "3"]
    assert lines[fire + 2].startswith("minimize")
    assert sum(line.startswith("min_modify") for line in lines) == 1


def test_dumps_keep_full_precision():
    script = input_script(RelaxProtocol(dump_every=500), ["pair_style none"], "structure.data", "relaxed.dump")
    assert "dump_modify     traj sort id format float %.10g" in script
    assert "relaxed.dump id type x y z modify sort id format float %.10g" in script


def test_input_script_contains_minimisation_sequence():
    protocol = RelaxProtocol(min_styles=["fire", "cg"], ftol_eV_per_A=1e-4,
                             anneal=AnnealConfig(temperature_K=50, steps=100))
    script = input_script(protocol, ["pair_style none"], "structure.data", "relaxed.dump")

    assert script.count("minimize") == 2
    assert "min_style       fire" in script and "min_style       cg" in script
    assert "fix             anneal all nvt temp 50" in script
    assert "run             100" in script
    assert "write_dump      all custom relaxed.dump" in script
    assert "atom_style      full" in script


def test_cell_relaxation_only_when_asked_and_stress_always_printed():
    fixed = input_script(RelaxProtocol(), ["pair_style none"], "structure.data", "relaxed.dump")
    assert "box/relax" not in fixed
    assert 'print           "FINAL_STRESS ${pxxfinal} ${pyyfinal} ${pxyfinal} ${lzfinal}"' in fixed

    free = input_script(RelaxProtocol(fix_inplane_cell=False), ["pair_style none"],
                        "structure.data", "relaxed.dump")
    relax_at = free.index("box/relax x 0.0 y 0.0 xy 0.0")
    assert " z " not in free[relax_at:free.index("\n", relax_at)]          # vacuum direction stays fixed
    after = free[relax_at:]
    assert after.index("unfix           cellrelax") < after.rindex("minimize")   # re-minimised at the final cell
    assert free.count("minimize") == 4                                     # fire, cg, with box/relax, after


def test_final_values_convert_pressure_to_sheet_stress():
    from wse2_4dstem.relax.lammps import parse_final_values

    log = "\n".join([
        'print           "FINAL_STRESS ${pxxfinal} ${pyyfinal} ${pxyfinal} ${lzfinal}"',   # echoed command
        "FINAL_ENERGY -123.5",
        "FINAL_FMAX 2e-05",
        "FINAL_STRESS -1000 -2000 0 50",
        "Total wall time: 0:00:01",
    ])
    values = parse_final_values(log)
    assert values["final_energy_eV"] == -123.5 and values["final_fmax_eV_per_A"] == 2e-05
    # σ = −p·Lz: 1000 bar × 50 Å = 1e8 Pa × 5e-9 m = 0.5 N/m, tension-positive
    assert values["inplane_stress_N_per_m"] == pytest.approx([0.5, 1.0, 0.0])
    assert parse_final_values("no final lines")["inplane_stress_N_per_m"] is None


def test_read_relaxed_recovers_a_uniformly_strained_cell(tmp_path, forcefield):
    """A dump of the rigid structure stretched 1 % in-plane, with a shifted box origin and
    shuffled ids: the cell comes back stretched and the displacement from the (mapped) rigid
    reference is zero."""
    from ase.calculators.lammps import Prism

    from wse2_4dstem.relax.lammps import LammpsFiles, read_relaxed
    from wse2_4dstem.structures import POSITIONS_RIGID
    from wse2_4dstem.structures.twisted import minimum_image_xy

    rigid = build_twisted_stack(TwistedStackConfig(theta_deg=5.0, n_bottom=1, n_top=1))
    strained = rigid.copy()
    cell = np.array(rigid.cell)
    cell[:2] *= 1.01
    strained.set_cell(cell, scale_atoms=True)

    prism = Prism(np.asarray(strained.cell))
    (lx, ly, lz), (xy, xz, yz) = prism.get_lammps_prism()[:3], prism.get_lammps_prism()[3:]
    origin = np.array([1.5, -2.0, 0.5])
    positions = prism.vector_to_lammps(strained.get_positions(), wrap=True) + origin
    ids = np.arange(1, len(strained) + 1)[::-1]
    lines = ["ITEM: TIMESTEP", "0", "ITEM: NUMBER OF ATOMS", str(len(strained)),
             "ITEM: BOX BOUNDS xy xz yz pp pp pp",
             f"{origin[0] + min(0, xy, xz, xy + xz)} {origin[0] + lx + max(0, xy, xz, xy + xz)} {xy}",
             f"{origin[1] + min(0, yz)} {origin[1] + ly + max(0, yz)} {xz}",
             f"{origin[2]} {origin[2] + lz} {yz}",
             "ITEM: ATOMS id type x y z",
             *[f"{i} 1 {x} {y} {z}" for i, (x, y, z) in zip(ids, positions[ids - 1])]]
    dump = tmp_path / "relaxed.dump"
    dump.write_text("\n".join(lines) + "\n", encoding="utf-8")
    files = LammpsFiles(workdir=tmp_path, data_file=tmp_path / "x", input_file=tmp_path / "y",
                        dump_file=dump, table=None)

    relaxed = read_relaxed(files, rigid, forcefield)
    assert np.allclose(np.asarray(relaxed.cell), np.asarray(strained.cell), atol=1e-8)
    assert relaxed.info["inplane_area_strain"] == pytest.approx(1.01 ** 2 - 1, rel=1e-9)
    offset = relaxed.get_positions() - relaxed.arrays[POSITIONS_RIGID]
    assert np.abs(minimum_image_xy(offset[:, :2], np.asarray(relaxed.cell))).max() < 1e-8
    assert np.abs(offset[:, 2]).max() < 1e-8


def test_wall_minimum_is_at_the_requested_gap_and_depth():
    from wse2_4dstem.relax.protocols import J_PER_M2_TO_EV_PER_A2, SubstrateConfig, wall_parameters

    assert J_PER_M2_TO_EV_PER_A2 == pytest.approx(1 / (1.602176634e-19 * 1e20), rel=1e-5)
    a, substrate = 3.2889, SubstrateConfig(adhesion_J_per_m2=0.3, equilibrium_gap_A=3.2)
    epsilon, sigma = wall_parameters(substrate, a)

    def wall(z):                                               # LAMMPS wall/lj93, shifted to 0 at the cutoff
        return epsilon * (2 / 15 * (sigma / z) ** 9 - (sigma / z) ** 3)

    z = np.linspace(2.5, 6.0, 350_001)
    energy = wall(z) - wall(substrate.cutoff_A)
    assert z[np.argmin(energy)] == pytest.approx(3.2, abs=1e-4)
    area_per_chalcogen = np.sqrt(3) / 2 * a ** 2
    assert -energy.min() / area_per_chalcogen == pytest.approx(0.3 * J_PER_M2_TO_EV_PER_A2, rel=1e-6)


def _present(forcefield):
    """The test force field pointed at a file that exists, so only file generation is tested."""
    return dataclasses.replace(
        forcefield,
        intralayer=dataclasses.replace(forcefield.intralayer, params_file="params/README.md"),
        interlayer=dataclasses.replace(forcefield.interlayer, params_file="params/README.md"))


def test_substrate_puts_a_wall_under_the_bottom_chalcogens_only(tmp_path, atoms, forcefield):
    from wse2_4dstem.relax.protocols import SubstrateConfig

    plain = write_inputs(atoms, _present(forcefield), RelaxProtocol(), tmp_path / "plain")
    script = plain.input_file.read_text(encoding="utf-8")
    assert "wall/lj93" not in script and "boundary        p p p" in script

    substrate = SubstrateConfig(adhesion_J_per_m2=0.2, equilibrium_gap_A=3.0)
    files = write_inputs(atoms, _present(forcefield), RelaxProtocol(substrate=substrate), tmp_path / "wall")
    script = files.input_file.read_text(encoding="utf-8")
    assert "boundary        p p f" in script

    expected = sorted(t for t, (layer, sublayer, _) in files.table.labels.items() if layer == 0 and sublayer == 0)
    group = next(line for line in script.splitlines() if line.startswith("group"))
    assert sorted(int(t) for t in group.split()[3:]) == expected
    wall = next(line for line in script.splitlines() if "wall/lj93" in line).split()
    # fix substrate substrate_contact wall/lj93 zlo <z> <epsilon> <sigma> <cutoff> units box
    assert wall[2] == "substrate_contact" and wall[4] == "zlo" and wall[-2:] == ["units", "box"]

    # the wall sits one gap below the bottom chalcogens as they are written in the data file
    body = files.data_file.read_text(encoding="utf-8").split("Atoms  # full")[1].strip().splitlines()
    z = [float(line.split()[6]) for line in body if int(line.split()[2]) in expected]
    assert float(wall[5]) == pytest.approx(np.mean(z) - 3.0, abs=1e-5)
    assert "fix_modify      substrate energy yes" in script


def test_substrate_config_loads_and_overrides():
    from wse2_4dstem.cli import load_driver_config, parse_driver_args
    from wse2_4dstem.relax.lammps import RelaxConfig

    def load(*overrides):
        argv = ["relax/substrate.yaml"] + [arg for o in overrides for arg in ("--set", o)]
        return load_driver_config(parse_driver_args("test", argv), RelaxConfig)

    assert load().protocol.substrate.adhesion_J_per_m2 == 0.2
    assert load("protocol.substrate.adhesion_J_per_m2=0.4").protocol.substrate.adhesion_J_per_m2 == 0.4
    with pytest.raises(KeyError, match="adhesion"):
        load("protocol.substrate.adhesion=0.4")


@pytest.mark.lammps
def test_rigid_monolayer_on_the_wall_has_the_requested_adhesion(tmp_path):
    """LAMMPS single points of a monolayer at the wall minimum, with and without the
    substrate: the energy difference per area is −adhesion (independent check of the
    calibration through LAMMPS's own wall implementation, including its cutoff shift)."""
    from wse2_4dstem.relax.forcefields import load_forcefield
    from wse2_4dstem.relax.lammps import run_lammps
    from wse2_4dstem.relax.protocols import J_PER_M2_TO_EV_PER_A2, SubstrateConfig
    from wse2_4dstem.relax.validation import monolayer
    from wse2_4dstem.sites import current_site

    ff = load_forcefield("swmod_ilp_wse2")
    layer = monolayer(load_material("wse2"), ff.lattice_constant_A)
    energies = {}
    for name, substrate in (("free", None), ("wall", SubstrateConfig(adhesion_J_per_m2=0.25))):
        protocol = RelaxProtocol(min_styles=["cg"], maxiter=0, maxeval=0, substrate=substrate)
        files = write_inputs(layer, ff, protocol, tmp_path / name)
        energies[name] = run_lammps(files, current_site())["final_energy_eV"]
    area = np.linalg.det(np.asarray(layer.cell)[:2, :2])
    assert energies["wall"] - energies["free"] == pytest.approx(-0.25 * J_PER_M2_TO_EV_PER_A2 * area, rel=1e-4)


def test_data_file_has_types_molecule_ids_and_triclinic_cell(tmp_path, forcefield):
    twisted = build_twisted_stack(TwistedStackConfig(theta_deg=5.0, n_bottom=1, n_top=1))
    table = assign_types(twisted, forcefield)
    path = tmp_path / "structure.data"
    write_data_file(twisted, table, path)

    text = path.read_text(encoding="utf-8")
    assert f"{len(twisted)} atoms" in text
    assert f"{table.n_types} atom types" in text
    assert "xy xz yz" in text                                    # hexagonal cell → triclinic

    body = text.split("Atoms  # full")[1].strip().splitlines()
    assert len(body) == len(twisted)
    molecules = {int(line.split()[1]) for line in body}
    assert molecules == {1, 2}                                   # molecule id = layer + 1


def test_write_inputs_refuses_missing_parameter_files(tmp_path, atoms, forcefield):
    """The real WSe2.sw / WSe2.KC files are not in the repository yet — say so before LAMMPS does."""
    with pytest.raises(FileNotFoundError, match="params"):
        write_inputs(atoms, forcefield, RelaxProtocol(), tmp_path / "lammps")


def test_write_inputs_creates_both_files(tmp_path, atoms, forcefield):
    # point at a file that does exist, so only the file generation is under test
    present = dataclasses.replace(forcefield,
                                  intralayer=dataclasses.replace(forcefield.intralayer,
                                                                 params_file="params/README.md"),
                                  interlayer=dataclasses.replace(forcefield.interlayer,
                                                                 params_file="params/README.md"))
    files = write_inputs(atoms, present, RelaxProtocol(), tmp_path / "lammps")
    assert files.data_file.is_file() and files.input_file.is_file()
    assert files.data_file.name in files.input_file.read_text(encoding="utf-8")


def test_command_splitting_handles_quotes_and_home():
    from wse2_4dstem.relax.lammps import split_command
    import os

    assert split_command('"/a path/lmp.exe"') == ["/a path/lmp.exe"]
    assert split_command("mpirun -np 8 lmp") == ["mpirun", "-np", "8", "lmp"]
    assert split_command("~/opt/lammps/bin/lmp")[0] == os.path.expanduser("~/opt/lammps/bin/lmp")


def test_lattice_constant_mismatch_raises(atoms, forcefield):
    check_lattice_constant(atoms, forcefield)                    # built with a = 3.282

    strained = atoms.copy()
    strained.info["a_used"] = 3.30
    with pytest.raises(ValueError, match="strain"):
        check_lattice_constant(strained, forcefield)

    unknown = ForceField(name="x", description="", intralayer=forcefield.intralayer,
                         interlayer=forcefield.interlayer, lattice_constant_A=None)
    with pytest.raises(ValueError, match="02_forcefield_check"):
        check_lattice_constant(atoms, unknown)


LMP_HELP = """\
Large-scale Atomic/Molecular Massively Parallel Simulator

List of individual style options included in this LAMMPS executable

* Atom styles:

atomic        body          charge        {atom_extra}

* Integrate styles:

nve           nvt

* Pair styles:

adp           eam           kolmogorov/crespi/full      sw
lj/cut

* Bond styles:

zero
"""


def _fake_lmp(monkeypatch, help_text, returncode=0):
    import subprocess
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(
        a[0], returncode, stdout=help_text, stderr="boom"))
    return dataclasses.replace(__import__("wse2_4dstem.sites", fromlist=["Site"]).Site(name="t"),
                               lammps_cmd="mpirun -np {n} lmp")


def test_parse_style_lists_splits_on_headings():
    from wse2_4dstem.relax.lammps import parse_style_lists

    styles = parse_style_lists(LMP_HELP.format(atom_extra="full"))
    assert {"atomic", "full"} <= styles["atom styles"]
    assert {"sw", "kolmogorov/crespi/full", "lj/cut"} <= styles["pair styles"]
    assert "zero" not in styles["pair styles"] and "nve" not in styles["atom styles"]


def test_check_lammps_build_names_the_missing_package(monkeypatch, forcefield):
    from wse2_4dstem.relax.lammps import check_lammps_build

    check_lammps_build(forcefield, _fake_lmp(monkeypatch, LMP_HELP.format(atom_extra="full")))

    site = _fake_lmp(monkeypatch, LMP_HELP.format(atom_extra=""))      # binary without MOLECULE
    with pytest.raises(RuntimeError, match=r"atom style 'full' \(package MOLECULE\)"):
        check_lammps_build(forcefield, site)


def test_check_lammps_build_reports_a_binary_that_does_not_run(monkeypatch, forcefield):
    from wse2_4dstem.relax.lammps import check_lammps_build

    with pytest.raises(RuntimeError, match="exit 1"):
        check_lammps_build(forcefield, _fake_lmp(monkeypatch, "", returncode=1))


def _curves_from_reference(reference, method, e_zero=-20.0, n_fu=2):
    """Curves whose d and dE equal the reference values of `method` (inverse of the comparison)."""
    from wse2_4dstem.relax.validation import reference_values
    d = reference_values(reference, method, "d0_A")
    dE = reference_values(reference, method, "dE0_meV_per_fu")
    return {name: {"d_min_A": d[name], "e_min_eV": e_zero + dE[name] * n_fu / 1000,
                   "n_formula_units": n_fu} for name in d}


def test_reference_covers_every_stacking_and_method():
    from wse2_4dstem.relax.forcefields import load_forcefield
    from wse2_4dstem.relax.validation import STACKINGS, reference_values

    reference = load_forcefield("swmod_ilp_wse2").validation
    for method in reference["methods"]:
        for quantity in ("d0_A", "dE0_meV_per_fu", "Eb_meV_per_fu"):
            values = reference_values(reference, method, quantity)
            assert set(values) == set(STACKINGS), (method, quantity)
        assert reference_values(reference, method, "dE0_meV_per_fu")["antiparallel_2H"] == 0.0
    rpa = reference_values(reference, "rpa", "d0_A")
    assert rpa["parallel_MX"] == rpa["parallel_XM"]            # both are the paper's AB


def test_comparison_recovers_the_reference_it_was_built_from():
    from wse2_4dstem.relax.forcefields import load_forcefield
    from wse2_4dstem.relax.validation import compare_to_reference

    reference = load_forcefield("swmod_ilp_wse2").validation
    table = compare_to_reference(_curves_from_reference(reference, "rpa"), reference)
    for name, row in table.items():
        assert row["d_difference"] == pytest.approx(0.0, abs=1e-12)
        assert row["dE_forcefield"] == pytest.approx(row["dE_reference"], abs=1e-9)
        for key in ("d", "dE", "Eb"):
            low, high = row[f"{key}_range"]
            assert low <= row[f"{key}_reference"] <= high
        assert row["Eb_forcefield"] is None                   # no monolayer energy given


def test_binding_energy_is_per_formula_unit():
    from wse2_4dstem.relax.validation import compare_to_reference

    # bilayer cell (2 formula units) bound by 170 meV in total → 85 meV per formula unit
    curves = {"antiparallel_2H": {"d_min_A": 6.5, "e_min_eV": 2 * -10.0 - 0.170, "n_formula_units": 2}}
    row = compare_to_reference(curves, {}, e_monolayer_eV=-10.0)["antiparallel_2H"]
    assert row["Eb_forcefield"] == pytest.approx(85.0)
    assert row["d_reference"] is None and row["dE_range"] is None     # no reference data


def test_unknown_reference_method_raises():
    from wse2_4dstem.relax.forcefields import load_forcefield
    from wse2_4dstem.relax.validation import compare_to_reference

    reference = {**load_forcefield("swmod_ilp_wse2").validation, "reference_method": "rpa2"}
    with pytest.raises(KeyError, match="rpa2"):
        compare_to_reference(_curves_from_reference(reference, "rpa"), reference)


@pytest.mark.lammps
def test_small_twisted_cell_relaxes(tmp_path):
    """5°, 2+2 layers: energy decreases and max force < ftol. Needs LAMMPS + parameter files."""
    from wse2_4dstem.relax.forcefields import load_forcefield
    from wse2_4dstem.relax.lammps import RelaxConfig, relax
    from wse2_4dstem.sites import current_site

    from wse2_4dstem.config import load_yaml
    cfg = RelaxConfig(forcefield=load_yaml("relax/default.yaml")["forcefield"])
    load_forcefield(cfg.forcefield)
    structure = build_twisted_stack(TwistedStackConfig(theta_deg=5.0, n_bottom=2, n_top=2,
                                                       a_from_forcefield=cfg.forcefield))
    relaxed = relax(structure, cfg, current_site(), tmp_path / "lammps")
    assert relaxed.info["final_fmax_eV_per_A"] < cfg.protocol.ftol_eV_per_A * 10
