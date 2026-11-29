"""Task 5b — lattice constant and the two shear constants that set how fast a twist
relaxation decays with depth, from the same force field that relaxes the twisted stack.

Why these two. The reconstruction displacement is mostly rotational (in-plane, transverse to
its wavevector), so a Fourier component u ∝ e^{iq·r} f(z) of it obeys, in a transversely
isotropic crystal,

    C66 q² f = C44 f''            →  f ∝ exp(−κ z),  κ = q·√(C66 / C44)

C66 = in-plane shear, C44 = shear of the layers over each other. Layered as a chain of layers
spaced d (each layer one displacement), the same balance reads

    u_{j+1} + u_{j−1} − 2 u_j = X u_j,   X = (C66 / C44)·(q d)²

whose decaying solution is u_j = λ^j with λ + 1/λ − 2 = X (→ exp(−√X) for small X, the
continuum limit). Graphite has C66/C44 ≈ 100 (experiment), diamond ≈ 1, so at equal q the
relaxation should reach about 10× less far into graphite (in Å). These are predictions; the
depth comparison (task 5c) tests them against the relaxed structures.

Both constants are *relaxed-ion* values (atoms re-minimised at each strain), as the static
relaxation of a twisted stack is. The shears are applied to a periodic bulk cell in a
rectangular a × √3a cell. Its height is one stacking period for diamond (3 bilayers along
[111]). With an interlayer potential (ILP/KC) it is as many periods as it takes to put a layer
and its periodic image along z beyond the potential's cutoff (`stacking_periods`; graphite 6
layers, WSe₂ 4): both have the same molecule ID, and the potential skips pairs with equal IDs,
so a shorter cell silently loses attraction. One period of graphite (2 layers) gave d 3.368 Å
and C44 2.89 GPa instead of 3.3285 Å and 3.12 GPa. All in one LAMMPS run: relax the cell to
zero stress, then

    C66: change of the xy tilt (engineering strain γ = Δxy / ly)  →  E/V = ½ C66 γ²
    C44: change of the xz tilt (γ = Δxz / lz)                      →  E/V = ½ C44 γ²

For diamond along [111] the trigonal symmetry couples xz shear to in-plane strain (C14);
the cell is held fixed except for the tilt, which matches a buried layer in the twist
boundary. Cubic-axis cross-check (tested): C44' = (C11 − C12 + C44)/3,
C66' = (C11 − C12 + 4·C44)/6.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from ase import Atoms

from wse2_4dstem.materials import Material, load_material
from wse2_4dstem.relax.forcefields import (ForceField, assign_types, check_params_files,
                                           load_forcefield, pair_commands)
from wse2_4dstem.relax.lammps import LammpsFiles, check_lammps_build, run_lammps, write_data_file
from wse2_4dstem.sites import Site
from wse2_4dstem.structures import BLOCK, LAYER, SUBLAYER
from wse2_4dstem.structures.io import finalize_structure
from wse2_4dstem.structures.layers import CHALCOGEN_OFFSET, lattice_vectors, stacking_sequence

GPA_PER_EV_PER_A3 = 160.21766

@dataclass
class ElasticConfig:
    """Config for scripts/05b_elastic_constants.py."""
    material: str = "graphite"
    forcefield: str = "rebo_ilp_graphite"
    strains: list[float] = field(default_factory=lambda: [-0.012, -0.008, -0.004, 0.0, 0.004, 0.008, 0.012])  # engineering γ
    repeat_xy: int = 3                 # repeats of the rectangular a × √3a cell (LAMMPS copes with cells below the
                                       # 16 Å ILP cutoff; more repeats only cost time)
    ftol_eV_per_A: float = 1.0e-8      # tight: the shear energies are second order in γ
    full_stiffness: bool = False       # also C11, C13, C14, C33 (task 5d: depth prediction with C14)
    n_procs: int | None = None


# Task 5d: extra strains for the full trigonal stiffness (x ∥ a1, z ∥ [111]), all with
# E/V = ½·M·γ² and relaxed ions. They add to xy (M = C66) and xz (M = C44):
#   kind         applied strain                  M
#   xx           ε_x = γ                         C11
#   zz           ε_z = γ                         C33
#   xx_zz        ε_x = ε_z = γ                   C11 + C33 + 2·C13
#   xy_xz        γ_xy = γ_xz = γ                 C66 + C44 + 2·C14   (C56 = C14)
#   xy_xz_minus  γ_xy = γ, γ_xz = −γ             C66 + C44 − 2·C14
# C14 = (M(xy_xz) − M(xy_xz_minus)) / 4, so its sign comes out for the crystal as `bulk_cell`
# builds it. M(xy_xz) + M(xy_xz_minus) = 2·(C66 + C44) is a check against the xy and xz fits.
FULL_STIFFNESS_KINDS = ("xx", "zz", "xx_zz", "xy_xz", "xy_xz_minus")

# tetragonal: x by 1 + γ, y by 1 − γ (E/V = (C11 − C12)·γ², cubic cells)
STRAIN_KINDS = ("xy", "xz", "tetragonal", *FULL_STIFFNESS_KINDS)


@dataclass
class ElasticResult:
    a_A: float                         # in-plane lattice constant at zero stress
    d_A: float                         # layer (bilayer) spacing at zero stress
    c66_GPa: float
    c44_GPa: float
    volume_A3: float                   # of the cell the energies belong to
    n_atoms: int
    n_layers: int                      # layers along z in the cell (see `stacking_periods`)
    strains: list[float] = field(default_factory=list)
    energies_eV: dict[str, list[float]] = field(default_factory=dict)   # strain kind → E(γ) − E(0)
    fit_residual: dict[str, float] = field(default_factory=dict)        # relative rms of the polynomial fit
    aspect_check: float = 0.0          # ly / (√3·lx) − 1 of the relaxed cell (0 for a hexagonal lattice)
    stiffness_GPa: dict[str, float] | None = None   # c11, c13, c14, c33, c44, c66 with full_stiffness (task 5d)

    @property
    def anisotropy(self) -> float:
        """√(C66 / C44): κ / q in the continuum limit."""
        return (self.c66_GPa / self.c44_GPa) ** 0.5


def interlayer_cutoff(ff: ForceField) -> float | None:
    """Cutoff (Å) of the interlayer term: the first number of its ``pair_style_args``
    (KC and ILP); None without an interlayer term."""
    if ff.interlayer is None:
        return None
    try:
        return float(ff.interlayer.pair_style_args.split()[0])
    except (IndexError, ValueError):
        raise ValueError(f"force field '{ff.name}': the interlayer pair_style_args must start with the cutoff "
                         f"in Å, got {ff.interlayer.pair_style_args!r}") from None


def stacking_periods(material: Material, ff: ForceField, d_A: float, margin_A: float = 1.0) -> int:
    """Stacking periods the bulk cell needs along z. Without an interlayer term: 1. With one:
    the fewest for which a layer's closest atoms to its own periodic image (cell height minus
    the layer's thickness) stay beyond the cutoff by `margin_A`, which covers the change in
    cell height during the relaxation."""
    cutoff = interlayer_cutoff(ff)
    if cutoff is None:
        return 1
    heights = [atom.z_A for atom in material.layer_basis()]
    needed = cutoff + margin_A + max(heights) - min(heights)
    return max(1, math.ceil(needed / (len(material.stacking_period()) * d_A)))


def bulk_cell(material: Material, a_A: float, d_A: float, repeat_xy: int, periods: int = 1) -> Atoms:
    """Periodic bulk of `periods` stacking periods (2 layers each for 2H and Bernal, 3 bilayers
    for ABC diamond), built from ``Material.layer_basis()`` and the material's stacking, in the
    rectangular a × √3·a cell (two lattice points), repeated `repeat_xy` times in x and y.
    Every layer gets its own ``layer`` index, hence its own molecule ID; use `stacking_periods`
    for a force field with an interlayer term. Rectangular so the xy tilt starts at zero and a
    shear never runs into LAMMPS' tilt limit. No termination; contract tags set with
    n_bottom = layers in the cell, n_top = 0."""
    n_layers = periods * len(material.stacking_period())
    sequence = stacking_sequence(n_layers, 0, material.stacking)
    basis = lattice_vectors(a_A)
    points = np.array([[0.0, 0.0], basis[1]])
    atom_basis = material.layer_basis()
    z0 = -min(atom.z_A for atom in atom_basis)

    symbols, positions, layers, sublayers = [], [], [], []
    for index, (orientation, frac) in enumerate(sequence):
        site = {"lattice": np.asarray(frac) @ basis,
                "offset": (np.asarray(frac) + np.asarray(CHALCOGEN_OFFSET[orientation])) @ basis}
        for atom in atom_basis:
            for point in points:
                symbols.append(atom.element)
                positions.append([*(point + site[atom.site]), z0 + index * d_A + atom.z_A])
                layers.append(index)
                sublayers.append(atom.sublayer)

    cell = np.diag([a_A, math.sqrt(3) * a_A, n_layers * d_A])
    atoms = Atoms(symbols=symbols, positions=positions, cell=cell, pbc=True)
    atoms.set_array(LAYER, np.array(layers, dtype=int))
    atoms.set_array(BLOCK, np.zeros(len(atoms), dtype=int))
    atoms.set_array(SUBLAYER, np.array(sublayers, dtype=int))
    atoms = atoms.repeat((repeat_xy, repeat_xy, 1))
    atoms.wrap()
    return finalize_structure(atoms, material=material.name, n_bottom=n_layers, n_top=0, interface="none",
                              theta_requested=0.0, theta_actual=0.0, m=0, r=0, a_used=float(a_A))


def strain_script(ff: ForceField, pair_lines: list[str], data_file: str, kinds: list[str],
                  strains: list[float], ftol: float) -> str:
    """LAMMPS input: relax the cell to zero stress (``box/relax tri``, three rounds with an atom
    minimisation in between), store it, then for each kind and strain set the box to the
    equilibrium box deformed by γ (``change_box … remap``), minimise the atoms at fixed box and
    print ``STRAIN_ENERGY <kind> <γ> <E>``. Each strain is applied to the stored equilibrium
    values, so strains do not compound."""
    minimize = f"minimize        0.0 {ftol} 200000 2000000"
    lines = [
        "# generated by wse2_4dstem.relax.elastic.strain_script",
        f"units           {ff.units}",
        "dimension       3",
        "boundary        p p p",
        f"atom_style      {ff.atom_style}",
        "atom_modify     map array sort 0 0.0",
        f"read_data       {data_file}",
        *pair_lines,
        "neighbor        2.0 bin",
        "neigh_modify    every 1 delay 0 check yes one 20000 page 400000",   # ILP: 16 Å over many images of a small cell
        "thermo          1000",
        "min_style       cg",
    ]
    for _ in range(3):
        lines += ["fix             cellrelax all box/relax tri 0.0 vmax 0.0005 nreset 50",
                  f"minimize        1e-15 {ftol} 200000 2000000",
                  "unfix           cellrelax",
                  minimize]
    for name in ("xlo", "xhi", "ylo", "yhi", "zlo", "zhi", "xy", "xz", "yz", "lx", "ly", "lz", "vol"):
        lines.append(f"variable        {name}0 equal $({name}:%.12f)")
    lines += ['print           "EQ_CELL $(lx:%.12f) $(ly:%.12f) $(lz:%.12f) $(xy:%.12f) $(xz:%.12f) $(yz:%.12f) $(vol:%.12f)"',
              'print           "EQ_ENERGY $(pe:%.12f)"']

    reset = ("change_box      all x final ${xlo0} ${xhi0} y final ${ylo0} ${yhi0} z final ${zlo0} ${zhi0} "
             "xy final ${xy0} xz final ${xz0} yz final ${yz0} remap units box")
    for kind in kinds:
        if kind not in STRAIN_KINDS:
            raise ValueError(f"unknown strain kind {kind!r} (known: {STRAIN_KINDS})")
        for strain in strains:
            stretch = {axis: f"{axis} final ${{{axis}lo0}} $(v_{axis}lo0 + v_l{axis}0*(1 + {strain!r}))" for axis in "xz"}
            tilt_xy = f"xy final $(v_xy0 + {strain!r}*v_ly0)"
            change = {
                "xy": tilt_xy,
                "xz": f"xz final $(v_xz0 + {strain!r}*v_lz0)",
                "xx": stretch["x"],
                "zz": stretch["z"],
                "xx_zz": f"{stretch['x']} {stretch['z']}",
                "xy_xz": f"{tilt_xy} xz final $(v_xz0 + {strain!r}*v_lz0)",
                "xy_xz_minus": f"{tilt_xy} xz final $(v_xz0 - {strain!r}*v_lz0)",
                "tetragonal": f"{stretch['x']} y final ${{ylo0}} $(v_ylo0 + v_ly0*(1 - {strain!r}))",
            }[kind]
            lines += [reset, f"change_box      all {change} remap units box", minimize,
                      f'print           "STRAIN_ENERGY {kind} {strain!r} $(pe:%.12f)"']
        lines += [reset, minimize]
    return "\n".join(lines) + "\n"


def parse_strain_output(text: str) -> dict:
    """EQ_CELL / EQ_ENERGY / STRAIN_ENERGY lines → {"cell": {lx, ly, lz, xy, xz, yz, vol},
    "energy_eV", "energies": {kind: {γ: E}}}."""
    cell_match = re.search(r"^EQ_CELL((?:\s+-?[\d.eE+-]+){7})", text, re.MULTILINE)
    energy_match = re.search(r"^EQ_ENERGY\s+(-?[\d.eE+-]+)", text, re.MULTILINE)
    if not cell_match or not energy_match:
        raise RuntimeError("LAMMPS output has no EQ_CELL/EQ_ENERGY line (did the cell relaxation finish?)")
    values = [float(value) for value in cell_match.group(1).split()]
    energies: dict[str, dict[float, float]] = {}
    for kind, strain, energy in re.findall(r"^STRAIN_ENERGY\s+(\w+)\s+(\S+)\s+(\S+)", text, re.MULTILINE):
        energies.setdefault(kind, {})[float(strain)] = float(energy)
    return {"cell": dict(zip(("lx", "ly", "lz", "xy", "xz", "yz", "vol"), values)),
            "energy_eV": float(energy_match.group(1)), "energies": energies}


def run_strains(atoms: Atoms, ff: ForceField, site: Site, workdir: Path, kinds: list[str],
                strains: list[float], ftol: float, n_procs: int | None = None) -> dict:
    """Write the data file and `strain_script`, run LAMMPS, parse the log (`parse_strain_output`)."""
    check_params_files(ff)
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    table = assign_types(atoms, ff)
    files = LammpsFiles(workdir=workdir, data_file=workdir / "bulk.data", input_file=workdir / "in.elastic",
                        dump_file=workdir / "unused.dump", table=table)
    write_data_file(atoms, table, files.data_file, atom_style=ff.atom_style)
    files.input_file.write_text(strain_script(ff, pair_commands(ff, table), files.data_file.name, kinds,
                                              strains, ftol), encoding="utf-8")
    run_lammps(files, site, n_procs)
    return parse_strain_output((workdir / "log.lammps").read_text(encoding="utf-8", errors="replace"))


def fit_shear_modulus(strains: list[float], energies_eV: list[float], volume_A3: float,
                      factor: float = 0.5) -> tuple[float, float]:
    """(C in GPa, relative rms residual) from E(γ) = E0 + c1·γ + c2·γ² + c3·γ³ + c4·γ⁴ and
    E/V = factor·C·γ² (factor ½ for an engineering shear, 1 for the tetragonal C11 − C12).
    The odd terms absorb a residual stress and third-order elasticity, the quartic term
    anharmonicity, so C is the curvature at γ = 0. The residual is the rms misfit relative to
    the rms of E − E0, so a noisy minimisation shows up. Needs at least 6 strains."""
    gamma = np.asarray(strains, dtype=float)
    energy = np.asarray(energies_eV, dtype=float)
    if len(gamma) < 6:
        raise ValueError(f"need ≥ 6 strains for a quartic fit with a residual, got {len(gamma)}")
    design = np.vander(gamma, 5, increasing=True)
    coefficients, *_ = np.linalg.lstsq(design, energy, rcond=None)
    misfit = energy - design @ coefficients
    spread = energy - coefficients[0]
    residual = float(np.sqrt(np.mean(misfit ** 2)) / max(np.sqrt(np.mean(spread ** 2)), 1e-300))
    modulus = coefficients[2] / (factor * volume_A3) * GPA_PER_EV_PER_A3
    return float(modulus), residual


def full_stiffness(moduli_GPa: dict[str, float], tol: float = 0.01) -> dict[str, float]:
    """{"xy", "xz", *FULL_STIFFNESS_KINDS} → fitted M (GPa) to {"c11", "c13", "c14", "c33",
    "c44", "c66"}, using the table at FULL_STIFFNESS_KINDS. Raises if
    M(xy_xz) + M(xy_xz_minus) differs from 2·(C66 + C44) by more than `tol` (relative)."""
    m = moduli_GPa
    combined, separate = m["xy_xz"] + m["xy_xz_minus"], 2 * (m["xy"] + m["xz"])
    if abs(combined / separate - 1) > tol:
        raise ValueError(f"the combined shears are inconsistent: M(xy_xz) + M(xy_xz_minus) = {combined:.2f} GPa, "
                         f"but 2·(C66 + C44) = {separate:.2f} GPa")
    return {"c11": m["xx"], "c13": (m["xx_zz"] - m["xx"] - m["zz"]) / 2,
            "c14": (m["xy_xz"] - m["xy_xz_minus"]) / 4,
            "c33": m["zz"], "c44": m["xz"], "c66": m["xy"]}


def run(cfg: ElasticConfig, site: Site, workdir: Path) -> ElasticResult:
    """bulk_cell at the material's experimental a and d, tall enough for the interlayer cutoff
    (`stacking_periods`) → `run_strains` (cell relaxed to zero stress, then xy and xz shears)
    → `fit_shear_modulus` for C66 and C44; with ``cfg.full_stiffness`` also the
    FULL_STIFFNESS_KINDS strains → `full_stiffness`. Raises if the relaxed cell ends up too
    short for the cutoff."""
    kinds = ["xy", "xz", *(FULL_STIFFNESS_KINDS if cfg.full_stiffness else ())]
    material = load_material(cfg.material)
    ff = load_forcefield(cfg.forcefield)
    check_lammps_build(ff, site)
    periods = stacking_periods(material, ff, material.d_interlayer_A)
    atoms = bulk_cell(material, material.a_A, material.d_interlayer_A, cfg.repeat_xy, periods)
    output = run_strains(atoms, ff, site, workdir, kinds, cfg.strains, cfg.ftol_eV_per_A, cfg.n_procs)

    cell = output["cell"]
    n_layers = int(atoms.info["n_bottom"])
    d_A = cell["lz"] / n_layers
    if stacking_periods(material, ff, d_A, margin_A=0.0) > periods:
        raise RuntimeError(f"the relaxed bulk cell is only {cell['lz']:.2f} Å high: layers are within the "
                           f"{interlayer_cutoff(ff)} Å interlayer cutoff of their own periodic images, "
                           f"whose interaction the potential skips (same molecule ID)")
    curves, moduli, residuals = {}, {}, {}
    for kind in kinds:
        series = output["energies"][kind]
        energies = [series[strain] for strain in cfg.strains]
        reference = series.get(0.0, output["energy_eV"])
        curves[kind] = [energy - reference for energy in energies]
        moduli[kind], residuals[kind] = fit_shear_modulus(cfg.strains, energies, cell["vol"])
    return ElasticResult(
        a_A=cell["lx"] / cfg.repeat_xy,
        d_A=d_A,
        c66_GPa=moduli["xy"], c44_GPa=moduli["xz"],
        volume_A3=cell["vol"], n_atoms=len(atoms), n_layers=n_layers, strains=list(cfg.strains),
        energies_eV=curves, fit_residual=residuals,
        aspect_check=cell["ly"] / (math.sqrt(3) * cell["lx"]) - 1.0,
        stiffness_GPa=full_stiffness(moduli) if cfg.full_stiffness else None,
    )
