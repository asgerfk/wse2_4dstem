"""Task 5f — bending rigidity D of a single layer, from the force field that relaxes the stacks.

Why. The z prediction of task 5e treats each layer as having no bending stiffness of its own.
A layer with rigidity D adds ½·D·q⁴·|u_z|² per area, next to ½·C44·d·q²·|u_z|² from the sliding
between the layers (d = layer spacing), so it matters at large angles. D·q²/(C44·d) at
q = 4π/(√3 L) is 0.06, 0.23, 0.47 and 1.5 for graphite at 1, 2, 3 and 5°, and 0.04, 0.17 and
0.36 for WSe₂ at 1, 2 and 3°. D comes from the force field and is never fitted to the depth
profiles.

Method. One free layer, periodic in the plane with vacuum in z, with only the force field's
**intralayer** term (what the neighbouring layers contribute is already in C44 and C33):

1. Relax the flat layer's in-plane cell to zero stress. This is needed because a stress σ adds
   ½·σ·q²·|u_z|², which would look like bending. The single layer's a differs slightly from
   the 5b bulk's (graphite +7e-4, WSe₂ +5e-4).
2. Impose z = A·cos(q·r) on the atoms of sublayer 1 (the ones 2c follows) and hold their z.
   Minimise everything else at a fixed box: their x and y, and all other atoms. This gives
   the relaxed-ion value, as in 5b.
3. Fit E(A) − E(0) = area·(¼·D·q⁴·A² + c·A⁴). The quartic term is the stretching of the
   layer, 6 % of E at A = 0.2 Å for graphite.
4. Repeat for several wavelengths along x (zigzag) and y (armchair), and extrapolate
   D(q) = D + b·q² to q → 0.

Results (prototype of 2026-11-29, data/relax_tests/elastic_20261129/bending_rigidity.py;
wavelengths of about 25–100 Å): graphite with REBO 1.37 eV at 25 Å to 1.400 eV at 100 Å; WSe₂ with sw/mod
11.6–11.9 eV to 13.2 eV. The 05f runs extrapolate to
1.402 and 13.296 eV for q → 0. At the same wavelength, the two
directions agree within about 1 %. Independent check for graphite: REBO nanotubes,
E_tube − E_flat = area·D/(2R²), give 1.379 eV at R = 5.9 Å and 1.398 eV at R = 15.7 Å
(bending_nanotube.py).

Only for force fields with an interlayer term. The bilayers of diamond are bonded to each other
covalently, so they do not bend separately, and C11 … C66 already describe them.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from ase import Atoms

from wse2_4dstem.materials import Material, load_material
from wse2_4dstem.relax.elastic import bulk_cell
from wse2_4dstem.relax.forcefields import (ForceField, assign_types, check_params_files, load_forcefield,
                                           pair_commands)
from wse2_4dstem.relax.lammps import LammpsFiles, check_lammps_build, run_lammps, write_data_file
from wse2_4dstem.sites import Site
from wse2_4dstem.structures import LAYER, SUBLAYER
from wse2_4dstem.structures.io import finalize_structure

HELD_SUBLAYER = 1                      # the atoms 2c follows; their z carries the ripple
DIRECTIONS = {"x": 0, "y": 1}          # zigzag, armchair


@dataclass
class BendingConfig:
    """Config for scripts/05f_bending_rigidity.py."""
    material: str = "graphite"
    forcefield: str = "rebo_ilp_graphite"
    wavelengths_A: list[float] = field(default_factory=lambda: [25.0, 50.0, 75.0, 100.0])   # rounded to whole unit cells
    amplitudes_A: list[float] = field(default_factory=lambda: [0.04, 0.08, 0.12, 0.16, 0.2])  # A > 0; A = 0 is always added
    repeat_across: int = 3             # repeats of √3·a across an x ripple; a y ripple gets at least the same width
    vacuum_A: float = 30.0             # cell height (one layer, periodic in z)
    ftol_eV_per_A: float = 1.0e-9      # tight: the ripple energies are small (1e-4 to 1e-1 eV per cell at A = 0.2 Å)
    n_procs: int | None = None

    def __post_init__(self) -> None:
        if len(set(self.amplitudes_A)) < 3:
            raise ValueError(f"amplitudes_A needs ≥ 3 different values (the fit has two terms), got {self.amplitudes_A}")
        if len(set(self.wavelengths_A)) < 3:
            raise ValueError(f"wavelengths_A needs ≥ 3 different values for q → 0, got {self.wavelengths_A}")
        if not (min(self.amplitudes_A) > 0 and min(self.wavelengths_A) > 0):
            raise ValueError(f"amplitudes_A and wavelengths_A must be > 0 (A = 0 is always added), "
                             f"got {self.amplitudes_A} and {self.wavelengths_A}")
        if not (self.repeat_across > 0 and self.vacuum_A > 0 and self.ftol_eV_per_A > 0):
            raise ValueError("repeat_across, vacuum_A and ftol_eV_per_A must be > 0")


@dataclass
class RippleResult:
    """One wavelength in one direction."""
    direction: str                     # "x" (zigzag) or "y" (armchair)
    wavelength_A: float                # after rounding to whole cells
    q_rad_per_A: float
    d_eV: float                        # D(q) from the A² term
    quartic_share: float               # share of the A⁴ term in the fitted energy at the largest amplitude
    fit_misfit: float                  # rms misfit / energy at the largest amplitude
    n_atoms: int
    energies_eV: list[float] = field(default_factory=list)   # E(A) − E(0), one per amplitude


@dataclass
class BendingResult:
    a_A: float                         # single layer at zero in-plane stress
    d_eV: float                        # D for q → 0, mean of the two directions
    d_by_direction_eV: dict[str, float] = field(default_factory=dict)   # "x", "y": each extrapolated to q → 0
    amplitudes_A: list[float] = field(default_factory=list)
    ripples: list[RippleResult] = field(default_factory=list)

    @property
    def anisotropy(self) -> float:
        """D_x / D_y − 1: 0 for a hexagonal layer."""
        return self.d_by_direction_eV["x"] / self.d_by_direction_eV["y"] - 1.0


def intralayer_only(ff: ForceField) -> ForceField:
    """The force field without its interlayer term. Raises ValueError if it has none (diamond):
    a covalently bonded bilayer has no bending rigidity of its own."""
    if ff.interlayer is None:
        raise ValueError(f"force field '{ff.name}' has no interlayer term: its layers are bonded to each other and "
                         f"do not bend separately, so they have no bending rigidity of their own")
    return replace(ff, interlayer=None)


def single_layer(material: Material, a_A: float, nx: int, ny: int, vacuum_A: float) -> Atoms:
    """One flat layer (layer 0 of `elastic.bulk_cell`) in nx × ny rectangular a × √3·a cells, its
    sublayer-1 atoms at z = vacuum_A/2, cell height `vacuum_A`, with the contract arrays and
    tags that `write_data_file` and `assign_types` need (n_bottom = 1, n_top = 0)."""
    bulk = bulk_cell(material, a_A, material.d_interlayer_A, 1)
    layer = bulk[np.asarray(bulk.arrays[LAYER]) == 0]
    positions = layer.get_positions()
    positions[:, 2] += vacuum_A / 2 - positions[np.asarray(layer.arrays[SUBLAYER]) == HELD_SUBLAYER, 2].mean()
    layer.set_positions(positions)
    layer.set_cell([bulk.cell[0, 0], bulk.cell[1, 1], vacuum_A])
    layer = layer.repeat((nx, ny, 1))
    return finalize_structure(layer, material=material.name, n_bottom=1, n_top=0, interface="none",
                              theta_requested=0.0, theta_actual=0.0, m=0, r=0, a_used=float(a_A))


def ripple(atoms: Atoms, axis: int, amplitude_A: float) -> Atoms:
    """A copy with z += A·cos(2π·r_axis / length) for **all** atoms (one wave along the cell's
    full length along `axis`, 0 = x, 1 = y). This only starts the minimisation: just the
    sublayer-1 atoms keep this z."""
    rippled = atoms.copy()
    positions = rippled.get_positions()
    length = float(np.asarray(atoms.cell)[axis, axis])
    positions[:, 2] += amplitude_A * np.cos(2 * np.pi * positions[:, axis] / length)
    rippled.set_positions(positions)
    return rippled


def layer_script(ff: ForceField, pair_lines: list[str], data_file: str, ftol: float,
                 held_types: list[int] | None) -> str:
    """LAMMPS input that ends with ``LAYER_RESULT lx ly energy``. `held_types` None: relax x and
    y to zero stress independently (``box/relax x 0 y 0 couple none``, three rounds with an
    atom minimisation in between, as `elastic.strain_script`). Otherwise the box is fixed and
    ``fix setforce NULL NULL 0.0`` keeps these types' z."""
    minimize = f"minimize        0.0 {ftol} 100000 1000000"
    lines = [
        "# generated by wse2_4dstem.relax.bending.layer_script",
        f"units           {ff.units}",
        "dimension       3",
        "boundary        p p p",
        f"atom_style      {ff.atom_style}",
        "atom_modify     map array sort 0 0.0",
        f"read_data       {data_file}",
        *pair_lines,
        "neighbor        2.0 bin",
        "neigh_modify    every 1 delay 0 check yes one 20000 page 400000",
        "thermo          1000",
        "min_style       cg",
    ]
    if held_types is None:
        for _ in range(3):
            lines += ["fix             cellrelax all box/relax x 0.0 y 0.0 couple none vmax 0.0005 nreset 50",
                      f"minimize        1e-16 {ftol} 100000 1000000",
                      "unfix           cellrelax",
                      minimize]
    else:
        lines += [f"group           held type {' '.join(str(number) for number in held_types)}",
                  "fix             hold held setforce NULL NULL 0.0",
                  minimize]
    lines.append('print           "LAYER_RESULT $(lx:%.10f) $(ly:%.10f) $(pe:%.12f)"')
    return "\n".join(lines) + "\n"


def _run_layer(atoms: Atoms, ff: ForceField, site: Site, workdir: Path, cfg: BendingConfig,
               hold: bool) -> tuple[float, float, float]:
    """Write the data file and `layer_script` in `workdir`, run LAMMPS → (lx, ly, energy in eV)."""
    workdir.mkdir(parents=True, exist_ok=True)
    table = assign_types(atoms, ff)
    files = LammpsFiles(workdir=workdir, data_file=workdir / "layer.data", input_file=workdir / "in.bending",
                        dump_file=workdir / "unused.dump", table=table)
    write_data_file(atoms, table, files.data_file, atom_style=ff.atom_style)
    held = [number for number, (_, sublayer, _) in sorted(table.labels.items()) if sublayer == HELD_SUBLAYER]
    files.input_file.write_text(layer_script(ff, pair_commands(ff, table), files.data_file.name, cfg.ftol_eV_per_A,
                                             held if hold else None), encoding="utf-8")
    run_lammps(files, site, cfg.n_procs)
    log = (workdir / "log.lammps").read_text(encoding="utf-8", errors="replace")
    found = re.findall(r"^LAYER_RESULT\s+(\S+)\s+(\S+)\s+(\S+)", log, re.MULTILINE)
    if not found:
        raise RuntimeError(f"LAMMPS output in {workdir} has no LAYER_RESULT line")
    lx, ly, energy = (float(value) for value in found[-1])
    return lx, ly, energy


def fit_ripple(amplitudes_A: list[float], energies_eV: list[float], area_A2: float,
               q_rad_per_A: float) -> tuple[float, float, float]:
    """(D in eV, quartic share, misfit) from E(A) − E(0) = area·(¼·D·q⁴·A² + c·A⁴) by least
    squares, with no constant term (amplitudes > 0; `energies_eV` are already E(A) − E(0)).
    The share and the misfit are relative to E at the largest amplitude."""
    squared = np.asarray(amplitudes_A, dtype=float) ** 2
    energy = np.asarray(energies_eV, dtype=float)
    design = area_A2 * np.stack([squared, squared ** 2], axis=1)
    (quadratic, quartic), *_ = np.linalg.lstsq(design, energy, rcond=None)
    largest = int(np.argmax(squared))
    scale = energy[largest]
    misfit = float(np.sqrt(np.mean((energy - design @ np.array([quadratic, quartic])) ** 2)) / abs(scale))
    return (float(4 * quadratic / q_rad_per_A ** 4),
            float(area_A2 * quartic * squared[largest] ** 2 / scale), misfit)


def extrapolate(q_rad_per_A: list[float], d_eV: list[float]) -> float:
    """D for q → 0 from D(q) = D + b·q² by least squares (≥ 2 different q)."""
    q = np.asarray(q_rad_per_A, dtype=float)
    if len(np.unique(np.round(q, 9))) < 2:
        raise ValueError(f"need ≥ 2 different wavevectors to extrapolate, got {list(q_rad_per_A)}")
    (value, _), *_ = np.linalg.lstsq(np.stack([np.ones_like(q), q ** 2], axis=1), np.asarray(d_eV, dtype=float),
                                     rcond=None)
    return float(value)


def run_ripple(cfg: BendingConfig, material: Material, ff: ForceField, site: Site, workdir: Path, a_A: float,
               direction: str, wavelength_A: float) -> RippleResult:
    """Energies of one wavelength (rounded to whole cells) in one direction, for a layer with
    in-plane lattice constant `a_A`, and their fit. `ff` must already be `intralayer_only`. A
    zigzag ripple runs along x (length n·a), an armchair one along y (n·√3·a)."""
    axis = DIRECTIONS[direction]
    unit = a_A if axis == 0 else math.sqrt(3) * a_A
    n = max(1, round(wavelength_A / unit))
    across = cfg.repeat_across if axis == 0 else math.ceil(math.sqrt(3) * cfg.repeat_across)
    atoms = single_layer(material, a_A, *((n, across) if axis == 0 else (across, n)), cfg.vacuum_A)
    length, q = n * unit, 2 * math.pi / (n * unit)
    area = float(atoms.cell[0, 0] * atoms.cell[1, 1])

    amplitudes = sorted(cfg.amplitudes_A)
    flat, *rippled = [_run_layer(ripple(atoms, axis, amplitude), ff, site,
                                 workdir / f"{direction}_{length:.1f}A_amp{amplitude:g}", cfg, hold=True)[2]
                      for amplitude in (0.0, *amplitudes)]
    energies = [energy - flat for energy in rippled]
    d_eV, share, misfit = fit_ripple(amplitudes, energies, area, q)
    return RippleResult(direction=direction, wavelength_A=length, q_rad_per_A=q, d_eV=d_eV, quartic_share=share,
                        fit_misfit=misfit, n_atoms=len(atoms), energies_eV=energies)


def run(cfg: BendingConfig, site: Site, workdir: Path) -> BendingResult:
    """`intralayer_only` → relax the flat layer's cell → `run_ripple` for each direction and
    wavelength → `extrapolate` per direction → `BendingResult`. Each LAMMPS run gets its own
    folder in `workdir`. Raises if the relaxed cell isn't hexagonal (1e-4), which would mean
    that it still has in-plane stress."""
    material = load_material(cfg.material)
    ff = intralayer_only(load_forcefield(cfg.forcefield))
    check_params_files(ff)
    check_lammps_build(ff, site)
    workdir = Path(workdir)

    nx, ny = 3, 2
    lx, ly, _ = _run_layer(single_layer(material, material.a_A, nx, ny, cfg.vacuum_A), ff, site,
                           workdir / "cell", cfg, hold=False)
    a_A = lx / nx
    aspect = ly / (ny * math.sqrt(3) * a_A) - 1.0
    if abs(aspect) > 1e-4:
        raise RuntimeError(f"the relaxed single layer is not hexagonal (aspect {aspect:+.1e}), so its cell relaxation "
                           f"did not reach zero stress")

    ripples = [run_ripple(cfg, material, ff, site, workdir, a_A, direction, wavelength)
               for direction in DIRECTIONS for wavelength in cfg.wavelengths_A]
    by_direction = {}
    for direction in DIRECTIONS:
        waves = [wave for wave in ripples if wave.direction == direction]
        by_direction[direction] = extrapolate([wave.q_rad_per_A for wave in waves], [wave.d_eV for wave in waves])
    return BendingResult(a_A=a_A, d_eV=float(np.mean(list(by_direction.values()))), d_by_direction_eV=by_direction,
                         amplitudes_A=sorted(cfg.amplitudes_A), ripples=ripples)
