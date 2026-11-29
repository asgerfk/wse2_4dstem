"""Relaxation protocols (what LAMMPS actually does to the structure)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class AnnealConfig:
    """Optional short MD before the final minimisation, to escape shallow local minima."""
    temperature_K: float = 50.0
    steps: int = 20_000
    timestep_fs: float = 1.0
    seed: int = 1


DUMP_FLOAT_FORMAT = "%.10g"           # LAMMPS' default %g rounds coordinates ≥ 100 Å to 0.001 Å
J_PER_M2_TO_EV_PER_A2 = 0.062415      # 1 J/m² in eV/Å²


@dataclass
class SubstrateConfig:
    """A flat supporting membrane (e.g. SiNx) under the bottom layer, as a smooth 9-3 wall.

    The wall acts only on the bottom chalcogen sublayer (layer 0, sublayer 0), so the
    adhesion energy maps exactly onto the wall depth: Γ = n_X · |E_min|, with n_X the
    chalcogen atoms per area. The flake can slide and rotate freely in-plane; only motion
    into the substrate is resisted. Roughness and trapped residues are not modelled — sweep
    `adhesion_J_per_m2` instead (≈0.1 contaminated … 0.4 clean contact for TMDs on SiNx/SiO2).
    """
    adhesion_J_per_m2: float = 0.2
    equilibrium_gap_A: float = 3.0     # wall plane → bottom Se plane at the minimum. TODO(2b-substrate): reference
    cutoff_A: float = 10.0             # wall interaction cutoff (several σ, so the tail is negligible)


def wall_parameters(substrate: SubstrateConfig, a_A: float) -> tuple[float, float]:
    """(epsilon_eV, sigma_A) of LAMMPS ``fix wall/lj93`` for the requested adhesion and gap.

    E(z) = ε [(2/15)(σ/z)⁹ − (σ/z)³] has its minimum at z₀ = (2/5)^(1/6)·σ with depth
    E_min = −(√10/3)·ε. With one chalcogen per primitive cell of area (√3/2)·a², the
    adhesion per area is Γ = (√10/3)·ε / ((√3/2)·a²).

    LAMMPS shifts the wall energy to zero at the cutoff, which makes the well shallower by
    |E(cutoff)| (≈4 % at a 10 Å cutoff); ε is scaled up to compensate.
    """
    sigma = substrate.equilibrium_gap_A / 0.4 ** (1 / 6)
    x = sigma / substrate.cutoff_A
    depth_per_epsilon = math.sqrt(10) / 3 + (2 / 15 * x ** 9 - x ** 3)     # E(cutoff) − E_min, in units of ε
    area_per_chalcogen = math.sqrt(3) / 2 * a_A ** 2
    epsilon = substrate.adhesion_J_per_m2 * J_PER_M2_TO_EV_PER_A2 * area_per_chalcogen / depth_per_epsilon
    return epsilon, sigma


def substrate_lines(substrate: SubstrateConfig, contact_types: list[int], z_contact_A: float,
                    a_A: float) -> list[str]:
    """LAMMPS lines: a group of the bottom-chalcogen atom types and the wall below them,
    at z_contact − equilibrium_gap (so the starting structure sits at the wall's minimum).
    ``fix_modify energy yes`` puts the wall energy into pe, which is what the minimiser lowers."""
    epsilon, sigma = wall_parameters(substrate, a_A)
    wall_z = z_contact_A - substrate.equilibrium_gap_A
    return [
        f"group           substrate_contact type {' '.join(str(t) for t in contact_types)}",
        f"fix             substrate substrate_contact wall/lj93 zlo {wall_z:.6f} "
        f"{epsilon:.10f} {sigma:.6f} {substrate.cutoff_A} units box",
        "fix_modify      substrate energy yes",
    ]


@dataclass
class RelaxProtocol:
    min_styles: list[str] = field(default_factory=lambda: ["fire", "cg"])  # run in sequence
    fire_tmax: float | None = None     # cap on FIRE's timestep, in units of the LAMMPS timestep (1 fs unless
                                       # `anneal` sets another); None → LAMMPS default (10). Carbon needs ≤ 4:
                                       # at 5 and 10 FIRE took about 7 times as many steps (2+2 graphite, 5°)
    etol: float = 0.0
    ftol_eV_per_A: float = 1e-4
    maxiter: int = 100_000
    maxeval: int = 1_000_000
    fix_inplane_cell: bool = True      # True: keep the cell set by the FF lattice constant. False: after
                                       # the minimisations above, relax x, y and the xy tilt to zero
                                       # in-plane stress (fix box/relax), then minimise again at that cell
    boundary: str = "p p p"            # periodic in z too, with enough vacuum that layers never interact across it
    anneal: AnnealConfig | None = None
    substrate: SubstrateConfig | None = None   # None → free-standing. With a substrate z becomes
                                               # non-periodic (f): LAMMPS walls need that
    dump_every: int = 0                # 0 → write only the final structure (keeps files small)


def input_script(protocol: RelaxProtocol, pair_lines: list[str], data_file: str, dump_file: str,
                 *, units: str = "metal", atom_style: str = "full",
                 extra_lines: list[str] = ()) -> str:
    """Render the LAMMPS input script (units, atom_style, read_data, pair lines, optional
    anneal, minimisation sequence, final dump with ids so tags can be re-attached).

    `extra_lines` go after the pair lines, before anything runs (the substrate wall)."""
    boundary = protocol.boundary.split()
    if protocol.substrate is not None:
        boundary[2] = "f"
    lines = [
        "# generated by wse2_4dstem.relax.protocols.input_script",
        f"units           {units}",
        "dimension       3",
        f"boundary        {' '.join(boundary)}",
        f"atom_style      {atom_style}",
        "atom_modify     map array sort 0 0.0",
        "",
        f"read_data       {data_file}",
        "",
        *pair_lines,
        *extra_lines,
        "",
        "neighbor        2.0 bin",
        # one/page: the 16 Å ILP cutoff reaches ~2700 atoms in thick graphite, above LAMMPS'
        # default of 2000 neighbours per atom (only allocation sizes; results do not change)
        "neigh_modify    every 1 delay 0 check yes one 20000 page 400000",
        "thermo          100",
        "thermo_style    custom step temp pe etotal fmax fnorm pxx pyy pxy lx ly xy",
        "thermo_modify   flush yes",                  # log readable while a long job runs
        "",
    ]

    if protocol.anneal is not None:
        anneal = protocol.anneal
        lines += [
            f"timestep        {anneal.timestep_fs / 1000.0}",
            f"velocity        all create {anneal.temperature_K} {anneal.seed} mom yes rot yes dist gaussian",
            f"fix             anneal all nvt temp {anneal.temperature_K} {anneal.temperature_K} 0.1",
            f"run             {anneal.steps}",
            "unfix           anneal",
            "",
        ]

    if protocol.dump_every:
        lines += [f"dump            traj all custom {protocol.dump_every} traj.lammpstrj id type x y z",
                  f"dump_modify     traj sort id format float {DUMP_FLOAT_FORMAT}"]

    minimize = (f"minimize        {protocol.etol} {protocol.ftol_eV_per_A} "
                f"{protocol.maxiter} {protocol.maxeval}")
    for style in protocol.min_styles:
        lines.append(f"min_style       {style}")
        if style == "fire" and protocol.fire_tmax is not None:
            lines.append(f"min_modify      tmax {protocol.fire_tmax}")
        lines.append(minimize)

    if not protocol.fix_inplane_cell:
        # z keeps its vacuum; box/relax needs a line-search minimiser (cg), not fire. The cell
        # stage stops on an energy change of 1e-12 (relative) too: its force norm includes the
        # cell's own "force", which can creep down for a very long time
        lines += [
            "",
            "fix             cellrelax all box/relax x 0.0 y 0.0 xy 0.0 couple none vmax 0.001 nreset 100",
            "min_style       cg",
            f"minimize        1e-12 {protocol.ftol_eV_per_A} {protocol.maxiter} {protocol.maxeval}",
            "unfix           cellrelax",
            minimize,
        ]

    lines += [
        "",
        "variable        efinal equal pe",
        "variable        fmaxfinal equal fmax",
        "variable        pxxfinal equal pxx",
        "variable        pyyfinal equal pyy",
        "variable        pxyfinal equal pxy",
        "variable        lzfinal equal lz",
        'print           "FINAL_ENERGY ${efinal}"',
        'print           "FINAL_FMAX ${fmaxfinal}"',
        'print           "FINAL_STRESS ${pxxfinal} ${pyyfinal} ${pxyfinal} ${lzfinal}"',
        f"write_dump      all custom {dump_file} id type x y z modify sort id "
        f"format float {DUMP_FLOAT_FORMAT}",
    ]
    return "\n".join(lines) + "\n"
