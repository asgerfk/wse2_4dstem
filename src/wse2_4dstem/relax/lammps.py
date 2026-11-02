"""Run LAMMPS on a contract structure and read the result back.

The data file is written here rather than with ASE's writer, because the atom types have to
follow the (layer, sublayer) tags — that is what lets the intralayer term act inside layers
and the interlayer term between them. Molecule ID = layer + 1, which KC/ILP use to tell
layers apart.
"""
from __future__ import annotations

import os
import re
import shlex
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.calculators.lammps import Prism, convert

from wse2_4dstem.relax.forcefields import (ForceField, TypeTable, assign_types, check_params_files,
                                           load_forcefield, pair_commands)
from wse2_4dstem.relax.protocols import RelaxProtocol, input_script
from wse2_4dstem.sites import Site
from wse2_4dstem.structures import LAYER, POSITIONS_RIGID, UID
from wse2_4dstem.structures.io import validate_structure


def split_command(command: str) -> list[str]:
    """Split a shell-style command, keeping quoted paths that contain spaces together.

    Windows installs live in places like ``C:/Users/.../LAMMPS 30Sep2026/bin/lmp.exe``, so a
    plain ``.split()`` would break the executable in half. Quote such a path in the site YAML.
    ``~`` and ``$HOME`` are expanded, because a private HPC build usually lives under the home
    directory and subprocess does not go through a shell.
    """
    parts = shlex.split(command, posix=os.name != "nt")
    return [os.path.expanduser(os.path.expandvars(part.strip('"'))) for part in parts]


@dataclass
class RelaxConfig:
    """Config for scripts/02b_relax.py."""
    structure: str = ""                # path to a rigid structure from 02a (can be set with --set)
    forcefield: str = "sw_kc_wse2"
    protocol: RelaxProtocol = field(default_factory=RelaxProtocol)
    n_procs: int | None = None         # None → site default


@dataclass
class LammpsFiles:
    workdir: Path
    data_file: Path
    input_file: Path
    dump_file: Path
    table: TypeTable


def check_lattice_constant(atoms: Atoms, ff: ForceField, tol: float = 1e-4) -> None:
    """Raise if the structure was built with a lattice constant different from the FF's own
    equilibrium value — relaxing it would bake a uniform strain into the result."""
    if ff.lattice_constant_A is None:
        raise ValueError(
            f"force field '{ff.name}' has no lattice_constant_A. Run "
            f"scripts/02_forcefield_check.py and write the value into "
            f"configs/forcefields/{ff.name}.yaml, then rebuild the structure with "
            f"a_from_forcefield: {ff.name}."
        )
    used = float(atoms.info["a_used"])
    if abs(used - float(ff.lattice_constant_A)) > tol:
        raise ValueError(
            f"structure was built with a = {used:.5f} Å but '{ff.name}' has its minimum at "
            f"a = {ff.lattice_constant_A:.5f} Å ({(used / ff.lattice_constant_A - 1) * 100:+.2f} % "
            f"strain). Rebuild it with a_from_forcefield: {ff.name}."
        )


def write_data_file(atoms: Atoms, table: TypeTable, path: Path, *, atom_style: str = "full") -> None:
    """LAMMPS data file with per-(layer, sublayer) types and molecule ID = layer + 1."""
    prism = Prism(atoms.get_cell())
    xhi, yhi, zhi, xy, xz, yz = convert(prism.get_lammps_prism(), "distance", "ASE", "metal")
    positions = convert(prism.vector_to_lammps(atoms.get_positions(), wrap=True), "distance", "ASE", "metal")
    layers = np.asarray(atoms.arrays[LAYER])

    lines = [
        f"# wse2_4dstem structure: {atoms.info.get('material', '?')} "
        f"{atoms.info.get('n_bottom', '?')}+{atoms.info.get('n_top', '?')} layers, "
        f"theta = {atoms.info.get('theta_actual', 0.0)} deg",
        "",
        f"{len(atoms)} atoms",
        f"{table.n_types} atom types",
        "",
        f"0.0 {xhi:.10f} xlo xhi",
        f"0.0 {yhi:.10f} ylo yhi",
        f"0.0 {zhi:.10f} zlo zhi",
        f"{xy:.10f} {xz:.10f} {yz:.10f} xy xz yz",
        "",
        "Masses",
        "",
        *[f"{number} {mass:.6f}  # layer {table.labels[number][0]} sublayer {table.labels[number][1]} "
          f"{table.labels[number][2]}" for number, mass in sorted(table.masses.items())],
        "",
        "Atoms  # " + atom_style,
        "",
    ]
    for index, (position, type_id, layer) in enumerate(zip(positions, table.types, layers), start=1):
        molecule = int(layer) + 1
        if atom_style == "full":
            lines.append(f"{index} {molecule} {int(type_id)} 0.0 "
                         f"{position[0]:.10f} {position[1]:.10f} {position[2]:.10f}")
        else:
            lines.append(f"{index} {molecule} {int(type_id)} "
                         f"{position[0]:.10f} {position[1]:.10f} {position[2]:.10f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_inputs(atoms: Atoms, ff: ForceField, protocol: RelaxProtocol, workdir: Path) -> LammpsFiles:
    """Write ``structure.data`` and ``in.relax`` in `workdir`."""
    check_params_files(ff)
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    table = assign_types(atoms, ff)
    files = LammpsFiles(
        workdir=workdir,
        data_file=workdir / "structure.data",
        input_file=workdir / "in.relax",
        dump_file=workdir / "relaxed.dump",
        table=table,
    )
    write_data_file(atoms, table, files.data_file, atom_style=ff.atom_style)
    files.input_file.write_text(
        input_script(protocol, pair_commands(ff, table), files.data_file.name, files.dump_file.name,
                     units=ff.units, atom_style=ff.atom_style),
        encoding="utf-8",
    )
    return files


PACKAGE_OF_STYLE = {          # only used to name the package to enable in the error message
    "full": "MOLECULE", "molecular": "MOLECULE",
    "sw": "MANYBODY", "sw/mod": "MANYBODY",
    "ilp/tmd": "INTERLAYER", "kolmogorov/crespi/full": "INTERLAYER",
}


def parse_style_lists(help_text: str) -> dict[str, set[str]]:
    """Style lists from ``lmp -h`` output, keyed by lower-case heading ("atom styles", "pair styles", ...)."""
    lists: dict[str, set[str]] = {}
    current: set[str] | None = None
    for line in help_text.splitlines():
        heading = re.match(r"\*\s+(.+?):\s*$", line)
        if heading:
            current = lists.setdefault(heading.group(1).lower(), set())
        elif current is not None:
            current.update(line.split())
    return lists


def check_lammps_build(ff: ForceField, site: Site) -> None:
    """Raise before any job starts if the LAMMPS binary lacks an atom or pair style the force
    field needs. Runs ``lmp -h`` on one MPI rank."""
    if not site.lammps_cmd:
        raise RuntimeError(f"site '{site.name}' has no lammps_cmd — set it in configs/sites/{site.name}.yaml")
    command = split_command(site.lammps_cmd.format(n=1)) + ["-h"]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"`{' '.join(command)}` failed (exit {result.returncode}):\n{result.stderr[-1000:]}")

    styles = parse_style_lists(result.stdout)
    needed = [("atom styles", ff.atom_style),
              ("pair styles", ff.intralayer.pair_style),
              ("pair styles", ff.interlayer.pair_style)]
    missing = [(kind, name) for kind, name in needed if name not in styles.get(kind, set())]
    if missing:
        lines = [f"  {kind[:-1]} '{name}'" + (f" (package {PACKAGE_OF_STYLE[name]})" if name in PACKAGE_OF_STYLE else "")
                 for kind, name in missing]
        raise RuntimeError(
            f"force field '{ff.name}' needs styles that `{' '.join(command[:-1])}` does not have:\n"
            + "\n".join(lines)
            + "\nRebuild LAMMPS with those packages enabled (-D PKG_<NAME>=on), see `lmp -h`."
        )


def run_lammps(files: LammpsFiles, site: Site, n_procs: int | None = None) -> dict:
    """Run ``site.lammps_cmd`` on the input in `files.workdir`; raise with the log tail on failure.

    Returns the final energy and maximum force parsed from the log.
    """
    if not site.lammps_cmd:
        raise RuntimeError(
            f"site '{site.name}' has no lammps_cmd — set it in configs/sites/{site.name}.yaml "
            f"(e.g. 'lmp' or 'mpirun -np {{n}} lmp'). On the DTU HPC check `module avail lammps` "
            f"for a build with the MANYBODY and INTERLAYER packages."
        )
    command = split_command(site.lammps_cmd.format(n=n_procs or site.threads()))
    command += ["-in", files.input_file.name, "-log", "log.lammps"]

    result = subprocess.run(command, cwd=files.workdir, capture_output=True, text=True)
    log = (files.workdir / "log.lammps")
    if result.returncode != 0:
        tail = log.read_text(encoding="utf-8", errors="replace")[-2000:] if log.exists() else result.stderr[-2000:]
        raise RuntimeError(f"LAMMPS failed (exit {result.returncode}):\n{tail}")

    output = result.stdout + (log.read_text(encoding="utf-8", errors="replace") if log.exists() else "")
    def _value(key: str) -> float | None:
        match = re.search(rf"{key}\s+(-?[\d.eE+-]+)", output)
        return float(match.group(1)) if match else None
    return {"final_energy_eV": _value("FINAL_ENERGY"), "final_fmax_eV_per_A": _value("FINAL_FMAX")}


def read_relaxed(files: LammpsFiles, original: Atoms, ff: ForceField) -> Atoms:
    """Read the final dump, re-attach contract arrays by ``atom_uid`` (positions_rigid is kept
    from `original`), set ``info["relaxed"] = True`` and ``info["forcefield"]``."""
    text = files.dump_file.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(text) if line.startswith("ITEM: ATOMS")) + 1
    columns = text[start - 1].split()[2:]
    rows = np.array([[float(value) for value in line.split()] for line in text[start:] if line.strip()])

    ids = rows[:, columns.index("id")].astype(int)
    positions = rows[:, [columns.index("x"), columns.index("y"), columns.index("z")]]
    order = np.argsort(ids)                       # dump ids follow the data file order (1-based)
    positions = positions[order]

    prism = Prism(original.get_cell())
    positions = prism.vector_to_ase(positions, wrap=True)

    relaxed = original.copy()
    relaxed.set_positions(positions)
    relaxed.set_array(POSITIONS_RIGID, np.asarray(original.arrays[POSITIONS_RIGID]).copy())
    relaxed.set_array(UID, np.asarray(original.arrays[UID]).copy())
    relaxed.info.update(original.info)
    relaxed.info["relaxed"] = True
    relaxed.info["forcefield"] = ff.name
    relaxed.wrap()
    validate_structure(relaxed)
    return relaxed


def relax(atoms: Atoms, cfg: RelaxConfig, site: Site, workdir: Path) -> Atoms:
    """check_lattice_constant → write_inputs → run_lammps → read_relaxed."""
    ff = load_forcefield(cfg.forcefield)
    check_lattice_constant(atoms, ff)
    check_lammps_build(ff, site)
    files = write_inputs(atoms, ff, cfg.protocol, Path(workdir))
    result = run_lammps(files, site, cfg.n_procs)
    print(f"[2b] LAMMPS finished: E = {result['final_energy_eV']} eV, "
          f"max|F| = {result['final_fmax_eV_per_A']} eV/Å")
    relaxed = read_relaxed(files, atoms, ff)
    relaxed.info["final_energy_eV"] = result["final_energy_eV"]
    relaxed.info["final_fmax_eV_per_A"] = result["final_fmax_eV_per_A"]
    return relaxed
