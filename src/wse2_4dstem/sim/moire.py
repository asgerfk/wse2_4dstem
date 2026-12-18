"""4D-STEM of a relaxed twisted (moiré) cell, optionally on an amorphous SiNx membrane.

Input is a relaxed structure from 02b (data contract §1), not a stack built from a spec as in
`fourdstem` (1b). The hexagonal moiré cell is made orthogonal for abTEM (L × L√3 for a moiré
period L, i.e. two moiré cells), an optional membrane slab is added on the side the flake
lies on, and a region of it is scanned. Probe, scan, detector and the abTEM call itself are
shared with `fourdstem` (`simulate_scan`).

The orthogonal cell is built exactly (a1 and 2·a2 − a1 of the hexagonal cell after rotating
a1 onto x), not with ``abtem.orthogonalize_cell``: for these cells that finds an approximate
rectangle and strains the structure by ~0.2 %, which is the size of the signal we want to map.

Cost grows quickly with the moiré period (cell area ∝ 1/θ²): the dry run prints the
predicted size before anything is computed, and `max_size_GB` refuses scans larger than that.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from ase import Atoms
from ase.data import atomic_masses, atomic_numbers
from scipy.spatial import cKDTree

from wse2_4dstem.materials import load_material
from wse2_4dstem.sim.fourdstem import (DetectorConfig, ProbeConfig, ScanConfig, pattern_shape,
                                       scan_gpts, simulate_scan)
from wse2_4dstem.sim.potential import PotentialConfig, atomic_plane_slices
from wse2_4dstem.structures import BLOCK, LAYER, SUBLAYER
from wse2_4dstem.structures.io import REQUIRED_INFO

if TYPE_CHECKING:
    from abtem.measurements import DiffractionPatterns

    from wse2_4dstem.runs import Run

LAYER_MEMBRANE = -1         # `layer` (and block, sublayer) of membrane atoms
VACUUM_A = 5.0              # vacuum kept above and below everything in the 4D-STEM cell
AVOGADRO = 6.02214076e23


@dataclass
class MembraneConfig:
    """Amorphous SiNx support under the flake, as randomly packed Si and N atoms."""
    thickness_A: float = 200.0         # the samples' SiNx windows are 20 nm
    density_g_cm3: float = 3.0         # low-stress LPCVD SiNx ≈ 2.9–3.1. TODO(4a): reference
    composition: dict[str, float] = field(default_factory=lambda: {"Si": 3.0, "N": 4.0})  # atom ratio
    gap_A: float = 3.0                 # top of the membrane → bottom Se plane (same as the substrate wall)
    min_distance_A: float = 1.6        # random packing: no two atoms closer than this
    side: str = "exit"                 # "exit": beam passes the flake first. TODO(4a): sample orientation
    dw_sigmas_A: dict[str, float] = field(default_factory=lambda: {"Si": 0.08, "N": 0.08})  # PROVISIONAL
    seed: int = 0


@dataclass
class SpecimenTiltConfig:
    """Specimen tilt about x, applied by shearing the assembled cell (flake and membrane), as in
    the tilt series (`sim.diffraction.shear_atoms`; CLAUDE.md: not abTEM's tilted propagator)."""
    angle_mrad: float = 0.0            # 0 → no tilt, atoms untouched
    axis: str = "x"                    # only x: s_z = g_y·tan θ
    pivot: str = "interface"           # height that does not move: "interface" (midway between the
                                       # metal planes at the twisted interface, so the scan stays
                                       # aligned with the 2c maps there) | "mean" (shear_atoms' default;
                                       # with a membrane its mean height lies inside the SiNx and the
                                       # flake would shift by tilt × ~100 Å, ≈ 1 Å at 10 mrad)


@dataclass
class MoireFourDSTEMConfig:
    """Config for scripts/04a_fourdstem_moire.py."""
    structure: str = ""                # relaxed .extxyz from 02b (set with --set structure=...)
    energy_eV: float = 80e3
    potential: PotentialConfig = field(default_factory=lambda: PotentialConfig(slicing=1.0))
    probe: ProbeConfig = field(default_factory=ProbeConfig)
    scan: ScanConfig = field(default_factory=lambda: ScanConfig(region="moire_period", step_A=2.0))
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    method: str = "prism"              # "prism" or "multislice"
    prism_interpolation: int = 1
    membrane: MembraneConfig | None = None
    tilt: SpecimenTiltConfig = field(default_factory=SpecimenTiltConfig)
    max_size_GB: float = 50.0          # refuse to start a scan whose dataset would be larger


# Slicing: relaxed layers are rippled (±0.5 Å in free-standing antiparallel bilayers) and a
# membrane is a continuum of heights, so `atomic_planes` slicing does not apply; the default is
# uniform 1 Å slices. The 01a slicing sweep includes 1.0 Å to check that against atomic planes.


def prepare_cell(atoms: Atoms) -> Atoms:
    """Exact orthogonal copy (L × L√3, two moiré cells) of the relaxed hexagonal moiré cell.

    The structure is rotated so a1 lies along x; ``info["frame_rotation_deg"]`` records that
    rotation so scan coordinates can be mapped back onto the 2c ground-truth grid (see
    `to_structure_frame`). A relaxed cell that is not exactly hexagonal (free-cell relaxation)
    is made orthogonal by its tiny residual shear, recorded in ``info["orthogonalisation_shear"]``;
    more than 1e-3 raises. ``atom_uid`` and ``positions_rigid`` are dropped (atoms are doubled).
    """
    cell = np.asarray(atoms.cell)
    a1, a2 = cell[0, :2], cell[1, :2]
    phi = math.atan2(a1[1], a1[0])
    rotation = np.array([[math.cos(-phi), -math.sin(-phi)], [math.sin(-phi), math.cos(-phi)]])
    a1r, a2r = rotation @ a1, rotation @ a2
    if a2r[0] < 0:                      # a2 at 120° to a1 → use a1 + a2 (at 60°)
        a2r = a2r + a1r
    if abs(np.linalg.norm(a2r) / np.linalg.norm(a1r) - 1) > 1e-3 or a2r[1] <= 0:
        raise ValueError(f"cell is not a hexagonal moiré cell: a1 = {a1}, a2 = {a2}")
    short = 2 * a2r - a1r               # (0, L√3) for an exactly hexagonal cell
    shear = float(short[0] / short[1])
    if abs(shear) > 1e-3:
        raise ValueError(f"cell is {shear:.2e} away from hexagonal; refusing to orthogonalise")

    xy = atoms.get_positions()[:, :2] @ rotation.T
    both = np.vstack([xy, xy + a2r])     # the two cosets of the moiré lattice in the rectangle
    fractional = np.linalg.solve(np.array([a1r, short]).T, both.T).T
    fractional -= np.floor(fractional)
    width, height = float(a1r[0]), float(short[1])
    positions = np.column_stack([fractional * [width, height], np.tile(atoms.get_positions()[:, 2], 2)])

    ortho = Atoms(numbers=np.tile(atoms.numbers, 2), positions=positions,
                  cell=[[width, 0, 0], [0, height, 0], [0, 0, cell[2, 2]]], pbc=True)
    for name in (LAYER, BLOCK, SUBLAYER):
        ortho.set_array(name, np.tile(np.asarray(atoms.arrays[name]), 2))
    ortho.info = {key: atoms.info[key] for key in REQUIRED_INFO if key in atoms.info}
    ortho.info.update(moire_period_A=width, frame_rotation_deg=math.degrees(phi),
                      orthogonalisation_shear=shear, flipped_about_x=False,
                      relaxed=bool(atoms.info.get("relaxed", False)))
    return ortho


def to_structure_frame(xy: np.ndarray, ortho: Atoms) -> np.ndarray:
    """In-plane points of the 4D-STEM cell → the relaxed structure's own Cartesian frame (the
    frame of its 02c maps): undo the flip about x (membrane on the exit side) and the rotation."""
    xy = np.array(xy, dtype=float)
    if ortho.info.get("flipped_about_x"):
        xy[..., 1] = -xy[..., 1]
    phi = math.radians(ortho.info["frame_rotation_deg"])
    rotation = np.array([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]])
    return xy @ rotation.T


def amorphous_membrane(cell_xy: np.ndarray, cfg: MembraneConfig, z_top_A: float) -> Atoms:
    """Random-packed Si/N slab filling `cell_xy` (2×2, orthogonal) from z_top − thickness to
    z_top, at the configured density and composition, no two atoms closer than
    `min_distance_A` (periodic in x and y). Deterministic for a given seed.

    Candidates are drawn in batches; a candidate is dropped if it is too close to an accepted
    atom or to an earlier candidate of its batch (random sequential addition, vectorised).
    """
    width, height = float(cell_xy[0][0]), float(cell_xy[1][1])
    elements = list(cfg.composition)
    fractions = np.array([cfg.composition[e] for e in elements], float)
    fractions /= fractions.sum()
    mean_mass = float(sum(f * atomic_masses[atomic_numbers[e]] for e, f in zip(elements, fractions)))
    number_density = cfg.density_g_cm3 * AVOGADRO / mean_mass * 1e-24          # atoms per Å³
    n_target = int(round(number_density * width * height * cfg.thickness_A))

    rng = np.random.default_rng(cfg.seed)
    box = np.array([width, height, cfg.thickness_A + 10 * cfg.min_distance_A])   # z padded: not periodic
    accepted = np.empty((0, 3))
    for _ in range(200):
        missing = n_target - len(accepted)
        if missing <= 0:
            break
        candidates = rng.random((int(missing * 1.3) + 16, 3)) * [width, height, cfg.thickness_A]
        keep = np.ones(len(candidates), bool)
        if len(accepted):
            near = cKDTree(accepted, boxsize=box).query_ball_point(candidates, cfg.min_distance_A,
                                                                   return_length=True)
            keep &= near == 0
        pairs = cKDTree(candidates, boxsize=box).query_pairs(cfg.min_distance_A, output_type="ndarray")
        keep[pairs.max(axis=1)] = False
        accepted = np.vstack([accepted, candidates[keep][:missing]])
    else:
        raise RuntimeError(f"could not pack {n_target} atoms at {cfg.min_distance_A} Å spacing")

    counts = np.floor(fractions * n_target).astype(int)
    counts[0] += n_target - counts.sum()
    symbols = np.repeat(elements, counts)
    rng.shuffle(symbols)
    positions = accepted.copy()
    positions[:, 2] += z_top_A - cfg.thickness_A
    slab = Atoms(symbols=list(symbols), positions=positions,
                 cell=[[width, 0, 0], [0, height, 0], [0, 0, 1.0]], pbc=[True, True, False])
    for name in (LAYER, BLOCK, SUBLAYER):
        slab.set_array(name, np.full(len(slab), LAYER_MEMBRANE, dtype=int))
    return slab


def assemble(flake: Atoms, membrane: MembraneConfig | None) -> Atoms:
    """Flake plus membrane in one cell, VACUUM_A of vacuum below and above everything.

    The membrane touches the bottom layer (layer 0), which is the side the flake lies on.
    abTEM propagates along +z, so for side='exit' (beam meets the flake first) the flake is
    turned over by 180° about x first, putting layer 0 on top (``info["flipped_about_x"]``).
    Membrane atoms are tagged layer −1."""
    flake = flake.copy()
    if membrane is None:
        return _with_vacuum(flake)
    if membrane.side not in ("exit", "entrance"):
        raise ValueError(f"membrane.side must be 'exit' or 'entrance', got {membrane.side!r}")

    height = float(flake.cell[1, 1])
    if membrane.side == "exit":
        positions = flake.get_positions()
        positions[:, 1] = np.mod(-positions[:, 1], height)
        positions[:, 2] = -positions[:, 2]
        flake.set_positions(positions)
        flake.info["flipped_about_x"] = True

    contact = (np.asarray(flake.arrays[LAYER]) == 0) & (np.asarray(flake.arrays[SUBLAYER]) == 0)
    z_contact = flake.get_positions()[contact, 2]
    if membrane.side == "exit":
        z_top = z_contact.max() + membrane.gap_A + membrane.thickness_A
    else:
        z_top = z_contact.min() - membrane.gap_A
    slab = amorphous_membrane(np.asarray(flake.cell)[:2, :2], membrane, z_top)

    combined = flake.copy()
    combined.extend(slab)
    combined.info = dict(flake.info)
    return _with_vacuum(combined)


def interface_height(atoms: Atoms) -> float:
    """z (Å) midway between the metal planes of the two layers at the twisted interface (the top
    layer of block 0 and the bottom layer of block 1), membrane atoms ignored. Works for a flake
    turned over by `assemble` (block tags are kept)."""
    layer, block = np.asarray(atoms.arrays[LAYER]), np.asarray(atoms.arrays[BLOCK])
    metal = np.asarray(atoms.arrays[SUBLAYER]) == 1
    if not ((block == 0).any() and (block == 1).any()):
        raise ValueError("interface_height needs atoms of both blocks (BLOCK tags 0 and 1)")
    z = atoms.get_positions()[:, 2]
    below = metal & (layer == layer[block == 0].max())                  # top layer of the bottom block
    above = metal & (layer == layer[block == 1].min())                  # bottom layer of the top block
    return 0.5 * (float(z[below].mean()) + float(z[above].mean()))


def apply_specimen_tilt(atoms: Atoms, cfg: SpecimenTiltConfig) -> Atoms:
    """Tilted copy of the assembled cell: every atom moves along y by (z − z_pivot)·tan θ and
    is wrapped into the cell (`sim.diffraction.shear_atoms` with the pivot of `cfg`). Records
    ``specimen_tilt_mrad`` and ``tilt_pivot_A`` in ``atoms.info`` so 4a can put them in its
    summary "frame" and 4c can match them. A zero angle returns `atoms` unchanged (no info)."""
    if cfg.axis != "x":
        raise ValueError(f"tilt.axis must be 'x', got {cfg.axis!r}")
    if cfg.pivot not in ("interface", "mean"):
        raise ValueError(f"tilt.pivot must be 'interface' or 'mean', got {cfg.pivot!r}")
    if cfg.angle_mrad == 0.0:
        return atoms
    from wse2_4dstem.sim.diffraction import shear_atoms

    pivot = interface_height(atoms) if cfg.pivot == "interface" else float(atoms.get_positions()[:, 2].mean())
    tilted = shear_atoms(atoms, math.degrees(float(cfg.angle_mrad) * 1e-3), axis="x", z_pivot_A=pivot)
    tilted.info = dict(atoms.info)
    tilted.info["specimen_tilt_mrad"] = float(cfg.angle_mrad)
    tilted.info["tilt_pivot_A"] = pivot
    return tilted


def _with_vacuum(atoms: Atoms) -> Atoms:
    z = atoms.get_positions()[:, 2]
    atoms.translate([0.0, 0.0, VACUUM_A - z.min()])
    cell = np.array(atoms.cell)
    cell[2] = [0.0, 0.0, float(z.max() - z.min()) + 2 * VACUUM_A]
    atoms.set_cell(cell)
    atoms.pbc = True
    return atoms


def scan_region(atoms: Atoms, cfg: MoireFourDSTEMConfig
                ) -> tuple[tuple[float, float], tuple[float, float], tuple[int, int]]:
    """Scan start, end (Å) and gpts.

    ``moire_period``: an L × (√3/2)L rectangle at the origin — one moiré cell's area, so it
    contains every local stacking once. ``full``: the whole orthogonal cell (two moiré cells).
    ``custom``: start_A/end_A as in `fourdstem.scan_region`. gpts from step_A or given directly.
    """
    width, height = float(atoms.cell[0, 0]), float(atoms.cell[1, 1])
    if cfg.scan.region == "moire_period":
        start, end = np.zeros(2), np.array([width, height / 2])
    elif cfg.scan.region == "full":
        start, end = np.zeros(2), np.array([width, height])
    elif cfg.scan.region == "custom":
        if cfg.scan.start_A is None or cfg.scan.end_A is None:
            raise ValueError("scan.region 'custom' needs start_A and end_A")
        start, end = np.asarray(cfg.scan.start_A, float), np.asarray(cfg.scan.end_A, float)
    else:
        raise ValueError(f"unknown scan.region {cfg.scan.region!r} (use 'moire_period', 'full' or 'custom')")
    return tuple(start), tuple(end), scan_gpts(start, end, cfg.scan)


def estimate_cost(atoms: Atoms, cfg: MoireFourDSTEMConfig) -> dict:
    """What the dry run prints: atom counts (flake, membrane), cell, potential gpts, number of
    slices, scan gpts and positions, pattern shape, dataset size in GB. Run time is not
    predicted — measure it on a small cell first (docs/hpc_setup.md "Where to run what")."""
    _, _, gpts = scan_region(atoms, cfg)
    if cfg.detector.downsample_to:
        pattern = (int(cfg.detector.downsample_to),) * 2
    else:
        pattern = pattern_shape(atoms, cfg)
    if cfg.potential.slicing == "atomic_planes":
        n_slices = len(atomic_plane_slices(atoms))
    else:
        n_slices = int(math.ceil(float(atoms.cell[2, 2]) / float(cfg.potential.slicing)))
    membrane = np.asarray(atoms.arrays[LAYER]) == LAYER_MEMBRANE
    cell = np.diag(np.asarray(atoms.cell))
    return {
        "n_atoms_flake": int((~membrane).sum()),
        "n_atoms_membrane": int(membrane.sum()),
        "cell_A": [float(value) for value in cell],
        "potential_gpts": [int(math.ceil(length / cfg.potential.sampling_A)) for length in cell[:2]],
        "n_slices": n_slices,
        "scan_gpts": list(gpts),
        "n_positions": int(gpts[0] * gpts[1]),
        "pattern_shape": list(pattern),
        "dataset_GB": gpts[0] * gpts[1] * pattern[0] * pattern[1] * 4 / 1e9,
    }


def run_moire_scan(atoms: Atoms, cfg: MoireFourDSTEMConfig, run: "Run" | None = None
                   ) -> "DiffractionPatterns":
    """Refuse if the predicted dataset exceeds ``max_size_GB``; otherwise scan with the shared
    `fourdstem.simulate_scan` (flake sigmas from the material, membrane sigmas from its config)."""
    cost = estimate_cost(atoms, cfg)
    if cost["dataset_GB"] > cfg.max_size_GB:
        raise ValueError(f"predicted dataset {cost['dataset_GB']:.1f} GB exceeds max_size_GB = "
                         f"{cfg.max_size_GB}; coarsen scan.step_A, crop the region or downsample")
    material = load_material(atoms.info["material"])
    extra_sigmas = dict(cfg.membrane.dw_sigmas_A) if cfg.membrane else None
    start, end, gpts = scan_region(atoms, cfg)
    return simulate_scan(atoms, material, cfg, start, end, gpts, run=run, extra_sigmas=extra_sigmas)
