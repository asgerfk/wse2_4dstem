"""Task 4c — a simulated library of Bragg-beam intensities versus interlayer shift, for Bragg
interferometry on stacks the first-harmonic model of 4b cannot describe (6+6 on 2026-11-21:
residual 20–35 %, reconstruction found at 0.5–0.7 correlation, although the disk maps show it).

Library. For the N+N stack of a 4a run, built *untwisted* with the same layers, orientations,
metal offsets and lattice constant as `structures.twisted.build_twisted_stack`, the top block is
shifted rigidly by U over an n × n grid of the lattice cell. Each entry is a plane-wave
multislice (same potential settings and frozen phonons as the 4a run) and stores the Bragg
intensity of every requested beam hk (its own pixel of the periodic cell's pattern; diffuse
scattering around it lands in the per-disk offset A_n below). One library therefore serves
every α of a cell and side, unless the aperture is sampled (`aperture_samples` > 1).

Why this describes the twisted scan (locally-commensurate approximation). In the lens where
the bottom and top disks of hk overlap, the twisted measurement at a probe position r is the
diffraction of the local stack, i.e. of an untwisted stack whose top block is shifted by the
local registry. Rotating the local top block back by −θ about r makes it untwisted; the shift
it then has relative to the bottom block is R⁻¹U(r), with U the registry of 4b
(U = (R − 1) r + u_t − R u_b). So the model for disk n is

    I_n(r) = A_n + s_n · L_hk(R⁻¹ U(r))

with L_hk the library (periodic in the lattice), and A_n, s_n a per-disk offset and scale (lens
area vs disk, membrane attenuation and diffuse background). L_hk is evaluated through its
Fourier series over the shift grid — smooth, with analytic gradients for the Gauss–Newton fit
of 4b — and it contains every harmonic, where 4b's "harmonic1" keeps only ±g.

Origin and sign. The builder puts the two interface layers metal-over-metal at the rotation
centre, so U = 0 of the library is exactly the twisted cell's registry at r = 0: the library
fit has no free global shift or sign (unlike "harmonic1"); its U can be compared with the 2c
reference directly, modulo top-lattice vectors.

Turning over. A 4a run with ``flipped_about_x`` has its flake rotated by 180° about the 4a x
axis. In the structure frame that is a 180° rotation about the x axis followed by an in-plane
rotation, and in-plane rotations only move the spots. So the library stack is turned over about
its own x axis (as `moire.assemble` does: y → −y, z → −z) and beam hk is read at (g_x, −g_y).

Known approximations: rigid blocks (no relaxation inside a block, which 2c shows decays over
~1.4 layers from the interface), the rigid interlayer spacing (2c: 6.6–7.2 Å across the moiré
at the interface), and plane-wave illumination at normal incidence unless `aperture_samples`
> 1 (α ≤ 2 mrad; excitation errors across the aperture are small for ≤ 12 layers but not zero).
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from wse2_4dstem.analysis import bragg_interferometry as bi

if TYPE_CHECKING:
    from ase import Atoms

    from wse2_4dstem.runs import Run

LIBRARY_SCHEMA_VERSION = 1
STACK_VACUUM_A = 10.0                  # only places the layers along z; moire.assemble then
                                       # leaves VACUUM_A above and below, as in the 4a cells


@dataclass
class BraggLibraryConfig:
    """Config for scripts/04c_bragg_library.py."""
    run: str = ""                      # 4a run the library must match: structure info (N+N,
                                       # interface, a), frame (flip), energy, α, potential settings
    shifts: int = 12                   # shift grid: shifts × shifts over the lattice cell
    repeats: list[int] = field(default_factory=lambda: [8, 5])   # orthogonal cells (a × a√3) in
                                       # the simulation cell: 26 × 28 Å, so frozen phonons decorrelate
    families: list[str] = field(default_factory=lambda: ["10", "11"])
    aperture_samples: int = 1          # 1 → normal incidence; n → plane waves on an n-point grid
                                       # inside the probe aperture (radius α), intensities averaged
    n_frozen_phonons: int | None = None   # None → as in the 4a run


@dataclass
class BraggLibrary:
    hk: np.ndarray                     # (n, 2) int, bottom-lattice indices of each beam
    family: list[str]                  # "10" / "11" per beam
    g_structure: np.ndarray            # (n, 2) 1/Å, structure frame (unflipped)
    shifts_fractional: np.ndarray      # (s, s, 2) shift grid in lattice coordinates
    intensity: np.ndarray              # (n, s, s) beam intensity per shift (fraction of the incident beam)
    a_A: float
    meta: dict[str, Any]               # source 4a run, structure info, flipped, energy, α, potential,
                                       # repeats, aperture tilts, schema version


# --- geometry -----------------------------------------------------------------------------------

def library_shift_grid(n: int) -> np.ndarray:
    """(n, n, 2) fractional shifts (i/n, j/n) of the lattice cell."""
    steps = np.arange(n) / n
    first, second = np.meshgrid(steps, steps, indexing="ij")
    return np.stack([first, second], axis=-1)


def disk_indices(g_structure: np.ndarray, a_A: float) -> np.ndarray:
    """(n, 2) int bottom-lattice indices hk of reciprocal vectors g (structure frame): g = h b1 + k b2."""
    from wse2_4dstem.structures.layers import lattice_vectors

    raw = np.asarray(g_structure, float) @ lattice_vectors(a_A).T          # a_i·g = h, k
    indices = np.round(raw)
    if not np.allclose(raw, indices, atol=1e-6):
        raise ValueError("vectors are not reciprocal-lattice vectors of this lattice constant")
    return indices.astype(int)


def library_beams(a_A: float, families: list[str]) -> tuple[np.ndarray, list[str], np.ndarray]:
    """(hk (n, 2) int, family labels, g_structure (n, 2)) for the requested families, in the
    order `bragg_interferometry.bragg_disks` uses (by family, then angle), so disks and library
    beams can be matched by hk."""
    vectors, labels = [], []
    for family in families:
        g = bi._family_vectors(a_A, family)
        vectors.append(g)
        labels += [family] * len(g)
    g_structure = np.vstack(vectors)
    return disk_indices(g_structure, a_A), labels, g_structure


def spot_positions(g_structure: np.ndarray, flipped: bool) -> np.ndarray:
    """Where beam g appears in the library's own pattern: (g_x, −g_y) for a turned-over stack."""
    g = np.array(g_structure, dtype=float)
    if flipped:
        g[..., 1] = -g[..., 1]
    return g


def shifted_stack(structure_info: dict[str, Any], a_A: float, shift_A: np.ndarray,
                  repeats: list[int], flipped: bool) -> "Atoms":
    """Untwisted N+N stack in an orthogonal (repeats[0]·a) × (repeats[1]·a√3) cell: the layers of
    `build_twisted_stack` at θ = 0 (shared `structures.twisted.stack_layers`), the top block moved
    in-plane by `shift_A` (structure frame), then turned over about x if `flipped` — through
    `moire.assemble` with a zero-thickness exit-side membrane, the 4a code path."""
    from wse2_4dstem.materials import load_material
    from wse2_4dstem.sim import moire
    from wse2_4dstem.structures import BLOCK
    from wse2_4dstem.structures.layers import lattice_vectors
    from wse2_4dstem.structures.stacks import concatenate
    from wse2_4dstem.structures.twisted import lattice_points_in_cell, stack_layers

    material = load_material(structure_info.get("material", "wse2"))
    basis = lattice_vectors(a_A)
    width, height = repeats[0] * a_A, repeats[1] * a_A * math.sqrt(3.0)
    points = lattice_points_in_cell(basis, np.array([[width, 0.0], [0.0, height]]))
    if len(points) != 2 * repeats[0] * repeats[1]:
        raise RuntimeError(f"found {len(points)} lattice sites in the library cell, expected "
                           f"{2 * repeats[0] * repeats[1]}")
    layers, cell_height = stack_layers(material, int(structure_info["n_bottom"]), int(structure_info["n_top"]),
                                       structure_info["interface"], {0: basis, 1: basis},
                                       {0: points, 1: points}, STACK_VACUUM_A)
    shift = np.asarray(shift_A, float)
    for layer in layers:
        if int(layer.arrays[BLOCK][0]) == 1:
            positions = layer.get_positions()
            positions[:, :2] += shift
            layer.set_positions(positions)
    atoms = concatenate(layers, np.diag([width, height, cell_height]))
    atoms.wrap()
    atoms.info = {"material": material.name, "n_bottom": int(structure_info["n_bottom"]),
                  "n_top": int(structure_info["n_top"]), "interface": structure_info["interface"],
                  "a_used": float(a_A), "flipped_about_x": False}
    membrane = moire.MembraneConfig(thickness_A=0.0, side="exit") if flipped else None
    return moire.assemble(atoms, membrane)


def aperture_tilts(semiangle_mrad: float, samples: int) -> np.ndarray:
    """(m, 2) beam tilts (mrad): [(0, 0)] for 1 sample, else the points of a square grid with
    `samples` points across the diameter that fall inside the aperture."""
    if samples <= 1:
        return np.zeros((1, 2))
    axis = np.linspace(-semiangle_mrad, semiangle_mrad, samples)
    grid = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
    return grid[np.linalg.norm(grid, axis=1) <= semiangle_mrad * (1 + 1e-9)]


# --- simulation ---------------------------------------------------------------------------------

def simulate_entry(stack: "Atoms", material, potential, energy_eV: float, spots: np.ndarray,
                   tilts_mrad: np.ndarray) -> np.ndarray:
    """(n,) Bragg intensities of one shift: plane-wave multislice (frozen phonons averaged, as
    `sim.diffraction.simulate_diffraction`), for each tilt in `tilts_mrad` (abTEM beam tilt —
    fine here: α ≤ 2 mrad shifts a 0.5 Å slice by ≤ 0.001 Å), read at the spot's pixel
    (`tilt.bragg.integrate_bragg` with a radius of half the reciprocal pixel, so exactly one
    pixel; a spot off the pixel grid raises), averaged over tilts."""
    import abtem
    from abtem.core.energy import energy2wavelength

    from wse2_4dstem.sim.potential import build_potential
    from wse2_4dstem.tilt.bragg import _q_grids, integrate_bragg

    built = build_potential(stack, potential, material)
    max_angle = 1.2 * float(np.max(np.linalg.norm(spots, axis=1))) * energy2wavelength(energy_eV) * 1e3 + 5.0
    total = np.zeros(len(spots))
    for tilt in np.asarray(tilts_mrad, float):
        wave = abtem.PlaneWave(energy=float(energy_eV), tilt=(float(tilt[0]), float(tilt[1])))
        patterns = wave.multislice(built).diffraction_patterns(max_angle=max_angle)
        while len(patterns.shape) > 2:                   # frozen phonons (see CLAUDE.md)
            patterns = patterns.mean(0)
        patterns = patterns.compute().to_cpu()
        radius = 0.5 * float(min(patterns.sampling))
        qx, qy = _q_grids(patterns)
        for spot in spots:
            count = int(np.count_nonzero((qx - spot[0]) ** 2 + (qy - spot[1]) ** 2 < radius ** 2))
            if count != 1:
                raise ValueError(f"spot {spot} covers {count} pixels of the library pattern: the "
                                 f"cell repeats must make it a reciprocal-grid point")
        values = integrate_bragg(patterns, dict(enumerate(spots)), radius)
        total += np.array([values[index] for index in range(len(spots))])
    return total / len(tilts_mrad)


def _read_source(cfg: BraggLibraryConfig) -> dict[str, Any]:
    """What the library takes from its 4a run: structure info, frame, energy, α, potential."""
    from wse2_4dstem.config import from_dict
    from wse2_4dstem.sim.potential import PotentialConfig
    from wse2_4dstem.storage import load_json

    run_dir = Path(cfg.run)
    record = load_json(run_dir / "run.json")
    summary = load_json(run_dir / "summary.json")
    config = record["config"]
    potential = from_dict(PotentialConfig, dict(config["potential"]))
    if cfg.n_frozen_phonons is not None:
        potential.n_frozen_phonons = int(cfg.n_frozen_phonons)
    info = dict(summary["structure_info"])
    return {"info": info, "frame": dict(summary["frame"]), "energy_eV": float(config["energy_eV"]),
            "semiangle_mrad": float(config["probe"]["semiangle_mrad"]), "potential": potential,
            "a_A": bi.lattice_constant(info), "flipped": bool(summary["frame"].get("flipped_about_x"))}


def estimate_cost(cfg: BraggLibraryConfig) -> dict[str, Any]:
    """What --dry-run prints: atoms per entry, cell, potential gpts, slices, number of entries
    (shifts² × tilts × frozen phonons) and the library size."""
    from wse2_4dstem.sim.potential import atomic_plane_slices

    source = _read_source(cfg)
    stack = shifted_stack(source["info"], source["a_A"], np.zeros(2), cfg.repeats, source["flipped"])
    potential = source["potential"]
    cell = np.diag(np.asarray(stack.cell))
    if potential.slicing == "atomic_planes":
        n_slices = len(atomic_plane_slices(stack))
    else:
        n_slices = int(math.ceil(float(cell[2]) / float(potential.slicing)))
    tilts = aperture_tilts(source["semiangle_mrad"], cfg.aperture_samples)
    n_beams = sum(6 for _ in cfg.families)
    return {"atoms_per_entry": len(stack), "cell_A": [round(float(v), 2) for v in cell],
            "potential_gpts": [int(math.ceil(v / potential.sampling_A)) for v in cell[:2]],
            "n_slices": n_slices, "entries": cfg.shifts ** 2, "tilts": len(tilts),
            "frozen_phonons": int(potential.n_frozen_phonons),
            "multislice_runs": cfg.shifts ** 2 * len(tilts) * int(potential.n_frozen_phonons),
            "library_kB": round(n_beams * cfg.shifts ** 2 * 8 / 1e3, 1)}


def build_library(cfg: BraggLibraryConfig, run: "Run") -> BraggLibrary:
    """Read the 4a run, loop over the shift grid with `shifted_stack` + `simulate_entry`, and
    write ``library.npz`` after every row of shifts, so an interrupted build resumes (driver
    --resume) from the first missing row."""
    from wse2_4dstem.config import to_dict
    from wse2_4dstem.materials import load_material
    from wse2_4dstem.structures.layers import lattice_vectors

    source = _read_source(cfg)
    a, info, flipped = source["a_A"], source["info"], source["flipped"]
    material = load_material(info.get("material", "wse2"))
    hk, family, g = library_beams(a, cfg.families)
    spots = spot_positions(g, flipped)
    grid = library_shift_grid(cfg.shifts)
    tilts = aperture_tilts(source["semiangle_mrad"], cfg.aperture_samples)
    meta = {"schema_version": LIBRARY_SCHEMA_VERSION, "run": str(cfg.run), "structure_info": info,
            "flipped": flipped, "energy_eV": source["energy_eV"],
            "semiangle_mrad": source["semiangle_mrad"], "potential": to_dict(source["potential"]),
            "repeats": list(cfg.repeats), "aperture_samples": int(cfg.aperture_samples),
            "tilts_mrad": tilts.tolist(), "families": list(cfg.families)}

    path = run.path("library.npz")
    intensity = np.full((len(hk), cfg.shifts, cfg.shifts), np.nan)
    if path.exists():
        previous = load_library(path)
        if previous.intensity.shape != intensity.shape or not np.array_equal(previous.hk, hk):
            raise ValueError(f"{path} was built with other shifts or beams; start a new run")
        intensity = previous.intensity
    basis = lattice_vectors(a)
    library = BraggLibrary(hk=hk, family=family, g_structure=g, shifts_fractional=grid,
                           intensity=intensity, a_A=a, meta=meta)
    for row in range(cfg.shifts):
        if np.isfinite(intensity[:, row, :]).all():
            continue
        started = time.perf_counter()
        for column in range(cfg.shifts):
            stack = shifted_stack(info, a, grid[row, column] @ basis, cfg.repeats, flipped)
            intensity[:, row, column] = simulate_entry(stack, material, source["potential"],
                                                       source["energy_eV"], spots, tilts)
        save_library(library, path)
        print(f"[4c] row {row + 1}/{cfg.shifts} ({time.perf_counter() - started:.0f} s)", flush=True)
    return library


def save_library(library: BraggLibrary, path: str | Path) -> Path:
    """``library.npz``: see docs/data_contracts.md §5."""
    path = Path(path).with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, hk=library.hk, family=np.asarray(library.family),
                        g_structure=library.g_structure, shifts_fractional=library.shifts_fractional,
                        intensity=library.intensity, a_A=library.a_A,
                        meta=json.dumps(library.meta, default=float))
    return path


def load_library(path: str | Path) -> BraggLibrary:
    """A library from ``library.npz`` or its run directory."""
    path = Path(path)
    if path.is_dir():
        path = path / "library.npz"
    data = np.load(path.with_suffix(".npz"), allow_pickle=False)
    return BraggLibrary(hk=data["hk"].astype(int), family=[str(v) for v in data["family"]],
                        g_structure=data["g_structure"], shifts_fractional=data["shifts_fractional"],
                        intensity=data["intensity"], a_A=float(data["a_A"]),
                        meta=json.loads(str(data["meta"])))


def check_matches(library: BraggLibrary, scan: "bi.ScanData") -> None:
    """Raise unless `library` was built for this 4a scan's stack: N+N, interface, lattice
    constant, flip, energy (and α if the aperture was sampled); and is complete."""
    from abtem.core.energy import energy2wavelength

    problems = []
    info = library.meta["structure_info"]
    for key in ("n_bottom", "n_top", "interface"):
        if str(info.get(key)) != str(scan.structure_info.get(key)):
            problems.append(f"{key}: library {info.get(key)}, scan {scan.structure_info.get(key)}")
    a = bi.lattice_constant(scan.structure_info)
    if abs(library.a_A - a) > 1e-6 * a:
        problems.append(f"lattice constant: library {library.a_A:.6f} Å, scan {a:.6f} Å")
    if bool(library.meta["flipped"]) != bool(scan.frame.get("flipped_about_x")):
        problems.append(f"flipped: library {library.meta['flipped']}, scan {scan.frame.get('flipped_about_x')}")
    if abs(energy2wavelength(library.meta["energy_eV"]) - scan.wavelength_A) > 1e-9 * scan.wavelength_A:
        problems.append(f"energy: library {library.meta['energy_eV']} eV")
    if len(library.meta.get("tilts_mrad", [[0, 0]])) > 1 and abs(library.meta["semiangle_mrad"] - scan.semiangle_mrad) > 1e-9:
        problems.append(f"α: library {library.meta['semiangle_mrad']} mrad (aperture-sampled), scan {scan.semiangle_mrad}")
    if not np.isfinite(library.intensity).all():
        problems.append("library is incomplete (resume its build)")
    if problems:
        raise ValueError("library does not match this scan: " + "; ".join(problems))


# --- the model for 4b -----------------------------------------------------------------------------

class LibraryModel(bi.DiskModel):
    """The per-disk model columns [1, L_hk(R⁻¹U)] for the 4b fit, with U in the structure frame.

    L_hk is the library's 2D Fourier series over the shift grid (np.fft.fft2 over the two shift
    axes, all harmonics of the grid), evaluated at the fractional coordinates f of R⁻¹U:
    L(f) = Re Σ_m c_m exp(2πi m·f). Its gradient with respect to U follows analytically. Disks
    are matched to library beams by hk; a disk without a beam raises."""

    param_names = ("A", "s")
    shift_invariant = False

    def __init__(self, library: BraggLibrary, hk: np.ndarray, theta_deg: float):
        from wse2_4dstem.structures.layers import lattice_vectors

        hk = np.asarray(hk, int)
        index = []
        for row in hk:
            match = np.flatnonzero((library.hk == row).all(axis=1))
            if not len(match):
                raise ValueError(f"the library has no beam hk = {tuple(row)} (beams: {library.hk.tolist()})")
            index.append(int(match[0]))
        values = np.asarray(library.intensity, float)[index]                  # (n, s, s)
        if not np.isfinite(values).all():
            raise ValueError("the library is incomplete")
        shifts = values.shape[1]
        coefficients = np.fft.fft2(values, axes=(1, 2)) / shifts ** 2
        frequencies = np.rint(np.fft.fftfreq(shifts, d=1.0 / shifts)).astype(int)
        first, second = np.meshgrid(frequencies, frequencies, indexing="ij")
        self._modes = np.stack([first.ravel(), second.ravel()], axis=1).astype(float)   # (K, 2)
        self._coefficients = coefficients.reshape(len(index), -1)                  # (n, K)
        basis = lattice_vectors(library.a_A)
        # f = (R⁻¹ U)ᵀ · basis⁻¹  →  f = Uᵀ · F
        self._to_fractional = bi.rotation(-theta_deg).T @ np.linalg.inv(basis)
        self.lattice_basis = basis @ bi.rotation(theta_deg).T                     # top lattice
        self.max_step_A = 0.1 * math.sqrt(3.0) * library.a_A / 4.0               # 0.1 / (2|g10|)

    def _exponentials(self, u: np.ndarray) -> np.ndarray:
        fractional = np.asarray(u, float).T @ self._to_fractional                # (P, 2)
        return np.exp(2j * np.pi * fractional @ self._modes.T)                   # (P, K)

    def values(self, u: np.ndarray) -> np.ndarray:
        """(n, P) L_hk(R⁻¹U) for U (2, P), Å, structure frame."""
        return np.real(self._coefficients @ self._exponentials(u).T)

    def gradients(self, u: np.ndarray) -> np.ndarray:
        """(n, P, 2) ∂L_hk(R⁻¹U)/∂U."""
        exponentials = self._exponentials(u)                                     # (P, K)
        by_fraction = np.stack([np.real(self._coefficients @ (2j * np.pi * self._modes[:, j] * exponentials).T)
                                for j in range(2)], axis=-1)                     # (n, P, 2) ∂/∂f_j
        return by_fraction @ self._to_fractional.T                                # ∂/∂U_l = Σ_j ∂/∂f_j F[l, j]

    def columns(self, u: np.ndarray) -> np.ndarray:
        values = self.values(u)
        return np.stack([np.ones_like(values), values], axis=-1)

    def derivatives(self, u: np.ndarray) -> np.ndarray:
        gradients = self.gradients(u)
        return np.stack([np.zeros_like(gradients), gradients], axis=-2)
