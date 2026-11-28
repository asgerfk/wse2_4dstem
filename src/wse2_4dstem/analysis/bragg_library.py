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
~1.4 layers from the interface), one height per atomic plane (2c: the interface spacing varies
over 6.6–7.2 Å across the moiré; see "Vertical geometry"), and plane-wave illumination at normal incidence unless `aperture_samples`
> 1 (α ≤ 2 mrad; excitation errors across the aperture are small for ≤ 12 layers but not zero).

Depth profile (`depth.profile` ≠ "none"). Rigid blocks fail for 6+6 (2026-11-22): with A, s
refitted at the *true* 2c interface U the residual is 0.27–0.41, worse than at the plain rigid
twist (0.17–0.30), because moving whole 6-layer blocks by the interface reconstruction
overstates it — in 2c it decays over ~1.4 layers. So split U into the rigid twist, known
absolutely at every position, and the reconstruction d (unknown, |d| ≤ 0.37 Å for 6+6 at 2°,
0.46 Å for 1+1), and let d fade with depth. Rotating the local top block back by −θ about r
(as above), top layer t sits at (1 − R⁻¹) r + R⁻¹u_t and bottom layer b at u_b relative to the
untwisted lattice, so with u_t,j = w_t[j] u_t0 and u_b,j = w_b[j] u_b0 (j = depth from the
interface, w[0] = 1), exactly:

    V = R⁻¹ U_rigid(r) = (1 − R⁻¹) r,   d = R⁻¹ U − V = R⁻¹u_t0 − u_b0   (library frame)
    bottom layer at depth j:  shift −(1 − τ) w_b[j] d          (τ: the top block's share of d,
    top layer at depth j:      shift  V + τ w_t[j] d            R⁻¹u_t0 = τ d, u_b0 = −(1 − τ) d)

The interface registry is V + d = R⁻¹U, as for rigid blocks; τ = 0.5 for equal blocks by
action–reaction. The library is then L_hk(V, d): Fourier series over the V cell × Chebyshev
series over the d box [−d_max, d_max]² (d clamped to the box: flat outside), and the 4b model
reads V from the scan position, so it is position-dependent (DiskModel `index`). With all
w = 1 it reduces to rigid blocks, L(V, d) = L_rigid(V + d) up to a global translation — the
identity the tests pin it to. N = 1 per block has only w[0], so 1+1 is unchanged. The weights
scale the whole of d, including its mean (a block translation would not decay with depth; the
mean of d was ≈ 0.004 Å in the 6+6 runs).

Weights w: "exponential" w[j] = exp(−j / decay_layers) (a model one could use on experimental
data), or "groundtruth": measured from a 2c run's per-layer displacement fields (the validation
check: does the right depth profile at the true d bring the 6+6 residual down to the 1+1 level?).

Vertical geometry (`vertical.source`). "material" builds every
layer from the material values: W–W 6.48 Å, W–Se 1.67 Å (Se–Se across a layer 3.34 Å, across a
van der Waals gap 3.14 Å). The relaxed parallel 6+6 at 2° has W–W 6.620–6.625 Å inside the
blocks and 6.784 Å at the twisted interface, W–Se 1.643–1.644 Å (Se–Se across a layer 3.286 Å),
and Se–Se across a gap of 3.334–3.339 Å inside the blocks and 3.498 Å at the interface. "relaxed"
builds the library stack from the mean height of each atomic plane of a relaxed structure, by
default the one the 4a run scanned. The heights are means over the moiré: the variation of the
interface gap with registry (6.64–7.15 Å) stays outside the model.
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

LIBRARY_SCHEMA_VERSION = 2            # 2: optional depth axes (d_nodes_A); v1 files stay readable
STACK_VACUUM_A = 10.0                  # only places the layers along z; moire.assemble then
                                       # leaves VACUUM_A above and below, as in the 4a cells
DEPTH_PROFILES = ("none", "exponential", "groundtruth")
VERTICAL_SOURCES = ("material", "relaxed")


@dataclass
class DepthConfig:
    """How the reconstruction d fades with depth inside each block (module docstring)."""
    profile: str = "none"              # none → rigid blocks (the v1 library); exponential; groundtruth
    decay_layers: float = 1.4          # exponential: w[j] = exp(−j / decay_layers); 2c 6+6 parallel:
                                       # 1.41 at 1°, 0.77 at 2°, 0.57 at 3° (τ = 0.50 in all three)
    groundtruth: str = ""              # groundtruth: 2c run directory or groundtruth.npz of the same
                                       # N+N stack (θ need not match the 4a run, but should)
    top_share: float | None = 0.5      # τ, the top block's share of d; None → from the 2c maps
    d_max_A: float = 0.6               # d box half-width (|d| ≤ 0.37 Å for 6+6 at 2°; more at ≤ 1°)
    d_points: int = 7                  # Chebyshev nodes per d axis → entries = shifts² × d_points²


@dataclass
class VerticalConfig:
    """Where the heights of the library's atomic planes come from (module docstring)."""
    source: str = "material"           # material → the values of the material file at every layer;
                                       # relaxed → mean plane heights of a relaxed structure
    structure: str = ""                # relaxed: extxyz of the same N+N stack; "" → the structure
                                       # recorded by the 4a run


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
    specimen_tilt_mrad: float | None = None   # None → as in the 4a run (summary frame, 0 if absent);
                                       # a number builds a library at another tilt, e.g. 0 to fit a
                                       # tilted scan with an untilted model (tilt sensitivity)
    depth: DepthConfig = field(default_factory=DepthConfig)
    vertical: VerticalConfig = field(default_factory=VerticalConfig)


@dataclass
class BraggLibrary:
    hk: np.ndarray                     # (n, 2) int, bottom-lattice indices of each beam
    family: list[str]                  # "10" / "11" per beam
    g_structure: np.ndarray            # (n, 2) 1/Å, structure frame (unflipped)
    shifts_fractional: np.ndarray      # (s, s, 2) shift grid in lattice coordinates
    intensity: np.ndarray              # (n, s, s) beam intensity per shift (fraction of the incident
                                       # beam); with depth axes (n, s, s, m, m), last two over d_nodes_A
    a_A: float
    meta: dict[str, Any]               # source 4a run, structure info, flipped, energy, α, potential,
                                       # repeats, aperture tilts, schema version; with depth axes also
                                       # "depth": profile, weights_bottom/top (interface first), top_share
    d_nodes_A: np.ndarray | None = None   # (m,) Chebyshev nodes of each d axis (Å); None → rigid blocks

    @property
    def has_depth(self) -> bool:
        return self.d_nodes_A is not None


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
                  repeats: list[int], flipped: bool, vertical: "VerticalProfile | None" = None) -> "Atoms":
    """Untwisted N+N stack in an orthogonal (repeats[0]·a) × (repeats[1]·a√3) cell: the layers of
    `build_twisted_stack` at θ = 0 (shared `structures.twisted.stack_layers`), the top block moved
    in-plane by `shift_A` (structure frame), then turned over about x if `flipped` — through
    `moire.assemble` with a zero-thickness exit-side membrane, the 4a code path. `vertical`
    replaces the material plane heights (None → unchanged)."""
    shift = np.asarray(shift_A, float)
    return _library_stack(structure_info, a_A, lambda layer, block: shift if block == 1 else None,
                          repeats, flipped, vertical)


def depth_shifted_stack(structure_info: dict[str, Any], a_A: float, v_A: np.ndarray, d_A: np.ndarray,
                        weights: "DepthWeights", repeats: list[int], flipped: bool,
                        vertical: "VerticalProfile | None" = None) -> "Atoms":
    """Like `shifted_stack`, but each layer gets its own in-plane shift (module docstring):
    bottom layer at depth j → −(1 − τ) w_b[j] d, top layer at depth j → V + τ w_t[j] d (V, d in
    Å, library frame = structure frame of the untwisted stack). Depth j counts from the
    interface: bottom layer index n_bottom − 1 − j, top layer index n_bottom + j."""
    n_bottom, n_top = int(structure_info["n_bottom"]), int(structure_info["n_top"])
    if len(weights.bottom) != n_bottom or len(weights.top) != n_top:
        raise ValueError(f"weights for {len(weights.bottom)}+{len(weights.top)} layers, stack is {n_bottom}+{n_top}")
    v, d, tau = np.asarray(v_A, float), np.asarray(d_A, float), float(weights.top_share)

    def layer_shift(layer: int, block: int) -> np.ndarray:
        if block == 0:
            return -(1.0 - tau) * float(weights.bottom[n_bottom - 1 - layer]) * d
        return v + tau * float(weights.top[layer - n_bottom]) * d

    return _library_stack(structure_info, a_A, layer_shift, repeats, flipped, vertical)


def _library_stack(structure_info: dict[str, Any], a_A: float, layer_shift, repeats: list[int],
                   flipped: bool, vertical: "VerticalProfile | None" = None) -> "Atoms":
    """The untwisted stack of `shifted_stack`, each layer moved in-plane by layer_shift(layer
    index, block) (None → not moved) and to the heights of `vertical` (None → material values),
    wrapped, then assembled (turned over if `flipped`)."""
    from wse2_4dstem.materials import load_material
    from wse2_4dstem.sim import moire
    from wse2_4dstem.structures import BLOCK, LAYER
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
    if vertical is not None:                                               # before atoms.wrap():
        cell_height = apply_vertical_profile(layers, vertical, STACK_VACUUM_A)  # the cell must fit
    for layer in layers:
        shift = layer_shift(int(layer.arrays[LAYER][0]), int(layer.arrays[BLOCK][0]))
        if shift is not None:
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


@dataclass
class DepthWeights:
    """w per layer of each block, interface layer first (w[0] = 1), and τ."""
    bottom: np.ndarray                 # (n_bottom,)
    top: np.ndarray                    # (n_top,)
    top_share: float

    def to_dict(self) -> dict[str, Any]:
        return {"bottom": [float(v) for v in self.bottom], "top": [float(v) for v in self.top],
                "top_share": float(self.top_share)}


def depth_weights(depth: DepthConfig, structure_info: dict[str, Any]) -> tuple[DepthWeights, dict[str, Any]]:
    """The weights a library uses, and what to record about them: "none" → all 1 (rigid
    blocks); "exponential" → exp(−j / λ); "groundtruth" → `depth_weights_from_groundtruth` of
    `depth.groundtruth`, after checking that its N+N and interface match `structure_info`.
    τ from the config unless it is None (then from the 2c maps; "groundtruth" only)."""
    n_bottom, n_top = int(structure_info["n_bottom"]), int(structure_info["n_top"])
    record: dict[str, Any] = {"profile": depth.profile}
    if depth.profile not in DEPTH_PROFILES:
        raise ValueError(f"unknown depth profile {depth.profile!r} (use one of {DEPTH_PROFILES})")
    if depth.top_share is None and depth.profile != "groundtruth":
        raise ValueError("depth.top_share: null (from the 2c maps) needs profile 'groundtruth'")
    if depth.profile == "none":
        weights = DepthWeights(np.ones(n_bottom), np.ones(n_top), float(depth.top_share))
    elif depth.profile == "exponential":
        if not depth.decay_layers > 0:
            raise ValueError(f"depth.decay_layers must be > 0, got {depth.decay_layers}")
        record["decay_layers"] = float(depth.decay_layers)
        weights = DepthWeights(np.exp(-np.arange(n_bottom) / depth.decay_layers),
                               np.exp(-np.arange(n_top) / depth.decay_layers), float(depth.top_share))
    else:
        from wse2_4dstem.groundtruth.fields import load_maps

        if not depth.groundtruth:
            raise ValueError("depth profile 'groundtruth' needs depth.groundtruth (a 2c run or groundtruth.npz)")
        path = Path(depth.groundtruth)
        maps = load_maps(path / "groundtruth.npz" if path.is_dir() else path)
        info = maps.meta["structure_info"]
        same = (int(float(info["n_bottom"])) == n_bottom and int(float(info["n_top"])) == n_top
                and str(info.get("interface")) == str(structure_info.get("interface")))
        if not same:                                                       # 2c meta stores N as float
            raise ValueError(f"2c maps {path} are of another stack ({info.get('n_bottom')}+{info.get('n_top')} "
                             f"{info.get('interface')}; library {n_bottom}+{n_top} {structure_info.get('interface')})")
        weights, diagnostics = depth_weights_from_groundtruth(maps)
        if depth.top_share is not None:
            weights.top_share = float(depth.top_share)
        record.update({"groundtruth": str(depth.groundtruth),
                       "groundtruth_theta_deg": float(info["theta_actual"]), "diagnostics": diagnostics})
    record.update(weights.to_dict())
    return weights, record


def depth_weights_from_groundtruth(maps: Any, samples: int = 60) -> tuple[DepthWeights, dict[str, Any]]:
    """Measure the depth profile from a 2c run's per-layer in-plane displacement fields
    (`fields["displacement"]`: the reconstruction, the rigid twist is not in them), sampled on a
    uniform `samples`² grid of the periodic cell (the 2c grid covers the cell's bounding box and
    would count parts twice). Per block, with u_0 the interface layer's field (mean removed):
    w[j] = ⟨u_j · u_0⟩ / ⟨u_0 · u_0⟩ (least-squares projection on the interface pattern), and
    τ = ⟨R⁻¹u_t0 · d⟩ / ⟨d · d⟩ with d = R⁻¹u_t0 − u_b0. Diagnostics: per layer the fraction of
    its field the projection explains (1 → a pure scaling of the interface pattern, which the
    model assumes), the same for τ·d as a description of R⁻¹u_t0, and the rms of u_0 per block."""
    info = maps.meta["structure_info"]
    n_bottom, n_top = int(info["n_bottom"]), int(info["n_top"])
    theta = float(info["theta_actual"])
    steps = (np.arange(samples) + 0.5) / samples
    fractional = np.stack(np.meshgrid(steps, steps, indexing="ij"), axis=-1).reshape(-1, 2)
    points = fractional @ np.asarray(maps.meta["cell_xy_A"], float)

    def field(layer: int) -> np.ndarray:                                   # (P, 2), mean removed
        u = bi._mean_inplane_displacement(maps, [layer], points)
        return u - u.mean(axis=0)

    def profile(layers: list[int]) -> tuple[np.ndarray, list[float], np.ndarray]:
        fields = [field(layer) for layer in layers]                        # interface first
        reference = fields[0]
        norm = float(np.sum(reference * reference))
        if norm <= 0:
            raise ValueError("the interface layer has no in-plane reconstruction in the 2c maps")
        weights = np.array([float(np.sum(u * reference)) / norm for u in fields])
        explained = [float(1 - np.sum((u - w * reference) ** 2) / max(float(np.sum(u * u)), 1e-300))
                     for u, w in zip(fields, weights)]
        return weights, explained, reference

    w_bottom, explained_bottom, u_b0 = profile(list(range(n_bottom - 1, -1, -1)))
    w_top, explained_top, u_t0 = profile(list(range(n_bottom, n_bottom + n_top)))
    top_back = u_t0 @ bi.rotation(-theta).T                                # R⁻¹ u_t0 (rows)
    d = top_back - u_b0
    tau = float(np.sum(top_back * d) / np.sum(d * d))
    explained_tau = float(1 - np.sum((top_back - tau * d) ** 2) / np.sum(top_back * top_back))
    diagnostics = {"explained_bottom": explained_bottom, "explained_top": explained_top,
                   "explained_top_share": explained_tau,
                   "interface_rms_A": {"bottom": float(np.sqrt(np.mean(np.sum(u_b0 ** 2, axis=1)))),
                                       "top": float(np.sqrt(np.mean(np.sum(u_t0 ** 2, axis=1))))},
                   "samples": int(samples)}
    return DepthWeights(w_bottom, w_top, tau), diagnostics


def depth_nodes(d_max_A: float, points: int) -> np.ndarray:
    """(points,) Chebyshev nodes of the first kind on [−d_max, d_max] (Å), ascending."""
    if points < 2 or not d_max_A > 0:
        raise ValueError(f"need d_points ≥ 2 and d_max_A > 0, got {points}, {d_max_A}")
    return np.sort(d_max_A * np.cos(np.pi * (np.arange(points) + 0.5) / points))


@dataclass
class VerticalProfile:
    """Mean heights of the atomic planes of an N+N stack, bottom layer first (Å)."""
    gaps_A: np.ndarray                 # (L − 1,) metal plane of layer i + 1 minus metal plane of i
    below_A: np.ndarray                # (L,) metal plane minus the chalcogen plane below it
    above_A: np.ndarray                # (L,) chalcogen plane above the metal minus the metal plane

    def to_dict(self) -> dict[str, list[float]]:
        return {"gaps_A": [float(v) for v in self.gaps_A], "below_A": [float(v) for v in self.below_A],
                "above_A": [float(v) for v in self.above_A]}


def vertical_profile(cfg: VerticalConfig, source: dict[str, Any]) -> tuple[VerticalProfile | None, dict[str, Any]]:
    """The heights a library uses, and what to record about them. "material" → (None, record):
    the stack builder's own values, so existing libraries stay reproducible. "relaxed" → read
    `cfg.structure` (or `source["structure"]`, the 4a run's input), check its N+N, interface
    and material against `source["info"]`, and return `vertical_profile_from_atoms`."""
    if cfg.source not in VERTICAL_SOURCES:
        raise ValueError(f"unknown vertical source {cfg.source!r} (use one of {VERTICAL_SOURCES})")
    if cfg.source == "material":
        return None, {"source": "material"}

    from wse2_4dstem.structures.io import read_structure

    path = cfg.structure or str(source.get("structure", ""))
    if not path:
        raise ValueError("vertical source 'relaxed' needs vertical.structure (the 4a run records no structure)")
    if not Path(path).is_file():
        raise FileNotFoundError(f"relaxed structure {path} not found; set vertical.structure to its "
                                f"location on this machine")
    atoms = read_structure(path)
    info = source["info"]
    problems = [f"{key}: structure {atoms.info.get(key)}, library {info.get(key)}"
                for key in ("n_bottom", "n_top") if int(atoms.info[key]) != int(info[key])]
    problems += [f"{key}: structure {atoms.info.get(key)}, library {info.get(key)}"
                 for key in ("interface", "material") if str(atoms.info[key]) != str(info.get(key, atoms.info[key]))]
    if problems:
        raise ValueError(f"{path} is another stack: " + "; ".join(problems))
    profile = vertical_profile_from_atoms(atoms)
    return profile, {"source": "relaxed", "structure": str(path), "theta_deg": float(atoms.info["theta_actual"]),
                     **profile.to_dict()}


def vertical_profile_from_atoms(atoms: "Atoms") -> VerticalProfile:
    """Mean z of each plane, from the `layer` and `sublayer` tags (no 2c map needed: 2c stores the
    metal planes only). Layer 0 must be the lowest. Raises if a layer lacks one of its three
    planes or the planes are not in order along z (e.g. a structure wrapped across the cell)."""
    from wse2_4dstem.structures import LAYER, SUBLAYER, SUBLAYER_METAL, SUBLAYER_X_BOTTOM, SUBLAYER_X_TOP

    tags, sublayers, z = np.asarray(atoms.arrays[LAYER]), np.asarray(atoms.arrays[SUBLAYER]), atoms.get_positions()[:, 2]
    indices = np.unique(tags)
    if not np.array_equal(indices, np.arange(len(indices))):
        raise ValueError(f"layer tags {indices.tolist()} are not 0..L−1")

    def plane(sublayer: int) -> np.ndarray:
        heights = []
        for layer in indices:
            mask = (tags == layer) & (sublayers == sublayer)
            if not mask.any():
                raise ValueError(f"layer {layer} has no atoms in sublayer {sublayer}")
            heights.append(float(z[mask].mean()))
        return np.array(heights)

    low, metal, high = plane(SUBLAYER_X_BOTTOM), plane(SUBLAYER_METAL), plane(SUBLAYER_X_TOP)
    profile = VerticalProfile(np.diff(metal), metal - low, high - metal)
    if min(profile.below_A.min(), profile.above_A.min()) <= 0 or (len(metal) > 1 and np.any(low[1:] <= high[:-1])):
        raise ValueError("the atomic planes are not in order along z (is the structure wrapped or turned over?)")
    return profile


def apply_vertical_profile(layers: list["Atoms"], profile: VerticalProfile, vacuum_A: float) -> float:
    """Move the planes of `stack_layers`' per-layer Atoms along z, in place, and return the cell
    height. The lowest chalcogen plane stays at vacuum_A / 2; metal plane i + 1 sits gaps_A[i]
    above metal plane i; each chalcogen plane follows from below_A / above_A. In-plane positions
    do not change. Raises if the profile's layer count differs from `layers`."""
    from wse2_4dstem.structures import LAYER, SUBLAYER, SUBLAYER_METAL, SUBLAYER_X_BOTTOM, SUBLAYER_X_TOP

    n_layers = len(layers)
    if (len(profile.gaps_A), len(profile.below_A), len(profile.above_A)) != (n_layers - 1, n_layers, n_layers):
        raise ValueError(f"height profile for {len(profile.below_A)} layers, stack has {n_layers}")
    below, above = np.asarray(profile.below_A, float), np.asarray(profile.above_A, float)
    metal = vacuum_A / 2 + below[0] + np.concatenate([[0.0], np.cumsum(np.asarray(profile.gaps_A, float))])
    for layer in layers:
        index = int(layer.arrays[LAYER][0])
        sublayers = np.asarray(layer.arrays[SUBLAYER])
        positions = layer.get_positions()
        positions[sublayers == SUBLAYER_X_BOTTOM, 2] = metal[index] - below[index]
        positions[sublayers == SUBLAYER_METAL, 2] = metal[index]
        positions[sublayers == SUBLAYER_X_TOP, 2] = metal[index] + above[index]
        layer.set_positions(positions)
    return float(metal[-1] + above[-1] + vacuum_A / 2)


def _same_heights(first: dict[str, Any] | None, second: dict[str, Any] | None) -> bool:
    """Whether two `meta["vertical"]` records (None → material heights) describe the same planes."""
    if first is None or second is None:
        return first is None and second is None
    return all(len(first[key]) == len(second[key]) and np.allclose(first[key], second[key], rtol=0.0, atol=1e-9)
               for key in ("gaps_A", "below_A", "above_A"))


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
    return {"info": info, "structure": str(config.get("structure", "")),
            "frame": dict(summary["frame"]), "energy_eV": float(config["energy_eV"]),
            "semiangle_mrad": float(config["probe"]["semiangle_mrad"]), "potential": potential,
            "a_A": bi.lattice_constant(info), "flipped": bool(summary["frame"].get("flipped_about_x")),
            "specimen_tilt_mrad": float(summary["frame"].get("specimen_tilt_mrad", 0.0))}


def specimen_tilt_of(cfg: BraggLibraryConfig, source: dict[str, Any]) -> float:
    """The library's specimen tilt (mrad): the config's if set, else its 4a run's."""
    return float(source["specimen_tilt_mrad"] if cfg.specimen_tilt_mrad is None else cfg.specimen_tilt_mrad)


def tilt_library_stack(stack: "Atoms", tilt_mrad: float, frame: dict[str, Any]) -> "Atoms":
    """The library stack sheared as 4a sheared the scanned cell: a tilt about the 4a frame's x
    axis, pivot at the twisted interface (`sim.moire.interface_height`). The library stack lives
    in the structure frame (turned over like the scan, but not rotated by
    ``frame["frame_rotation_deg"]``), so the shear direction — 4a's y — must be rotated into it
    first; `sim.diffraction.shear_atoms` only shears along y. Zero tilt returns `stack`."""
    if tilt_mrad == 0.0:
        return stack
    from wse2_4dstem.sim.diffraction import shear_atoms_along
    from wse2_4dstem.sim.moire import interface_height

    direction = library_shear_direction(frame)
    return shear_atoms_along(stack, math.degrees(float(tilt_mrad) * 1e-3), direction, interface_height(stack))


def library_shear_direction(frame: dict[str, Any]) -> np.ndarray:
    """4a's +y in the coordinates of the library stack: structure frame (`bi.to_structure` of a
    vector), then mirrored in y if the stack was turned over, as `_library_stack` turns it."""
    direction = bi.to_structure(np.array([0.0, 1.0]), frame)
    if frame.get("flipped_about_x"):
        direction[1] = -direction[1]
    return direction


def estimate_cost(cfg: BraggLibraryConfig) -> dict[str, Any]:
    """What --dry-run prints: atoms per entry, cell, potential gpts, slices, number of entries
    (shifts² × d_points² with a depth profile, × tilts × frozen phonons), the library size, and
    the depth weights. 6+6 at 12² × 7² ≈ 7000 entries ≈ 1 h on an A100 (0.5 s per entry with 2
    frozen phonons, measured 2026-11-22)."""
    from wse2_4dstem.sim.potential import atomic_plane_slices

    source = _read_source(cfg)
    vertical, _ = vertical_profile(cfg.vertical, source)
    stack = tilt_library_stack(shifted_stack(source["info"], source["a_A"], np.zeros(2), cfg.repeats,
                                             source["flipped"], vertical),
                               specimen_tilt_of(cfg, source), source["frame"])
    potential = source["potential"]
    cell = np.diag(np.asarray(stack.cell))
    if potential.slicing == "atomic_planes":
        n_slices = len(atomic_plane_slices(stack))
    else:
        n_slices = int(math.ceil(float(cell[2]) / float(potential.slicing)))
    tilts = aperture_tilts(source["semiangle_mrad"], cfg.aperture_samples)
    n_beams = sum(6 for _ in cfg.families)
    entries = cfg.shifts ** 2
    cost: dict[str, Any] = {}
    if vertical is not None:
        cost["metal_gaps_A"] = [round(float(v), 3) for v in vertical.gaps_A]
    if cfg.depth.profile != "none":
        weights, _ = depth_weights(cfg.depth, source["info"])
        depth_nodes(cfg.depth.d_max_A, cfg.depth.d_points)                  # validates
        entries *= cfg.depth.d_points ** 2
        cost["depth"] = {key: [round(v, 3) for v in value] if isinstance(value, list) else round(value, 3)
                         for key, value in weights.to_dict().items()}
    return {"atoms_per_entry": len(stack), "cell_A": [round(float(v), 2) for v in cell],
            "potential_gpts": [int(math.ceil(v / potential.sampling_A)) for v in cell[:2]],
            "n_slices": n_slices, "entries": entries, "tilts": len(tilts),
            "frozen_phonons": int(potential.n_frozen_phonons),
            "multislice_runs": entries * len(tilts) * int(potential.n_frozen_phonons),
            "library_kB": round(n_beams * entries * 8 / 1e3, 1), **cost}


def build_library(cfg: BraggLibraryConfig, run: "Run") -> BraggLibrary:
    """Read the 4a run, loop over the shift grid with `shifted_stack` + `simulate_entry`, and
    write ``library.npz`` after every row of shifts, so an interrupted build resumes (driver
    --resume) from the first missing row. With a depth profile, each V entry is an m × m block
    over the d nodes (`depth_shifted_stack`), intensity (n, s, s, m, m), and meta["depth"]
    records the profile, weights, τ and (for "groundtruth") the 2c source and diagnostics."""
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
    specimen_tilt = specimen_tilt_of(cfg, source)
    if specimen_tilt != 0.0:                     # untilted libraries keep their meta as before
        meta["specimen_tilt_mrad"] = specimen_tilt
    frame = source["frame"]
    vertical, vertical_record = vertical_profile(cfg.vertical, source)
    if vertical is not None:                     # a material-height library keeps its meta as before
        meta["vertical"] = vertical_record
    nodes = None
    shape: tuple[int, ...] = (len(hk), cfg.shifts, cfg.shifts)
    if cfg.depth.profile != "none":
        weights, meta["depth"] = depth_weights(cfg.depth, info)
        nodes = depth_nodes(cfg.depth.d_max_A, cfg.depth.d_points)
        meta["depth"].update({"d_max_A": float(cfg.depth.d_max_A), "d_points": int(cfg.depth.d_points)})
        shape += (len(nodes), len(nodes))

    path = run.path("library.npz")
    intensity = np.full(shape, np.nan)
    if path.exists():
        previous = load_library(path)
        same_nodes = (previous.d_nodes_A is None and nodes is None) or (
            previous.d_nodes_A is not None and nodes is not None and np.allclose(previous.d_nodes_A, nodes))
        if previous.intensity.shape != intensity.shape or not np.array_equal(previous.hk, hk) or not same_nodes:
            raise ValueError(f"{path} was built with other shifts, beams or d nodes; start a new run")
        if previous.meta.get("depth", {}).get("profile", "none") != cfg.depth.profile:
            raise ValueError(f"{path} was built with another depth profile; start a new run")
        if not _same_heights(previous.meta.get("vertical"), meta.get("vertical")):
            raise ValueError(f"{path} was built with other plane heights; start a new run")
        if float(previous.meta.get("specimen_tilt_mrad", 0.0)) != specimen_tilt:
            raise ValueError(f"{path} was built at another specimen tilt; start a new run")
        intensity = previous.intensity
    basis = lattice_vectors(a)
    library = BraggLibrary(hk=hk, family=family, g_structure=g, shifts_fractional=grid,
                           intensity=intensity, a_A=a, meta=meta, d_nodes_A=nodes)
    for row in range(cfg.shifts):
        if np.isfinite(intensity[:, row]).all():
            continue
        started = time.perf_counter()
        for column in range(cfg.shifts):
            v = grid[row, column] @ basis
            if nodes is None:
                stack = tilt_library_stack(shifted_stack(info, a, v, cfg.repeats, flipped, vertical),
                                           specimen_tilt, frame)
                intensity[:, row, column] = simulate_entry(stack, material, source["potential"],
                                                           source["energy_eV"], spots, tilts)
                continue
            for p, d_x in enumerate(nodes):
                for q, d_y in enumerate(nodes):
                    stack = tilt_library_stack(depth_shifted_stack(info, a, v, np.array([d_x, d_y]), weights,
                                                                   cfg.repeats, flipped, vertical),
                                               specimen_tilt, frame)
                    intensity[:, row, column, p, q] = simulate_entry(stack, material, source["potential"],
                                                                     source["energy_eV"], spots, tilts)
        save_library(library, path)
        print(f"[4c] row {row + 1}/{cfg.shifts} ({time.perf_counter() - started:.0f} s)", flush=True)
    return library


def save_library(library: BraggLibrary, path: str | Path) -> Path:
    """``library.npz``: see docs/data_contracts.md §5."""
    path = Path(path).with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = {} if library.d_nodes_A is None else {"d_nodes_A": np.asarray(library.d_nodes_A, float)}
    np.savez_compressed(path, hk=library.hk, family=np.asarray(library.family),
                        g_structure=library.g_structure, shifts_fractional=library.shifts_fractional,
                        intensity=library.intensity, a_A=library.a_A,
                        meta=json.dumps(library.meta, default=float), **extra)
    return path


def load_library(path: str | Path) -> BraggLibrary:
    """A library from ``library.npz`` or its run directory (schema 1 or 2; `d_nodes_A` only
    in a library with depth axes)."""
    path = Path(path)
    if path.is_dir():
        path = path / "library.npz"
    data = np.load(path.with_suffix(".npz"), allow_pickle=False)
    library = BraggLibrary(hk=data["hk"].astype(int), family=[str(v) for v in data["family"]],
                           g_structure=data["g_structure"], shifts_fractional=data["shifts_fractional"],
                           intensity=data["intensity"], a_A=float(data["a_A"]),
                           meta=json.loads(str(data["meta"])),
                           d_nodes_A=data["d_nodes_A"] if "d_nodes_A" in data.files else None)
    expected = 5 if library.has_depth else 3
    if library.intensity.ndim != expected:
        raise ValueError(f"{path}: intensity has {library.intensity.ndim} axes, expected {expected}")
    return library


def check_matches(library: BraggLibrary, scan: "bi.ScanData") -> None:
    """Raise unless `library` was built for this 4a scan's stack: N+N, interface, lattice
    constant, flip, energy (and α if the aperture was sampled); and is complete. Warn if a
    depth profile measured from 2c comes from a relaxation at another θ."""
    import warnings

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
    library_tilt = float(library.meta.get("specimen_tilt_mrad", 0.0))   # only a warning: fitting a
    scan_tilt = float(scan.frame.get("specimen_tilt_mrad", 0.0))       # tilted scan with an untilted
    if library_tilt != scan_tilt:                                      # library is the sensitivity test
        warnings.warn(f"library built at specimen tilt {library_tilt} mrad, scan at {scan_tilt} mrad",
                      stacklevel=2)
    if problems:
        raise ValueError("library does not match this scan: " + "; ".join(problems))
    theta_scan = scan.structure_info.get("theta_actual")
    for what, theta in (("depth profile was", library.meta.get("depth", {}).get("groundtruth_theta_deg")),
                        ("plane heights were", library.meta.get("vertical", {}).get("theta_deg"))):
        if theta is not None and theta_scan is not None and abs(float(theta) - float(theta_scan)) > 1e-3:
            warnings.warn(f"the library's {what} measured at θ = {theta:.3f}°, the scan "
                          f"is at {float(theta_scan):.3f}°", stacklevel=2)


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

    def columns(self, u: np.ndarray, index: np.ndarray | None = None) -> np.ndarray:
        values = self.values(u)
        return np.stack([np.ones_like(values), values], axis=-1)

    def derivatives(self, u: np.ndarray, index: np.ndarray | None = None) -> np.ndarray:
        gradients = self.gradients(u)
        return np.stack([np.zeros_like(gradients), gradients], axis=-2)


class DepthLibraryModel(bi.DiskModel):
    """Columns [1, L_hk(V(r), d)] for a library with depth axes, with U (structure frame) the fit
    variable as for `LibraryModel`, so 4b's fit, smoothing and comparison are unchanged:
    V = R⁻¹ U_rigid(r) at each scan position (fixed, from `u_rigid` at construction) and
    d = R⁻¹ U − V. The model therefore depends on the position: `columns`/`derivatives` take
    the scan-position `index` of the columns of `u` (None → all, in order).

    L_hk(V, d) = Re Σ_m Σ_pq c_mpq exp(2πi m·f(V)) T_p(d_x / d_max) T_q(d_y / d_max): the 2D
    Fourier series of `LibraryModel` over V times a tensor Chebyshev series over the d box
    (coefficients from the values at the Chebyshev nodes, exact there). V is fixed per position,
    so the Fourier sum is done once at construction: G_npq(r) = Re Σ_m c_mpq exp(2πi m·f(V(r))).
    ∂L/∂U = ∂L/∂d · R⁻¹ (V does not depend on U). Outside the box d is clamped to it (flat, zero
    gradient across the edge), so the fit cannot exploit the series' extrapolation."""

    param_names = ("A", "s")
    shift_invariant = False

    def __init__(self, library: BraggLibrary, hk: np.ndarray, theta_deg: float, u_rigid: np.ndarray):
        from numpy.polynomial import chebyshev

        from wse2_4dstem.structures.layers import lattice_vectors

        if not library.has_depth:
            raise ValueError("this library has no depth axes: use LibraryModel")
        hk = np.asarray(hk, int)
        index = []
        for row in hk:
            match = np.flatnonzero((library.hk == row).all(axis=1))
            if not len(match):
                raise ValueError(f"the library has no beam hk = {tuple(row)} (beams: {library.hk.tolist()})")
            index.append(int(match[0]))
        values = np.asarray(library.intensity, float)[index]                  # (n, s, s, m, m)
        if not np.isfinite(values).all():
            raise ValueError("the library is incomplete")
        n, shifts, m = values.shape[0], values.shape[1], values.shape[3]
        nodes = np.asarray(library.d_nodes_A, float)
        self.d_max_A = float(library.meta.get("depth", {}).get("d_max_A", np.max(np.abs(nodes)) /
                                                               math.cos(math.pi / (2 * m))))
        # Chebyshev coefficients over the two d axes: values at nodes = T · c  →  c = T⁻¹ · values
        inverse = np.linalg.inv(chebyshev.chebvander(nodes / self.d_max_A, m - 1))       # (m, m)
        fourier = np.fft.fft2(values, axes=(1, 2)) / shifts ** 2                       # (n, s, s, m, m)
        coefficients = np.einsum("pk,ql,nijkl->nijpq", inverse, inverse, fourier)
        frequencies = np.rint(np.fft.fftfreq(shifts, d=1.0 / shifts)).astype(int)
        first, second = np.meshgrid(frequencies, frequencies, indexing="ij")
        modes = np.stack([first.ravel(), second.ravel()], axis=1).astype(float)        # (K, 2)

        basis = lattice_vectors(library.a_A)
        self._rotate_back = bi.rotation(-theta_deg)                                     # R⁻¹
        u_rigid = np.asarray(u_rigid, float).reshape(2, -1)
        self._v = u_rigid.T @ self._rotate_back.T                                       # (P, 2) V = R⁻¹U_rigid
        exponentials = np.exp(2j * np.pi * (self._v @ np.linalg.inv(basis)) @ modes.T)  # (P, K)
        flat = coefficients.reshape(n, shifts * shifts, m * m)                         # (n, K, m²)
        self._g = np.real(np.einsum("pk,nkq->npq", exponentials, flat)).reshape(n, -1, m, m)
        self._degree = m - 1
        # derivative of the Chebyshev basis: dT_p/dx = Σ_k T_k(x) D[k, p]
        self._derivative = np.zeros((m, m))
        for p in range(m):
            unit = np.zeros(m)
            unit[p] = 1.0
            der = chebyshev.chebder(unit)
            self._derivative[:len(der), p] = der
        self.lattice_basis = basis @ bi.rotation(theta_deg).T                          # top lattice
        self.max_step_A = 0.1 * math.sqrt(3.0) * library.a_A / 4.0

    def _positions(self, u: np.ndarray, index: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        u = np.asarray(u, float)
        index = np.arange(self._v.shape[0]) if index is None else np.asarray(index, int)
        if u.shape[1] != len(index):
            raise ValueError(f"{u.shape[1]} values of U for {len(index)} positions")
        return u, index

    def _d(self, u: np.ndarray, index: np.ndarray) -> np.ndarray:
        """(P, 2) d = R⁻¹U − V in units of d_max (unclamped)."""
        return (u.T @ self._rotate_back.T - self._v[index]) / self.d_max_A

    def _bases(self, scaled: np.ndarray):
        from numpy.polynomial import chebyshev

        clamped = np.clip(scaled, -1.0, 1.0)
        tx = chebyshev.chebvander(clamped[:, 0], self._degree)                        # (P, m)
        ty = chebyshev.chebvander(clamped[:, 1], self._degree)
        inside = np.abs(scaled) <= 1.0                                                 # (P, 2)
        return tx, ty, tx @ self._derivative * inside[:, :1], ty @ self._derivative * inside[:, 1:]

    def values(self, u: np.ndarray, index: np.ndarray | None = None) -> np.ndarray:
        """(n, P) L_hk(V, d) for U (2, P), Å, structure frame, at scan positions `index`."""
        u, index = self._positions(u, index)
        tx, ty, _, _ = self._bases(self._d(u, index))
        return np.einsum("npab,pa,pb->np", self._g[:, index], tx, ty)

    def gradients(self, u: np.ndarray, index: np.ndarray | None = None) -> np.ndarray:
        """(n, P, 2) ∂L_hk/∂U."""
        u, index = self._positions(u, index)
        tx, ty, dtx, dty = self._bases(self._d(u, index))
        g = self._g[:, index]
        by_d = np.stack([np.einsum("npab,pa,pb->np", g, dtx, ty),
                         np.einsum("npab,pa,pb->np", g, tx, dty)], axis=-1) / self.d_max_A
        return by_d @ self._rotate_back                                                # ∂d_k/∂U_l = R⁻¹[k, l]

    def outside_box(self, u: np.ndarray, index: np.ndarray | None = None) -> np.ndarray:
        """(P,) True where d leaves [−d_max, d_max]²."""
        u, index = self._positions(u, index)
        return np.any(np.abs(self._d(u, index)) > 1.0, axis=1)

    def columns(self, u: np.ndarray, index: np.ndarray | None = None) -> np.ndarray:
        values = self.values(u, index)
        return np.stack([np.ones_like(values), values], axis=-1)

    def derivatives(self, u: np.ndarray, index: np.ndarray | None = None) -> np.ndarray:
        gradients = self.gradients(u, index)
        return np.stack([np.zeros_like(gradients), gradients], axis=-2)
