"""Task 4b — Bragg interferometry: the local interlayer displacement at the twisted interface
from the intensities of the overlapping Bragg disks of the two blocks.

In a small-angle twisted stack the bottom and top blocks give two sets of Bragg disks, g_b and
g_t = R(θ)·g_b, split by about θ·|g|; for α above half that splitting they overlap. For a probe
at r, the bottom block's disk carries the phase −2π g_b·u_b(r) and the top block's −2π g_t·u_t(r)
(u = relaxation displacement of each block), and the probe position adds 2π(g_b − g_t)·r. The
intensity in the overlap therefore depends on the single phase

    2π g_t·U(r),    U(r) = (R − 1) r + u_t(r) − R u_b(r)

exactly (g_b·r − g_t·r = g_t·(R − 1) r and g_b·u_b = g_t·R u_b). U is the local registry of
the top block relative to the bottom one; for small θ, U ≈ θ ẑ×r + u_t − u_b. The model fitted
per disk is the first Fourier harmonic of the intensity in U:

    I_g(r) = A_g + B_g cos(2π g_t·U(r)) + C_g sin(2π g_t·U(r))        (model "harmonic1")

For a centrosymmetric bilayer C_g = 0, the cos²(π g·u) form of Bragg interferometry for twisted
bilayer graphene (Kazmierczak et al., Nat. Mater. 2021 — from memory, verify); WSe₂ layers are
not centrosymmetric and the 6+6 stacks are thick, so A, B, C are free per disk by default
(model "cos2" fixes C = 0).

Pipeline (`run_analysis`):
  1. `load_scan` — 4a patterns, scan positions from the zarr scan axes, frame info, α.
  2. `bragg_disks` — bottom/top disk centres from the lattice constant and θ, mapped into the
     4a pattern frame (rotation, mirror for a membrane on the exit side).
  3. `disk_masks` + `integrate_disks` — I_g per position over the overlap (or union) of each
     pair; `background_masks` gives equal regions between the spots (diffuse scattering, e.g.
     the membrane), always used as a diagnostic and subtracted if configured.
  4. `fit_displacement` — alternate (a) a per-disk linear fit of A, B, C given U and (b) a
     per-position Gauss–Newton fit of U given A, B, C, starting from the rigid twist.
  5. `groundtruth_displacements` + `align_to_reference` + `compare` — U from the 2c
     displacement fields (two references: the two layers at the twisted interface, and each
     block's mean, since every layer of a block contributes to its disks) and error statistics.

Gauge: with free B_g, C_g a constant shift U → U + U₀ and the sign U → −U only rotate
(B_g, C_g), so the fit fixes U up to a global shift, a global sign and top-lattice vectors (which
change no g_t·U by more than an integer). `align_to_reference` fits those away before comparing;
for measured data the rigid-twist start fixes the sign and the AA sites fix the shift.

Free origin (`origin.mode: search`, depth libraries only). A depth library fixes the rigid
registry V = R⁻¹U_rigid(r) of the blocks and fits only the reconstruction d. So d has to
absorb an unknown origin of the scan (measured data) or much of the effect of an unknown
specimen tilt: for 6+6 at 200 kV without SiNx, the aligned error/reconstruction was 0.26
untilted and 0.56 at 2 mrad tilt with the untilted library (2026-11-29; 0.28 with a free
origin). `search_origin` adds one constant U₀ to the rigid registry, U_rigid(r) + U₀, and
picks it by the fit residual alone. U₀ moves whole blocks while
d fades with depth, so the two can be told apart only if some layer's weight differs from 1
(never in 1+1).

What U₀ means (stored 6+6 scans at 2° and 200 kV, untilted library, 2026-11-29). A moved origin
goes almost entirely into U₀ (two SiNx scans, 1e4 e at α = 1 and 1e3 e at α = 2 mrad: the mean of
d was 0.02–0.03 Å). A wrong tilt (α = 2 mrad, noise-free) also changes U₀, by ~0.05–0.06 Å per
mrad, but the mean of d cancels most of that, so the mean registry at the interface,
U = U_rigid + U₀ + d, stays near 2c: 0.02–0.04 Å off at 2 and 5 mrad (0.02 Å untilted) and
0.08 Å at 10 mrad. The likely reason: a shear moves the block centres by 39.7 Å·tilt but the
interface layers by only 6.78 Å·tilt (U₀ is 1.2–1.5 times the former, unexplained). So:
  - the absolute error tests the interface registry. The aligned error (constant shift
    removed) tests the reconstruction map;
  - with a wrong tilt, d = U − U_rigid − U₀ is the reconstruction plus a false constant. Remove
    its mean before reading it as reconstruction;
  - a mean of d clearly above the untilted level (0.02–0.03 Å) may be a sign of tilt. This is
    uncalibrated, and the depth profile came from the same relaxation (best case).

Frames: g, scan positions and the fitted U live in the 4a frame; `to_structure` (the same linear
map as `moire.to_structure_frame`: mirror y if flipped, then rotate) takes points and vectors to
the structure frame of the 2c maps, `to_scan_frame` back.
"""
from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    from wse2_4dstem.groundtruth.fields import GroundTruthMaps
    from wse2_4dstem.runs import Run

BRAGG_SCHEMA_VERSION = 1
FAMILIES = {"10": 1.0, "11": float(np.sqrt(3.0))}     # |g| in units of |g10| = 2/(√3 a)
MODELS = ("harmonic1", "cos2", "library")
REGIONS = ("overlap", "union")
BACKGROUNDS = ("none", "between_spots")


@dataclass
class NoiseConfig:
    """Shot noise added to the disk integrals before the fit (experiment design: which dose).
    Integrating Poisson pixels gives a Poisson sum, so drawing the noise on each integral is
    exact and needs no noisy patterns. Off by default: simulations are noise-free."""
    dose_e: float | None = None        # electrons per probe position; None → no noise
    seed: int = 0


ORIGIN_MODES = ("fixed", "search")
ORIGIN_MIN_FADE = 0.05                 # some depth weight must differ from 1 by more than this
                                       # for U₀ to be separable from the mean of d (PROVISIONAL)
ORIGIN_AMBIGUOUS = 0.8                 # warn if `runner_up_ratio` is above this (PROVISIONAL;
                                       # ≤ 0.46 in six searches on stored 6+6 scans,
                                       # 0.57–0.61 in the abTEM 2+2 test case)


@dataclass
class OriginConfig:
    """Constant offset U₀ of the rigid registry (depth libraries only; `search_origin`)."""
    mode: str = "fixed"                # "fixed": U₀ = 0, the absolute rigid twist (simulations) |
                                       # "search": the U₀ with the lowest fit residual
    coarse_step_A: float = 0.4         # largest step along each lattice vector of the whole-cell
                                       # scan: must find every minimum, not rank them
    n_starts: int = 4                  # lowest minima of that scan that get a full fit. The
                                       # lowest one alone can be wrong (`search_origin`)
    refine_step_A: float = 0.1         # first step of the refinement with full fits
    tolerance_A: float = 0.01          # the refinement halves its step until it is below this


@dataclass
class BraggInterferometryConfig:
    """Config for scripts/04b_bragg_interferometry.py."""
    run: str = ""                      # 4a run directory (patterns.zarr, summary.json, run.json)
    groundtruth: str = ""              # 2c groundtruth.npz of the same structure; "" → no comparison
    families: list[str] = field(default_factory=lambda: ["10", "11"])
    region: str = "overlap"            # "overlap" (lens of the two disks) | "union"
    background: str = "none"           # "none" | "between_spots" (subtract equal regions at the
                                       # same |g|, rotated 30°: membrane / diffuse scattering)
    model: str = "harmonic1"           # "harmonic1" (A + B cos + C sin) | "cos2" (C = 0) |
                                       # "library" (A + s·L_hk(R⁻¹U), task 4c; needs `library`)
    library: str = ""                  # 4c run directory or library.npz for model "library"
    n_iterations: int = 30             # alternating fit: (A, B, C) given U ↔ U given (A, B, C)
    tolerance_A: float = 1e-3          # stop when the rms change of U per iteration is below this
    seed_offsets: int = 4              # model cos2 only (its fit is not shift-invariant): this
                                       # many global offsets of the start per lattice direction
    smoothness: float = 0.3            # penalty weight towards the neighbour mean, in units of the
                                       # misfit's mean curvature; 0 → each position independent
                                       # (cos2 needs ~0.3 to stay on one ±U branch; 2026-11-21 scan)
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    origin: OriginConfig = field(default_factory=OriginConfig)


@dataclass
class ScanData:
    patterns: np.ndarray               # (nx, ny, nkx, nky) float32
    kx: np.ndarray                     # (nkx,) 1/Å, 4a frame
    ky: np.ndarray                     # (nky,)
    x: np.ndarray                      # (nx,) scan positions, Å, 4a frame
    y: np.ndarray                      # (ny,)
    semiangle_mrad: float
    wavelength_A: float
    frame: dict[str, Any]              # 4a summary "frame": frame_rotation_deg, flipped_about_x, ...
    structure_info: dict[str, Any]     # 4a summary "structure_info" (theta_actual, moire_period_A, ...)
    structure: str                     # path of the relaxed structure the 4a run used


@dataclass
class DiskSet:
    family: list[str]                  # "10" / "11" per disk
    g_bottom: np.ndarray               # (n, 2) 1/Å, 4a frame
    g_top: np.ndarray                  # (n, 2) 1/Å, 4a frame — the g of the model's phase 2π g_t·U
    g_structure: np.ndarray            # (n, 2) bottom-block g in the structure frame


@dataclass
class FitResult:
    u: np.ndarray                      # (2, nx, ny) Å, 4a frame
    params: np.ndarray                 # (n_disks, 3) A, B, C (intensities normalised per disk)
    residual: np.ndarray               # (nx, ny) rms model − data over disks, relative to <I>
    history: list[float]               # rms change of U per iteration


@dataclass
class OriginResult:
    origin_A: np.ndarray               # (2,) U₀, structure frame, reduced to the cell around 0
    fit: FitResult                     # the fit at U₀ (its u includes U₀)
    model: DiskModel                   # the model at U₀ (V = R⁻¹(U_rigid + U₀))
    residual_rms: float                # residual of `fit`
    residual_rms_fixed: float          # residual of the ordinary fit at U₀ = 0
    runner_up_ratio: float             # full fits at the starts: lowest / second-lowest residual
                                       # (near 1 = ambiguous; 0 if there is only one start)
    coarse: np.ndarray                 # (m, 3) U₀x, U₀y, residual of the coarse scan
    fits: np.ndarray                   # (k, 3) the same for every full fit, in the order run


# --- frames and lattices -----------------------------------------------------------------------

def rotation(theta_deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(theta_deg)), math.sin(math.radians(theta_deg))
    return np.array([[c, -s], [s, c]])


def to_structure(vectors: np.ndarray, frame: dict[str, Any]) -> np.ndarray:
    """4a frame → structure frame for points or vectors with the last axis of length 2."""
    vectors = np.array(vectors, dtype=float)
    if frame.get("flipped_about_x"):
        vectors[..., 1] = -vectors[..., 1]
    return vectors @ rotation(float(frame["frame_rotation_deg"])).T


def to_scan_frame(vectors: np.ndarray, frame: dict[str, Any]) -> np.ndarray:
    """Structure frame → 4a frame (inverse of `to_structure`)."""
    vectors = np.asarray(vectors, dtype=float) @ rotation(-float(frame["frame_rotation_deg"])).T
    if frame.get("flipped_about_x"):
        vectors[..., 1] = -vectors[..., 1]
    return vectors


def lattice_constant(structure_info: dict[str, Any]) -> float:
    """``a_used`` if recorded, else from the moiré period: L = a / (2 sin(θ/2))
    (`structures.commensurate.moire_period_A`, which the builder records)."""
    if "a_used" in structure_info:
        return float(structure_info["a_used"])
    theta = math.radians(float(structure_info["theta_actual"]))
    if theta == 0:
        raise ValueError("an untwisted run must record a_used: θ = 0 has no moiré period to derive a from")
    return 2.0 * float(structure_info["moire_period_A"]) * math.sin(theta / 2.0)


def grid_points(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(nx, ny, 2) Cartesian points of a scan grid."""
    X, Y = np.meshgrid(np.asarray(x, float), np.asarray(y, float), indexing="ij")
    return np.stack([X, Y], axis=-1)


def _family_vectors(a_A: float, family: str) -> np.ndarray:
    """The six bottom-lattice reciprocal vectors of one family, structure frame, by angle."""
    from wse2_4dstem.structures.layers import lattice_vectors

    if family not in FAMILIES:
        raise ValueError(f"unknown disk family {family!r} (known: {sorted(FAMILIES)})")
    reciprocal = np.linalg.inv(lattice_vectors(a_A)).T          # rows b1, b2: a_i·b_j = δ_ij
    target = FAMILIES[family] * 2.0 / (math.sqrt(3.0) * a_A)
    n = np.arange(-3, 4)
    integers = np.array([(i, j) for i in n for j in n], float)
    g = integers @ reciprocal
    g = g[np.abs(np.linalg.norm(g, axis=1) - target) < 1e-9 * target]
    if len(g) != 6:
        raise RuntimeError(f"found {len(g)} vectors in family {family}, expected 6")
    return g[np.argsort(np.mod(np.arctan2(g[:, 1], g[:, 0]), 2 * np.pi))]


def top_lattice(a_A: float, theta_deg: float) -> np.ndarray:
    """Rows: the top block's primitive lattice vectors (structure frame) — U is defined modulo
    these (they change every g_t·U by an integer)."""
    from wse2_4dstem.structures.layers import lattice_vectors

    return lattice_vectors(a_A) @ rotation(theta_deg).T


# --- step 1: data -------------------------------------------------------------------------------

def load_scan(run_dir: str | Path) -> ScanData:
    """Read a 4a run: patterns (abtem.from_zarr), kx/ky from the pattern coordinates, scan x/y
    from the two ScanAxis entries (offset + i·sampling), α and energy from run.json, frame and
    structure from summary.json."""
    import abtem

    from wse2_4dstem.storage import load_json

    run_dir = Path(run_dir)
    record = load_json(run_dir / "run.json")
    summary = load_json(run_dir / "summary.json")
    patterns = abtem.from_zarr(str(run_dir / "patterns.zarr")).compute()
    config = record["config"]
    return scan_from_patterns(patterns, float(config["probe"]["semiangle_mrad"]),
                              float(config["energy_eV"]), summary["frame"],
                              summary["structure_info"], str(summary.get("structure", "")))


def scan_from_patterns(patterns, semiangle_mrad: float, energy_eV: float, frame: dict[str, Any],
                       structure_info: dict[str, Any], structure: str = "") -> ScanData:
    """`ScanData` from an in-memory 4D DiffractionPatterns (used by `load_scan` and tests)."""
    from abtem.core.energy import energy2wavelength

    if len(patterns.shape) != 4:
        raise ValueError(f"expected 4D patterns (scan x, scan y, kx, ky), got shape {patterns.shape}")
    axes = patterns.ensemble_axes_metadata
    labels = [getattr(axis, "label", None) for axis in axes]
    if labels != ["x", "y"]:
        raise ValueError(f"expected scan axes labelled x, y; got {labels}")
    x, y = [float(getattr(axis, "offset", 0.0) or 0.0)
            + float(axis.sampling) * np.arange(n) for axis, n in zip(axes, patterns.shape[:2])]
    kx, ky = [np.asarray(c, dtype=float) for c in patterns.coordinates[-2:]]
    array = np.asarray(patterns.to_cpu().array, dtype=np.float32)
    return ScanData(patterns=array, kx=kx, ky=ky, x=x, y=y, semiangle_mrad=float(semiangle_mrad),
                    wavelength_A=float(energy2wavelength(float(energy_eV))), frame=dict(frame),
                    structure_info=dict(structure_info), structure=structure)


# --- steps 2-3: disks, masks, integration ------------------------------------------------------

def bragg_disks(a_A: float, theta_deg: float, frame: dict[str, Any],
                families: list[str]) -> DiskSet:
    """Six disks per family for the bottom block (lattice_vectors(a), unrotated in the structure
    frame) and the top block (rotated by θ, as `structures.twisted` builds it), paired by index,
    then mapped into the 4a frame with `to_scan_frame`."""
    labels, bottom = [], []
    for family in families:
        g = _family_vectors(a_A, family)
        bottom.append(g)
        labels += [family] * len(g)
    g_structure = np.vstack(bottom)
    g_top_structure = g_structure @ rotation(theta_deg).T
    return DiskSet(family=labels, g_bottom=to_scan_frame(g_structure, frame),
                   g_top=to_scan_frame(g_top_structure, frame), g_structure=g_structure)


def disk_masks(disks: DiskSet, kx: np.ndarray, ky: np.ndarray, radius_inv_A: float,
               region: str) -> np.ndarray:
    """Boolean (n_disks, nkx, nky): the intersection ("overlap") or union of the two disks of
    radius α/λ around g_bottom and g_top. A mask without pixels raises, naming the disk, its
    splitting and the radius (the lens needs radius > splitting/2 and pixels finer than it)."""
    if region not in REGIONS:
        raise ValueError(f"unknown region {region!r} (use one of {REGIONS})")
    KX, KY = np.meshgrid(np.asarray(kx, float), np.asarray(ky, float), indexing="ij")

    def inside(centres: np.ndarray) -> np.ndarray:
        return ((KX[None] - centres[:, 0, None, None]) ** 2
                + (KY[None] - centres[:, 1, None, None]) ** 2) <= radius_inv_A ** 2

    bottom, top = inside(disks.g_bottom), inside(disks.g_top)
    masks = bottom & top if region == "overlap" else bottom | top
    for index in np.flatnonzero(masks.sum(axis=(1, 2)) == 0):
        splitting = float(np.linalg.norm(disks.g_top[index] - disks.g_bottom[index]))
        raise ValueError(
            f"no pixels in the {region} of disk {index} (family {disks.family[index]}): splitting "
            f"{splitting:.4f} 1/Å, radius {radius_inv_A:.4f} 1/Å — the overlap needs radius > "
            f"splitting/2 and a pixel size below its width")
    return masks


def background_masks(disks: DiskSet, kx: np.ndarray, ky: np.ndarray, radius_inv_A: float,
                     region: str) -> np.ndarray:
    """The disk masks with every centre rotated by 30° about k = 0: equal regions at the same
    |g| between the spots, where only diffuse scattering lands. Pixel counts can differ from the
    disk masks by discretisation; `run_analysis` rescales by the count ratio."""
    turn = rotation(30.0)
    rotated = DiskSet(family=list(disks.family), g_bottom=disks.g_bottom @ turn.T,
                      g_top=disks.g_top @ turn.T, g_structure=disks.g_structure @ turn.T)
    return disk_masks(rotated, kx, ky, radius_inv_A, region)


def integrate_disks(patterns: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """(n_disks, nx, ny): sum of each pattern over each mask (one matrix product)."""
    nx, ny = patterns.shape[:2]
    flat = patterns.reshape(nx * ny, -1)
    weights = masks.reshape(len(masks), -1).astype(flat.dtype)
    return (flat @ weights.T).T.reshape(len(masks), nx, ny).astype(np.float64)


def measure_disks(scan: ScanData, disks: DiskSet, region: str, background: str,
                  noise: NoiseConfig | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(intensity, removed background, masks, disk/background ratio per disk) of a scan: each
    disk integrated over `region`, with the equal region between the spots subtracted for
    background "between_spots". With `noise`, shot noise is drawn on the raw disk and
    between-spot integrals before scaling and subtraction. Shared by 4b and `analysis.disk_maps`."""
    radius = scan.semiangle_mrad * 1e-3 / scan.wavelength_A
    masks = disk_masks(disks, scan.kx, scan.ky, radius, region)
    between = background_masks(disks, scan.kx, scan.ky, radius, region)
    signal = integrate_disks(scan.patterns, masks)
    diffuse_raw = integrate_disks(scan.patterns, between)
    if noise is not None:
        signal, diffuse_raw = add_shot_noise([signal, diffuse_raw], float(noise.dose_e), noise.seed)
    diffuse = diffuse_raw * (masks.sum(axis=(1, 2)) / between.sum(axis=(1, 2)))[:, None, None]
    removed = diffuse if background == "between_spots" else np.zeros_like(signal)
    intensity = signal - removed
    if (intensity.mean(axis=(1, 2)) <= 0).any():
        raise ValueError("a disk has no intensity above the background — check the disk positions")
    disk_over_background = signal.mean(axis=(1, 2)) / diffuse.mean(axis=(1, 2))
    if (disk_over_background < 2).any():
        warnings.warn(f"some predicted disks are barely brighter than the regions between the "
                      f"spots (ratios {np.round(disk_over_background, 2).tolist()}): check the "
                      f"disk geometry", stacklevel=2)
    return intensity, removed, masks, disk_over_background


# --- step 4: fit ---------------------------------------------------------------------------------

def rigid_twist_displacement(points: np.ndarray, theta_deg: float,
                             origin: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """(2, …) U of a rigidly twisted stack, (R(θ) − 1)(r − origin), for points (…, 2) in the
    frame θ is given in — the start of the fit and the zero-reconstruction reference."""
    shifted = np.asarray(points, float) - np.asarray(origin, float)
    u = shifted @ (rotation(theta_deg) - np.eye(2)).T
    return np.moveaxis(u, -1, 0)


class DiskModel:
    """What the alternating fit needs from a model of the disk intensities.

    I_n(U) = Σ_k p_nk · column_nk(U) with linear parameters p (A, B, C for the harmonic models;
    A, s for the library), so step (a) is a per-disk linear least squares and step (b) a
    Gauss–Newton on U with ∂I_n/∂U = Σ_k p_nk ∂column_nk/∂U.

    Attributes: `param_names` (k names), `shift_invariant` (a constant shift of U is absorbed by
    the parameters: the fit then resets the mean of U), `lattice_basis` (rows: the lattice U is
    periodic in, same frame as U), `max_step_A` (largest Gauss–Newton step per position).

    `index` (P,) gives the scan positions (flat, as in the fit) of the columns of `u`, for
    models that depend on the position (`bragg_library.DepthLibraryModel`); None → all
    positions in order. Position-independent models ignore it. Only the line search of
    `_fit_positions` evaluates subsets of positions; everything else passes all of them.
    """
    param_names: tuple[str, ...] = ()
    shift_invariant: bool = False
    lattice_basis: np.ndarray
    max_step_A: float

    def columns(self, u: np.ndarray, index: np.ndarray | None = None) -> np.ndarray:      # (n, P, k)
        raise NotImplementedError

    def derivatives(self, u: np.ndarray, index: np.ndarray | None = None) -> np.ndarray:  # (n, P, k, 2)
        raise NotImplementedError


class HarmonicModel(DiskModel):
    """Columns [1, cos 2πg·U, sin 2πg·U] ("harmonic1") or [1, cos 2πg·U] ("cos2"), g = top-block
    vectors in the frame of U (4a frame in `run_analysis`)."""

    def __init__(self, g: np.ndarray, with_sine: bool = True):
        self.g = np.asarray(g, float)
        self.with_sine = bool(with_sine)
        self.param_names = ("A", "B", "C") if with_sine else ("A", "B")
        self.shift_invariant = self.with_sine
        self.lattice_basis = _real_basis(self.g)
        self.max_step_A = 0.1 / float(np.max(np.linalg.norm(self.g, axis=1)))   # a tenth of the shortest fringe

    def columns(self, u: np.ndarray, index: np.ndarray | None = None) -> np.ndarray:
        phase = 2.0 * np.pi * (self.g @ u)                                       # (n, P)
        parts = [np.ones_like(phase), np.cos(phase)] + ([np.sin(phase)] if self.with_sine else [])
        return np.stack(parts, axis=-1)

    def derivatives(self, u: np.ndarray, index: np.ndarray | None = None) -> np.ndarray:
        phase = 2.0 * np.pi * (self.g @ u)
        gradient = 2.0 * np.pi * self.g[:, None, :]                              # (n, 1, 2)
        parts = [np.zeros(phase.shape + (2,)), -np.sin(phase)[..., None] * gradient]
        if self.with_sine:
            parts.append(np.cos(phase)[..., None] * gradient)
        return np.stack(parts, axis=-2)                                          # (n, P, k, 2)


def _fit_params(intensity: np.ndarray, model: DiskModel, u: np.ndarray) -> np.ndarray:
    """Per-disk linear least squares for the model's linear parameters given U; (n, k)."""
    columns = model.columns(u)
    return np.stack([np.linalg.lstsq(columns[index], intensity[index], rcond=None)[0]
                     for index in range(len(columns))])


def _evaluate(params: np.ndarray, columns: np.ndarray) -> np.ndarray:
    return np.einsum("nk,npk->np", params, columns)


def _misfit(intensity: np.ndarray, model: DiskModel, params: np.ndarray, u: np.ndarray,
            index: np.ndarray | None = None) -> np.ndarray:
    return np.sum((_evaluate(params, model.columns(u, index)) - intensity) ** 2, axis=0)   # (P,)


def _jacobian(model: DiskModel, params: np.ndarray, u: np.ndarray) -> np.ndarray:
    return np.einsum("nk,npkj->npj", params, model.derivatives(u))                   # (n, P, 2)


def _real_basis(g: np.ndarray) -> np.ndarray:
    """Rows: the real-space lattice of the shortest two independent g (a_i·g_j = δ_ij) — U is
    defined modulo this lattice (the top lattice for g = g_top)."""
    shortest = g[np.argsort(np.linalg.norm(g, axis=1))]
    second = next(v for v in shortest[1:] if abs(np.cross(shortest[0], v)) > 1e-12 * np.dot(v, v))
    return np.linalg.inv(np.array([shortest[0], second])).T


def _neighbour_mean(u: np.ndarray, shape: tuple[int, int], basis: np.ndarray) -> np.ndarray:
    """(2, P) mean of the 4 nearest scan neighbours of each position, each first moved by the
    lattice vector that brings it closest to that position (so lattice jumps don't count)."""
    nx, ny = shape
    field_u = u.reshape(2, nx, ny)
    inverse = np.linalg.inv(basis)
    total = np.zeros_like(field_u)
    count = np.zeros((nx, ny))
    for axis in (1, 2):
        for direction in (1, -1):
            centre = [slice(None)] * 3
            other = [slice(None)] * 3
            centre[axis] = slice(1, None) if direction == 1 else slice(None, -1)
            other[axis] = slice(None, -1) if direction == 1 else slice(1, None)
            difference = field_u[tuple(other)] - field_u[tuple(centre)]
            fractional = np.einsum("kxy,kl->lxy", difference, inverse)
            difference = difference - np.einsum("lxy,lk->kxy", np.round(fractional), basis)
            total[tuple(centre)] += difference
            count[tuple(centre)[1:]] += 1
    return (field_u + total / count).reshape(2, -1)


def _fit_positions(intensity: np.ndarray, model: DiskModel, params: np.ndarray, u: np.ndarray,
                   steps: int, target: np.ndarray | None = None, weight: float = 0.0,
                   halvings: int = 8) -> np.ndarray:
    """Damped Gauss–Newton on U at every position at once, minimising misfit + weight·|U −
    target|² (the smoothness penalty, `target` = neighbour mean; weight 0 → none), with a
    per-position backtracking line search: a step is kept only where it lowers that
    position's objective (halved up to `halvings` times otherwise), so nothing oscillates; (2, P).
    `objective` hands the evaluated positions to the model as `index`."""
    u = u.copy()
    target = u if target is None else target

    def objective(columns, values):
        penalty = weight * np.sum((values - target[:, columns]) ** 2, axis=0) if weight else 0.0
        return _misfit(intensity[:, columns], model, params, values, index=columns) + penalty

    current = objective(np.arange(u.shape[1]), u)
    for _ in range(steps):
        residual = _evaluate(params, model.columns(u)) - intensity                  # (n, P)
        jacobian = _jacobian(model, params, u)                                       # (n, P, 2)
        jtj = np.einsum("npi,npj->pij", jacobian, jacobian) + weight * np.eye(2)
        jtr = np.einsum("npi,np->pi", jacobian, residual) + weight * (u - target).T
        damping = 1e-3 * np.trace(jtj, axis1=1, axis2=2)[:, None, None] * np.eye(2) + 1e-12 * np.eye(2)
        step = -np.linalg.solve(jtj + damping, jtr[..., None])[..., 0].T            # (2, P)
        length = np.linalg.norm(step, axis=0)
        step *= np.minimum(1.0, model.max_step_A / np.maximum(length, 1e-30))
        pending = np.ones(u.shape[1], bool)
        for _ in range(halvings + 1):
            columns = np.flatnonzero(pending)
            trial = u[:, columns] + step[:, columns]
            trial_objective = objective(columns, trial)
            better = trial_objective < current[columns]
            u[:, columns[better]], current[columns[better]] = trial[:, better], trial_objective[better]
            pending[columns[better]] = False
            if not pending.any():
                break
            step[:, pending] *= 0.5
    return u


def fit_displacement(intensities: np.ndarray, model: "DiskModel | np.ndarray", u_start: np.ndarray,
                     cfg: BraggInterferometryConfig) -> FitResult:
    """Alternating least squares for a `DiskModel` (or, given top-block vectors g, the harmonic
    model cfg.model selects).

    (a) Given U: for each disk, linear least squares for the model's linear parameters.
    (b) Given those: a few damped Gauss–Newton steps on U at every position (line search per
        position), with a penalty cfg.smoothness·(mean misfit curvature)·|U − Ū|² towards the
        mean Ū of the scan neighbours. It keeps U continuous where the misfit is flat or
        two-fold ("cos2" cannot tell U from −U locally). For a shift-invariant model
        ("harmonic1") the mean of U is then reset to that of the start (the shift is a gauge
        freedom; fixing it keeps the convergence measure meaningful).
    Intensities are normalised per disk by their mean. For "cos2" cfg.seed_offsets² global
    offsets of the start are tried (that model is not shift-invariant) and the lowest residual
    wins; the library model starts from the absolute rigid twist only."""
    if cfg.model not in MODELS:
        raise ValueError(f"unknown model {cfg.model!r} (use one of {MODELS})")
    if not isinstance(model, DiskModel):
        if cfg.model == "library":
            raise ValueError("model 'library' needs a LibraryModel, not g vectors")
        model = HarmonicModel(np.asarray(model, float), with_sine=cfg.model == "harmonic1")
    n, nx, ny = intensities.shape
    intensity = (intensities / intensities.mean(axis=(1, 2), keepdims=True)).reshape(n, -1)
    start = np.asarray(u_start, float).reshape(2, -1)
    basis = model.lattice_basis

    if cfg.model == "cos2" and cfg.seed_offsets > 1:
        s = cfg.seed_offsets
        offsets = [np.array([i / s, j / s]) @ basis for i in range(s) for j in range(s)]
    else:
        offsets = [np.zeros(2)]

    best: tuple[float, FitResult] | None = None
    for offset in offsets:
        u = start + offset[:, None]
        history: list[float] = []
        for _ in range(cfg.n_iterations):
            params = _fit_params(intensity, model, u)
            weight = 0.0
            if cfg.smoothness > 0:
                curvature = np.mean(np.sum(_jacobian(model, params, u) ** 2, axis=(0, 2))) / 2
                weight = cfg.smoothness * curvature
            new = _fit_positions(intensity, model, params, u, steps=5,
                                 target=_neighbour_mean(u, (nx, ny), basis), weight=weight)
            if model.shift_invariant:
                new -= (new.mean(axis=1) - u.mean(axis=1))[:, None]
            change = float(np.sqrt(np.mean(np.sum((new - u) ** 2, axis=0))))
            u = new
            history.append(change)
            if change < cfg.tolerance_A:
                break
        params = _fit_params(intensity, model, u)
        residual = np.sqrt(np.mean((_evaluate(params, model.columns(u)) - intensity) ** 2, axis=0))
        score = float(np.mean(residual ** 2))
        result = FitResult(u=u.reshape(2, nx, ny), params=params,
                           residual=residual.reshape(nx, ny), history=history)
        if best is None or score < best[0]:
            best = (score, result)
    return best[1]


# --- free origin of the rigid registry -----------------------------------------------------------

def check_origin(origin: OriginConfig, model: str, depth: dict[str, Any] | None) -> None:
    """Raise ValueError for an unknown mode, or if mode "search" cannot work.

    "search" needs model "library" and a depth library (`depth` = its meta["depth"], else None)
    in which some layer's weight differs from 1 by more than ORIGIN_MIN_FADE. If every weight
    is 1 (always in 1+1), U₀ and the mean of d are the same thing, and a rigid library's U
    already contains any constant shift. The steps, the tolerance and `n_starts` must be
    > 0, and the tolerance at most `refine_step_A` (otherwise nothing would be refined)."""
    if origin.mode not in ORIGIN_MODES:
        raise ValueError(f"unknown origin.mode {origin.mode!r} (use one of {ORIGIN_MODES})")
    if origin.mode == "fixed":
        return
    for name in ("coarse_step_A", "n_starts", "refine_step_A", "tolerance_A"):
        if not getattr(origin, name) > 0:
            raise ValueError(f"origin.{name} must be > 0, got {getattr(origin, name)}")
    if origin.tolerance_A > origin.refine_step_A:
        raise ValueError("origin.tolerance_A must not exceed origin.refine_step_A")
    if model != "library" or depth is None:
        raise ValueError("origin.mode 'search' needs model 'library' with a depth library (4c, "
                         "depth.profile ≠ none): otherwise U already contains any constant shift")
    weights = [float(w) for w in [*depth.get("top", []), *depth.get("bottom", [])]]
    if not any(abs(w - 1.0) > ORIGIN_MIN_FADE for w in weights):
        raise ValueError(f"origin.mode 'search' needs depth weights that fade (library: {weights}): "
                         f"otherwise U₀ cannot be told apart from the mean of d")


def origin_grid(lattice: np.ndarray, step_A: float) -> np.ndarray:
    """(n², 2) candidate U₀ (Å): a uniform n × n grid over one cell of `lattice` (rows), in
    "ij" order and starting at U₀ = 0, with a step of at most `step_A` along each lattice
    vector. The model is periodic in the cell, so the grid needs no search range and has no
    edge."""
    lattice = np.asarray(lattice, float)
    n = max(1, math.ceil(float(np.linalg.norm(lattice, axis=1).max()) / step_A - 1e-9))
    fractions = np.arange(n) / n
    return np.stack(np.meshgrid(fractions, fractions, indexing="ij"), axis=-1).reshape(-1, 2) @ lattice


def _shortest_image(vector: np.ndarray, lattice: np.ndarray) -> np.ndarray:
    """The shortest of `vector` + lattice vectors (rows; a reduced basis such as ours)."""
    lattice = np.asarray(lattice, float)
    fractional = np.asarray(vector, float) @ np.linalg.inv(lattice)
    fractional = fractional - np.round(fractional)
    images = [(fractional + [i, j]) @ lattice for i in (0, -1, 1) for j in (0, -1, 1)]
    return min(images, key=lambda image: float(image @ image))


def _local_minima(values: np.ndarray) -> np.ndarray:
    """Flat indices of the local minima (8 neighbours) of a periodic (n, n) grid, lowest first.
    Ties go to the lower index, so two equal neighbours count as one minimum."""
    rank = np.empty(values.size, int)
    rank[np.argsort(values, axis=None, kind="stable")] = np.arange(values.size)
    rank = rank.reshape(values.shape)
    lowest = np.ones(values.shape, bool)
    for shift in ((i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0)):
        lowest &= rank <= np.roll(rank, shift, axis=(0, 1))       # equal only to itself (n < 3)
    minima = np.flatnonzero(lowest)
    return minima[np.argsort(rank.ravel()[minima])]


def scan_origins(intensities: np.ndarray, make_model: Callable[[np.ndarray], DiskModel],
                 u_rigid: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """(m,) `residual_at` of the shifted rigid twist u_rigid + U₀ (so d = 0) for each candidate;
    U is not fitted. `make_model(rigid (2, P))` builds the model for that rigid registry.

    Cheap (~0.3–0.5 s per candidate for 6+6 on the laptop, ~25 s for a cell at 0.4 Å) but only a
    first pass: it finds the minima but does not rank them reliably (see `search_origin`)."""
    residuals = []
    for candidate in np.asarray(candidates, float):
        shifted = np.asarray(u_rigid, float) + candidate[:, None, None]
        residuals.append(residual_at(intensities, make_model(shifted.reshape(2, -1)), shifted))
    return np.array(residuals)


def _compass_search(evaluate: Callable[[np.ndarray], tuple], point: np.ndarray, step: float,
                    tolerance: float) -> tuple:
    """Minimise over 2D points: move to the best of the four neighbours at distance `step` while
    that lowers the score, else halve the step, until it is below `tolerance`.
    `evaluate(point)` returns (score, point used, …); returns the best such tuple."""
    best = evaluate(point)
    while step >= tolerance:
        neighbours = [evaluate(best[1] + step * np.array(direction))
                      for direction in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0))]
        lowest = min(neighbours, key=lambda entry: entry[0])
        if lowest[0] < best[0]:
            best = lowest
        else:
            step *= 0.5
    return best


def search_origin(intensities: np.ndarray, make_model: Callable[[np.ndarray], DiskModel],
                  u_rigid: np.ndarray, cfg: BraggInterferometryConfig) -> OriginResult:
    """The constant U₀ (2,), structure frame, with the lowest fit residual. Uses the disk
    intensities only, never the 2c reference. `u_rigid` is (2, nx, ny).

      1. Coarse, without fits: `scan_origins` on `origin_grid(lattice_basis, coarse_step_A)`.
         Polish each of the `n_starts` lowest local minima (periodic grid) with a compass search
         on that same d = 0 residual (from half the grid step until below half of
         `refine_step_A`), and drop those that end within `refine_step_A` of a lower one.
      2. A full fit at each start. The lowest residual wins; its ratio to the second-lowest is
         `runner_up_ratio` (warn above ORIGIN_AMBIGUOUS).
      3. Refine the winner with a compass search on full fits, from `refine_step_A` until below
         `tolerance_A`.
      4. Also fit U₀ = 0 (`residual_rms_fixed`). If it beats the refined point, the starts
         missed the right minimum, so refine from 0 as well.

    Why not just refine the lowest coarse minimum: the d = 0 residual is steep around the
    right U₀, so its value on the grid depends on how close a grid point happens to be. In the
    abTEM 2+2 scan at 5° with moved positions (test_bragg_origin) the true minimum is 0.195, but
    0.283 at the nearest point of the 0.4 Å grid (0.18 Å away), and a wrong minimum 1.6 Å away
    (0.223) came first; at 0.2 Å the wrong one was still ahead (0.220 vs 0.223). Full fits
    separated them clearly (0.081 at the true U₀; the wrong minima ≥ 0.141). With the true U₀
    at 20 random places in the cell, the lowest coarse minimum was in the right basin 6 times;
    this search found U₀ within 0.013 Å all 20 times (2026-11-29).

    Cost: 25–34 full fits and 2.5–3.5 min per stored 6+6 scan on the laptop (two at a time).

    Each full fit starts from u_rigid + U₀, never from another fit, so a point's result does not
    depend on the path. Evaluated points are cached. Every U₀ is reduced to its shortest
    lattice image *before* it is evaluated, so `origin_A` and the U of `fit` always belong together
    (d = U − U_rigid − U₀). The score is the rms of `FitResult.residual`: the data misfit
    without the smoothness penalty."""
    u_rigid = np.asarray(u_rigid, float)
    lattice = make_model(u_rigid.reshape(2, -1)).lattice_basis
    settings = cfg.origin

    def cached(function):
        """evaluate(point) → (score, reduced point, …), each reduced point computed once."""
        results: dict[tuple[int, int], tuple] = {}

        def evaluate(point: np.ndarray) -> tuple:
            origin = _shortest_image(point, lattice)
            key = (round(origin[0] * 1e6), round(origin[1] * 1e6))
            if key not in results:
                results[key] = function(origin)
            return results[key]

        return evaluate, results

    def without_fit(origin: np.ndarray) -> tuple:
        return float(scan_origins(intensities, make_model, u_rigid, origin[None])[0]), origin

    def with_fit(origin: np.ndarray) -> tuple:
        start = u_rigid + origin[:, None, None]
        fit = fit_displacement(intensities, make_model(start.reshape(2, -1)), start, cfg)
        return float(np.sqrt(np.mean(fit.residual ** 2))), origin, fit

    evaluate_rigid, _ = cached(without_fit)
    evaluate_fit, fitted = cached(with_fit)

    candidates = origin_grid(lattice, settings.coarse_step_A)
    coarse = scan_origins(intensities, make_model, u_rigid, candidates)
    n = math.isqrt(len(candidates))
    grid_step = float(np.linalg.norm(lattice, axis=1).max()) / n
    polished = [_compass_search(evaluate_rigid, candidates[index], 0.5 * grid_step, 0.5 * settings.refine_step_A)
                for index in _local_minima(coarse.reshape(n, n))[:settings.n_starts]]
    starts: list[np.ndarray] = []
    for _, origin in sorted(polished, key=lambda entry: entry[0]):
        if all(np.linalg.norm(_shortest_image(origin - other, lattice)) > settings.refine_step_A
               for other in starts):
            starts.append(origin)

    fixed = evaluate_fit(np.zeros(2))
    at_starts = sorted((evaluate_fit(origin) for origin in starts), key=lambda entry: entry[0])
    ratio = at_starts[0][0] / at_starts[1][0] if len(at_starts) > 1 else 0.0
    if ratio > ORIGIN_AMBIGUOUS:
        warnings.warn(f"the origin is ambiguous: full fits from the two best starts have a "
                      f"residual ratio of {ratio:.2f}", stacklevel=2)
    best = _compass_search(evaluate_fit, at_starts[0][1], settings.refine_step_A, settings.tolerance_A)
    if fixed[0] < best[0]:
        best = _compass_search(evaluate_fit, np.zeros(2), settings.refine_step_A, settings.tolerance_A)
    residual, origin, fit = best
    return OriginResult(origin_A=origin, fit=fit,
                        model=make_model((u_rigid + origin[:, None, None]).reshape(2, -1)),
                        residual_rms=residual, residual_rms_fixed=fixed[0], runner_up_ratio=float(ratio),
                        coarse=np.column_stack([candidates, coarse]),
                        fits=np.array([[*entry[1], entry[0]] for entry in fitted.values()]))


# --- step 5: ground truth and comparison -------------------------------------------------------

def _wrap_into_cell(points: np.ndarray, cell_xy: np.ndarray) -> np.ndarray:
    fractional = points @ np.linalg.inv(cell_xy)
    return (fractional - np.floor(fractional)) @ cell_xy


def _mean_inplane_displacement(maps: "GroundTruthMaps", layers: list[int],
                               xy_structure: np.ndarray) -> np.ndarray:
    """(…, 2) mean in-plane 2c displacement of `layers` at the points (periodic)."""
    from scipy.interpolate import RegularGridInterpolator

    cell_xy = np.asarray(maps.meta["cell_xy_A"], float)
    wrapped = _wrap_into_cell(np.asarray(xy_structure, float), cell_xy)
    query = np.stack([wrapped[..., 1], wrapped[..., 0]], axis=-1)       # fields are [y, x]
    available = list(maps.meta["layers"])
    total = np.zeros(wrapped.shape)
    for layer in layers:
        if layer not in available:
            raise ValueError(f"2c maps have no layer {layer} (layers: {available})")
        field_xy = maps.fields["displacement"][available.index(layer)]
        for component in range(2):
            values = np.asarray(field_xy[component], float)
            if np.isnan(values).any():
                raise ValueError(f"2c displacement of layer {layer} contains NaN")
            interpolator = RegularGridInterpolator((maps.y, maps.x), values,
                                                   bounds_error=False, fill_value=None)
            total[..., component] += interpolator(query)
    return total / len(layers)


def groundtruth_displacement(maps: "GroundTruthMaps", bottom_layers: list[int],
                             top_layers: list[int], theta_deg: float,
                             xy_structure: np.ndarray) -> np.ndarray:
    """(2, …) U = (R − 1) r + ū_t(r) − R ū_b(r) at the points (structure frame), with ū the
    mean in-plane 2c displacement of the given layers. The rigid term is evaluated at the
    unwrapped points (continuous), the displacements periodically."""
    u_bottom = _mean_inplane_displacement(maps, bottom_layers, xy_structure)
    u_top = _mean_inplane_displacement(maps, top_layers, xy_structure)
    rigid = np.moveaxis(rigid_twist_displacement(xy_structure, theta_deg), 0, -1)
    total = rigid + u_top - u_bottom @ rotation(theta_deg).T
    return np.moveaxis(total, -1, 0)


def groundtruth_displacements(maps: "GroundTruthMaps", xy_structure: np.ndarray) -> dict[str, np.ndarray]:
    """The two references: "interface" (layers n_bottom − 1 and n_bottom) and "block_mean"
    (all layers of each block)."""
    info = maps.meta["structure_info"]
    n_bottom, n_top = int(info["n_bottom"]), int(info["n_top"])
    theta = float(info["theta_actual"])
    bottom, top = list(range(n_bottom)), list(range(n_bottom, n_bottom + n_top))
    return {
        "interface": groundtruth_displacement(maps, [bottom[-1]], [top[0]], theta, xy_structure),
        "block_mean": groundtruth_displacement(maps, bottom, top, theta, xy_structure),
    }


def align_to_reference(u: np.ndarray, reference: np.ndarray, lattice: np.ndarray, *,
                       fit_sign: bool = True, fit_shift: bool = True) -> tuple[np.ndarray, dict[str, Any]]:
    """Fix the gauge of `u` (2, …) against `reference` (2, …): the sign s ∈ {+1, −1} and the
    constant shift U₀ (circular mean of the difference in lattice coordinates) minimising the
    rms of s·U + U₀ − reference modulo `lattice` (rows). Returns the aligned field — the
    reference plus the minimal-image difference — and {"sign", "shift_A", "rms_A"}.
    With fit_sign=False and fit_shift=False only lattice vectors are removed: the absolute
    comparison of a model that fixes U itself (the library)."""
    lattice = np.asarray(lattice, float)
    inverse = np.linalg.inv(lattice)
    reference_points = np.moveaxis(np.asarray(reference, float), 0, -1).reshape(-1, 2)
    best = None
    for sign in ((1, -1) if fit_sign else (1,)):
        difference = sign * np.moveaxis(np.asarray(u, float), 0, -1).reshape(-1, 2) - reference_points
        fractional = difference @ inverse
        mean = (np.angle(np.mean(np.exp(2j * np.pi * fractional), axis=0)) / (2 * np.pi)
                if fit_shift else np.zeros(2))
        residual = fractional - mean
        residual -= np.round(residual)
        residual_A = residual @ lattice
        rms = float(np.sqrt(np.mean(np.sum(residual_A ** 2, axis=1))))
        if best is None or rms < best[0]:
            best = (rms, sign, -(mean @ lattice), residual_A)
    rms, sign, shift, residual_A = best
    aligned = np.moveaxis((reference_points + residual_A).reshape(np.moveaxis(reference, 0, -1).shape), -1, 0)
    return aligned, {"sign": int(sign), "shift_A": [float(v) for v in shift], "rms_A": rms}


def residual_at(intensities: np.ndarray, model: DiskModel, u: np.ndarray) -> float:
    """Model error without the fit: the rms residual (relative to each disk's mean, as
    `FitResult.residual`) of `model` at a *given* U (2, nx, ny) — e.g. the 2c reference in the
    model's frame — with only the per-disk linear parameters refitted. Above the fitted residual
    by little → the fit is not stuck; well above the rigid twist's → the model cannot describe
    the data even at the right U (6+6 with rigid blocks, 2026-11-22: 0.27–0.41 at the 2c
    interface vs 0.17–0.30 at the rigid twist)."""
    n = intensities.shape[0]
    intensity = (intensities / intensities.mean(axis=(1, 2), keepdims=True)).reshape(n, -1)
    values = np.asarray(u, float).reshape(2, -1)
    params = _fit_params(intensity, model, values)
    return float(np.sqrt(np.mean((_evaluate(params, model.columns(values)) - intensity) ** 2)))


def compare(aligned: np.ndarray, reference: np.ndarray, rigid: np.ndarray, a_A: float) -> dict[str, float]:
    """Error statistics of an aligned field against a reference (both (2, …), Å):
    rms and 95th percentile of |U − U_ref|, the rms of the reference's reconstruction part
    (U_ref − rigid twist, minus its mean: what a rigid-twist model misses after its own best
    shift) and the ratio of the two (< 1: the fit resolves part of the reconstruction)."""
    error = np.linalg.norm(np.asarray(aligned) - np.asarray(reference), axis=0)
    reconstruction = (np.asarray(reference) - np.asarray(rigid)).reshape(2, -1)
    reconstruction = reconstruction - reconstruction.mean(axis=1, keepdims=True)
    signal = float(np.sqrt(np.mean(np.sum(reconstruction ** 2, axis=0))))
    rms = float(np.sqrt(np.mean(error ** 2)))
    return {"rms_A": rms, "p95_A": float(np.percentile(error, 95)), "rms_over_a": rms / a_A,
            "reconstruction_rms_A": signal,
            "error_over_reconstruction": rms / signal if signal > 1e-12 else None}


# --- driver-level ------------------------------------------------------------------------------

def check_disk_separation(semiangle_mrad: float, wavelength_A: float, a_A: float) -> None:
    """Raise if disks of different orders overlap, λ|g₁₀| < 2α (|g₁₀| = 2/(√3 a)): every model
    here assumes each lens holds only the two disks of one beam. 4.4 mrad at 200 kV, 7.3 at 80."""
    limit_mrad = 0.5 * wavelength_A * 2.0 / (math.sqrt(3.0) * a_A) * 1e3
    if semiangle_mrad >= limit_mrad:
        raise ValueError(f"α = {semiangle_mrad} mrad: disks of neighbouring orders overlap above "
                         f"λ|g₁₀|/2 = {limit_mrad:.2f} mrad (λ = {wavelength_A:.5f} Å, a = {a_A:.4f} Å)")


def add_shot_noise(integrals: list[np.ndarray], dose_e: float, seed: int) -> list[np.ndarray]:
    """Poisson noise on raw (unscaled) region integrals: counts ~ Poisson(dose_e · I), returned
    as counts / dose_e so the units stay "fraction of the incident beam" (4a's patterns sum to
    ≈ 1 inside max_angle). Same shapes in and out; one `numpy.random.default_rng(seed)` draws
    all arrays in order."""
    if not dose_e > 0:
        raise ValueError(f"noise.dose_e must be > 0, got {dose_e}")
    rng = np.random.default_rng(seed)
    noisy = []
    for values in integrals:
        values = np.asarray(values, float)
        if (values < 0).any():
            raise ValueError("shot noise needs non-negative intensities (raw integrals, before subtraction)")
        noisy.append(rng.poisson(values * float(dose_e)) / float(dose_e))
    return noisy


def run_analysis(cfg: BraggInterferometryConfig, run: "Run") -> dict[str, Any]:
    """Steps 1–5 of the module docstring; writes ``bragg_fit.npz`` (data contract §4) and
    ``summary.json`` (config echo, disk table, fit history, comparison numbers) in the run
    directory and returns the summary."""
    from wse2_4dstem.config import to_dict

    if cfg.model == "library" and not cfg.library:
        raise ValueError("model 'library' needs `library` (a 4c run directory or library.npz)")
    if cfg.background not in BACKGROUNDS:
        raise ValueError(f"unknown background {cfg.background!r} (use one of {BACKGROUNDS})")
    library = None
    if cfg.model == "library":
        from wse2_4dstem.analysis.bragg_library import load_library

        library = load_library(cfg.library)
    check_origin(cfg.origin, cfg.model,
                 library.meta["depth"] if library is not None and library.has_depth else None)
    scan = load_scan(cfg.run)
    a = lattice_constant(scan.structure_info)
    theta = float(scan.structure_info["theta_actual"])
    disks = bragg_disks(a, theta, scan.frame, cfg.families)
    check_disk_separation(scan.semiangle_mrad, scan.wavelength_A, a)
    intensity, background, masks, disk_over_background = measure_disks(
        scan, disks, cfg.region, cfg.background, noise=cfg.noise if cfg.noise.dose_e is not None else None)

    points = grid_points(scan.x, scan.y)
    xy_structure = to_structure(points, scan.frame)
    rigid_structure = rigid_twist_displacement(xy_structure, theta)           # (2, nx, ny)
    rigid_scan = np.moveaxis(to_scan_frame(np.moveaxis(rigid_structure, 0, -1), scan.frame), -1, 0)
    library_meta = None
    found: OriginResult | None = None
    if cfg.model == "library":
        # U in the structure frame, from the absolute rigid twist (no free shift or sign)
        from wse2_4dstem.analysis.bragg_library import LibraryModel, check_matches, disk_indices

        check_matches(library, scan)
        hk = disk_indices(disks.g_structure, a)
        if library.has_depth:
            from wse2_4dstem.analysis.bragg_library import DepthLibraryModel

            def make_model(rigid: np.ndarray) -> DiskModel:
                return DepthLibraryModel(library, hk, theta, rigid)

            if cfg.origin.mode == "search":
                found = search_origin(intensity, make_model, rigid_structure, cfg)
                model: DiskModel = found.model
                fit = found.fit
            else:
                model = make_model(rigid_structure.reshape(2, -1))
                fit = fit_displacement(intensity, model, rigid_structure, cfg)
        else:
            model = LibraryModel(library, hk, theta)
            fit = fit_displacement(intensity, model, rigid_structure, cfg)
        u_structure = fit.u
        fit.u = np.moveaxis(to_scan_frame(np.moveaxis(u_structure, 0, -1), scan.frame), -1, 0)
        library_meta = {"path": str(cfg.library), "shifts": int(library.intensity.shape[1]),
                        "source_run": library.meta.get("run"),
                        "vertical": library.meta.get("vertical", {"source": "material"})}
        if library.has_depth:
            library_meta["depth"] ={key: library.meta["depth"].get(key) for key in
                                     ("profile", "top", "bottom", "top_share", "d_max_A", "d_points")}
            library_meta["depth"]["outside_box_fraction"] = float(
                np.mean(model.outside_box(u_structure.reshape(2, -1))))
    else:
        model = HarmonicModel(disks.g_top, with_sine=cfg.model == "harmonic1")
        fit = fit_displacement(intensity, model, rigid_scan, cfg)
        u_structure = np.moveaxis(to_structure(np.moveaxis(fit.u, 0, -1), scan.frame), -1, 0)

    summary: dict[str, Any] = {
        "schema_version": BRAGG_SCHEMA_VERSION,
        "run": str(cfg.run), "groundtruth": str(cfg.groundtruth), "config": to_dict(cfg),
        "a_A": a, "theta_deg": theta, "semiangle_mrad": scan.semiangle_mrad,
        "model": cfg.model, "library": library_meta,
        "disks": [{"family": family, "g_top": [float(v) for v in gt],
                   "splitting_mrad": float(np.linalg.norm(gt - gb) * scan.wavelength_A * 1e3),
                   "pixels": int(count), "disk_over_background": float(ratio),
                   **{name: float(value) for name, value in zip(model.param_names, p)}}
                  for family, gb, gt, count, ratio, p in zip(disks.family, disks.g_bottom, disks.g_top,
                                                             masks.sum(axis=(1, 2)), disk_over_background,
                                                             fit.params)],
        "fit": {"iterations": len(fit.history), "last_change_A": fit.history[-1] if fit.history else None,
                "residual_rms": float(np.sqrt(np.mean(fit.residual ** 2)))},
    }
    extra: dict[str, np.ndarray] = {"u_rigid_structure": rigid_structure}      # without U₀
    origin = np.zeros(2)
    if found is not None:
        origin = found.origin_A
        extra["origin_A"] = origin
        summary["fit"]["origin"] = {
            "origin_A": [float(v) for v in origin], "residual_rms": found.residual_rms,
            "residual_rms_fixed": found.residual_rms_fixed,
            "runner_up_ratio": found.runner_up_ratio, "n_fits": len(found.fits)}
    if cfg.groundtruth:
        from wse2_4dstem.groundtruth.fields import load_maps

        maps = load_maps(cfg.groundtruth)
        a_2c = maps.meta["structure_info"].get("a_used")
        if a_2c is not None and abs(float(a_2c) - a) > 1e-3 * a:
            warnings.warn(f"lattice constant differs: 4a cell gives {a:.5f} Å, 2c has {a_2c} Å", stacklevel=2)
        theta_2c = float(maps.meta["structure_info"]["theta_actual"])
        if abs(theta_2c - theta) > 1e-6:
            raise ValueError(f"2c structure has θ = {theta_2c}°, the 4a run {theta}°: not the same structure")
        lattice = top_lattice(a, theta)
        references = groundtruth_displacements(maps, xy_structure)
        summary["comparison"] = {}
        for name, reference in references.items():
            aligned, gauge = align_to_reference(u_structure, reference, lattice)
            summary["comparison"][name] = {**compare(aligned, reference, rigid_structure, a), "gauge": gauge}
            # the model's own residual at the reference and at the rigid twist (A, s refitted only):
            # library models take structure-frame U as is; harmonic ones the reference in the fit's
            # gauge (s·U + U₀ ≈ reference → U ≈ s·(reference − U₀)), in the 4a frame
            # (with a free origin at + U₀, which the model's V contains: for a moved origin, d
            # would otherwise get a spurious −U₀. For a wrong tilt, the mean of d really does
            # cancel most of U₀, so these residuals are too high: stored 6+6 scans at 2–10 mrad gave
            # 0.084–0.259 at reference + U₀ and 0.066–0.187 at the reference itself)
            if cfg.model == "library":
                offset = origin[:, None, None]
                at_reference, at_rigid = reference + offset, rigid_structure + offset
            else:
                in_gauge = gauge["sign"] * (reference - np.asarray(gauge["shift_A"])[:, None, None])
                at_reference = np.moveaxis(to_scan_frame(np.moveaxis(in_gauge, 0, -1), scan.frame), -1, 0)
                at_rigid = rigid_scan
            summary["comparison"][name]["residual_at_reference"] = residual_at(intensity, model, at_reference)
            summary["comparison"][name]["residual_at_rigid"] = residual_at(intensity, model, at_rigid)
            extra[f"u_groundtruth__{name}"] = reference
            extra[f"u_aligned__{name}"] = aligned
            if cfg.model == "library":
                absolute, gauge = align_to_reference(u_structure, reference, lattice,
                                                     fit_sign=False, fit_shift=False)
                summary["comparison"][name]["absolute"] = {
                    **compare(absolute, reference, rigid_structure, a), "gauge": gauge}
                extra[f"u_absolute__{name}"] = absolute
    save_fit(run.path("bragg_fit.npz"), scan, disks, intensity, fit, background, u_structure,
             xy_structure, extra=extra, meta=summary)
    run.write_json("summary.json", summary)
    return summary


def save_fit(path: str | Path, scan: ScanData, disks: DiskSet, intensity: np.ndarray,
             fit: FitResult, background: np.ndarray, u_structure: np.ndarray,
             xy_structure: np.ndarray, extra: dict[str, np.ndarray] | None = None,
             meta: dict | None = None) -> Path:
    """``bragg_fit.npz``: see docs/data_contracts.md §4."""
    path = Path(path).with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "x": scan.x, "y": scan.y, "xy_structure": xy_structure,
        "family": np.asarray(disks.family), "g_bottom": disks.g_bottom, "g_top": disks.g_top,
        "intensity": intensity, "background": background, "params": fit.params,
        "u": fit.u, "u_structure": u_structure, "residual": fit.residual,
        "meta": json.dumps(meta or {}, default=float),
    }
    payload.update(extra or {})
    np.savez_compressed(path, **payload)
    return path


def load_fit(path: str | Path) -> dict[str, Any]:
    """`save_fit` output as a dict, ``meta`` parsed."""
    data = np.load(Path(path).with_suffix(".npz"), allow_pickle=False)
    out: dict[str, Any] = {key: data[key] for key in data.files if key != "meta"}
    out["meta"] = json.loads(str(data["meta"]))
    return out
