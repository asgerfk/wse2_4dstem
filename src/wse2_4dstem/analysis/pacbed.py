"""Task 6 — which stacking is where, from 4D-STEM with overlapping disks (10 mrad at 200 kV).

Why. Above λ|g₁₀|/2 (4.4 mrad at 200 kV) the disks of different orders overlap, so Bragg
interferometry (4b) cannot be used. A first look without SiNx (2026-11-29, rigid 6+6, five
registries; scratch scripts, not in the repository) told the stackings apart from patterns
summed over a few neighbouring probe positions. Task 6 tests that on one realistic scan: relaxed
6+6 at 2° on 20 nm SiNx.

Position-averaged pattern (PACBED). Averaged over all probe positions of a unit cell, the
interference between different incident directions cancels, and with it the dependence on focus
and aberrations:

    P(k) = mean over |t| ≤ α of I(k | t)

with I(k | t) the diffraction intensity for a plane wave with incident direction t (angles; k too).
A window of n × n positions averages only part of the unit cell (3 × 3 at 2 Å spans 4 Å). What is
left over is model error. Rule R0 (no SiNx) tests whether it is small enough.

Templates (06a). As in task 4c: the pattern at a probe position is that of the local stack, an
untwisted N+N stack whose top block is shifted by the local registry U (locally-commensurate
approximation; U = 0 is metal over metal, R⁻¹ maps U into the library frame, and a run with
``flipped_about_x`` gets a turned-over stack). Rigid blocks with the relaxed plane heights. Not in
the templates:
- the twist itself. The two blocks' disks are split by θ|g|: 0.3 mrad at {1,0}, ≈ 2 mrad (one
  bin) at 56 mrad. The templates use the frame halfway between the two blocks;
- the relaxation inside the blocks, and the gap that depends on the stacking.

Tilt. One set of plane waves gives every tilt. Shearing the atoms, r → r + z·τ (τ in radians, z
along the beam: what 4a does), is a Galilean transformation of the paraxial equation:
ψ_τ(r, z) = ψ₀(r − zτ, z) times a phase that adds τ to every angle. So

    I_τ(k | t) = I₀(k − τ | t − τ)      P_τ(k) = mean over |t| ≤ α of I₀(k − τ | t − τ)

The library therefore needs incident directions up to α + |τ|max, not one simulation per tilt. The
sign is confirmed by a test against a really sheared stack, not by this derivation alone. A pivot only shifts all probe positions, which position averaging removes.

SiNx. It comes after the flake. Its scattering is treated as incoherent with the flake's: the
flake's pattern is blurred by a radial kernel (an unscattered part plus a diffuse part). The kernel
is fitted to the pattern of bare SiNx at the same α, simulated with ANOTHER membrane seed than the
scan. An experiment would use an empty patch of the membrane instead. Speckle (coherent scattering
in the SiNx) is not modelled; it acts as extra noise.

Fit (06b). The counts of one window in the detector bins follow a multinomial with p_b(U, τ): the
total count carries no information. U is fitted separately for every window, by a grid search over
the lattice cell and then a refinement of the library's Fourier series in U. τ is one 2-vector
for the whole scan and maximises the summed likelihood. Nothing uses the 2c structure, the rigid
twist of the scan positions, or neighbouring windows. Known input: the crystal orientation and θ
(for the frames), the stack, and the plane heights, which come from the relaxation that was scanned
(not a blind test). 2c is used only for scoring (`score`).

Rules. Approved by the user on 2026-11-29, before any result: see `StackingRules`. Don't change
them to fit the results.
"""
from __future__ import annotations

import json
import math
import os
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from wse2_4dstem.analysis import bragg_interferometry as bi
from wse2_4dstem.analysis import bragg_library as bl
from wse2_4dstem.sim.moire import MembraneConfig

if TYPE_CHECKING:
    from wse2_4dstem.groundtruth.fields import GroundTruthMaps
    from wse2_4dstem.runs import Run

PACBED_LIBRARY_SCHEMA_VERSION = 1
STACKING_MAP_SCHEMA_VERSION = 1
STACKINGS = ("AA", "domain_1", "domain_2")       # U = 0, (a1 + a2)/3, 2(a1 + a2)/3 (parallel interface)


# --- configs -------------------------------------------------------------------------------------

@dataclass
class BinConfig:
    """Square detector bins, centred on the beam. One set for the templates and the scan."""
    size_mrad: float = 2.0
    max_angle_mrad: float = 56.0       # bins whose centre is inside. At 56 mrad the two blocks'
                                       # disks are ≈ 2 mrad apart (2° twist). Must be below the
                                       # scan's detector.max_angle_mrad (60)


@dataclass
class BareMembraneConfig:
    """Bare SiNx for the blur kernel: an independent slab, never the scan's own."""
    membrane: MembraneConfig = field(default_factory=lambda: MembraneConfig(seed=1))
    cell_A: list[float] = field(default_factory=lambda: [60.0, 60.0])
    positions: list[int] = field(default_factory=lambda: [6, 6])      # probe positions averaged


@dataclass
class PacbedLibraryConfig:
    """Config for scripts/06a_pacbed_library.py."""
    run: str = ""                      # 4a run: stack, frame flip, energy, α, potential, structure
    shifts: int = 12                   # 12 × 12 registries over the lattice cell
    repeats: list[int] = field(default_factory=lambda: [8, 5])   # a × √3a cells: 26 × 28 Å, so
                                       # angles are sampled every ≈ 0.9 mrad
    tilt_max_mrad: float = 6.0         # tilt box [−max, max]² (library frame). S3 has 5 mrad; a larger
                                       # box costs ∝ (α + √2·max)²
    tilt_points: int = 5               # Chebyshev nodes per tilt axis (cheap: the same plane waves)
    n_frozen_phonons: int = 4          # as the first look, but with 5× the cell area
    phonon_seed: int = 1               # must differ from the scan's potential.seed (checked)
    bins: BinConfig = field(default_factory=BinConfig)
    bare_membrane: BareMembraneConfig = field(default_factory=BareMembraneConfig)


@dataclass
class StackingRules:
    """The approved rules (2026-11-29, before any result). Every noise seed must pass."""
    control_median_error_A: float = 0.5       # R0, scan without SiNx: median registry error ≤ this
    clear_radius_A: float = 0.6               # R1: windows whose true U is this close to one of
                                              # STACKINGS (the nearest one is its true label)
    min_right: float = 0.90                   # R1: fraction of those windows with the right label
    min_right_each: float = 0.80              # R1: and of each label separately
    max_error_over_reconstruction: float = 0.5  # R2, "measures relaxation": the aligned error …
    min_correlation: float = 0.8              # … and the correlation with 2c. "Better than the rigid
                                              # twist" is an aligned error/reconstruction < 1
                                              # (< 0.256 Å rms for this structure)
    tilt_tolerance_mrad: float = 1.0          # R3: |fitted − true tilt| (a vector), and R1 still holds


@dataclass
class StackingMapConfig:
    """Config for scripts/06b_stacking_map.py."""
    run: str = ""                      # 4a run (patterns.zarr, summary.json, run.json)
    library: str = ""                  # 6a run directory
    groundtruth: str = ""              # 2c groundtruth.npz: only for scoring; "" → no score
    window: int = 3                    # n × n neighbouring positions are summed
    dose_e: float | None = 1.0e4       # electrons per position; None → noise-free (extra information)
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])   # one map per seed
    membrane_blur: bool | None = None  # None → on if the scan has a membrane with thickness > 0
    fit_tilt: bool = True              # one tilt for the whole scan; False → `tilt_mrad` is fixed
    tilt_mrad: list[float] = field(default_factory=lambda: [0.0, 0.0])  # 4a frame: fixed value or start
    registry_grid: int = 36            # grid points per lattice direction before the refinement
    registry_tolerance_A: float = 0.01
    tilt_grid: int = 9                 # grid points per tilt axis before the refinement
    tilt_tolerance_mrad: float = 0.05
    rules: StackingRules = field(default_factory=StackingRules)


# --- data ----------------------------------------------------------------------------------------

@dataclass
class DetectorBins:
    """Bins of `BinConfig`, axes along x and y of the library frame."""
    centres_mrad: np.ndarray           # (n_bins, 2)
    size_mrad: float


@dataclass
class PacbedLibrary:
    """Data contract §7."""
    intensity: np.ndarray              # (s, s, T, T, n_bins) flake only, fraction of the incident beam
    shifts_fractional: np.ndarray      # (s, s, 2), as in 4c
    tilt_nodes_mrad: np.ndarray        # (T,) Chebyshev nodes; axes 2 and 3 are τ_x and τ_y (library frame)
    bins: DetectorBins
    bare_membrane: np.ndarray          # (n_bins,) bare SiNx at the same α, fraction of the beam
    probe_disk: np.ndarray             # (n_bins,) the same α without any sample
    a_A: float
    meta: dict[str, Any]               # source 4a run, stack, flipped, energy, α, θ, config, schema


@dataclass
class MembraneKernel:
    """Radial blur: an unscattered fraction plus a diffuse part, constant in rings."""
    unscattered: float
    ring_edges_mrad: np.ndarray        # (R + 1,)
    ring_weights: np.ndarray           # (R,) ≥ 0, scattered fraction of the beam per ring; with the
                                       # unscattered part they add up to ≤ 1 (the rest leaves the detector)
    fit_residual: float                # rms of the fit to the bare-SiNx pattern / its rms


@dataclass
class StackingFit:
    """One map (one noise seed)."""
    u: np.ndarray                      # (2, nx − n + 1, ny − n + 1) Å, structure frame, in the cell
                                       # around 0: the registry of each window
    tilt_mrad: np.ndarray              # (2,) 4a frame
    log_likelihood: np.ndarray         # per window, per electron
    runner_up_gap: np.ndarray          # per window: log-likelihood per electron of the best minus
                                       # the second-best local maximum (near 0: ambiguous)
    seed: int | None                   # None → noise-free


# --- detector bins and frames (shared with 06b) -----------------------------------------

def detector_bins(cfg: BinConfig) -> DetectorBins:
    """Square bins with one centred on the beam; those whose centre is within max_angle_mrad."""
    n = int(math.ceil(cfg.max_angle_mrad / cfg.size_mrad))
    axis = cfg.size_mrad * np.arange(-n, n + 1)
    centres = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
    inside = np.hypot(centres[:, 0], centres[:, 1]) <= cfg.max_angle_mrad + 1e-9
    return DetectorBins(centres_mrad=centres[inside], size_mrad=float(cfg.size_mrad))


def scan_to_library_frame(angles_mrad: np.ndarray, frame: dict[str, Any], theta_deg: float) -> np.ndarray:
    """4a-frame vectors (…, 2) → the template frame: `bi.to_structure`, the 4c mirror for
    ``flipped_about_x``, then a rotation by −θ/2 (the frame halfway between the blocks; the
    sign follows the mirror). Used for both detector pixels and tilts, so they can't disagree."""
    vectors = bi.to_structure(angles_mrad, frame)
    half = -0.5 * float(theta_deg)
    if frame.get("flipped_about_x"):
        vectors[..., 1] = -vectors[..., 1]
        half = -half                                     # the mirror turns the twist the other way
    return vectors @ bi.rotation(half).T


def bin_scan(patterns: np.ndarray, kx: np.ndarray, ky: np.ndarray, wavelength_A: float,
             frame: dict[str, Any], theta_deg: float, bins: DetectorBins) -> np.ndarray:
    """(nx, ny, n_bins) scan patterns summed in the bins, as fractions of the incident beam.
    Each scan pixel (0.27 × 0.15 mrad) goes to the bin that contains its centre. Pixels outside
    all bins are dropped. At the real scan's pixel size and frame, this gives each bin's area to
    0.8 % (standard deviation; the worst bin is 4.5 % low)."""
    from scipy.sparse import csr_matrix

    x, y = [1e3 * float(wavelength_A) * np.asarray(k, float) for k in (kx, ky)]
    angles = np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1).reshape(-1, 2)
    pixel = np.rint(scan_to_library_frame(angles, frame, theta_deg) / bins.size_mrad).astype(int)
    index = np.rint(bins.centres_mrad / bins.size_mrad).astype(int)
    n = int(np.abs(index).max())
    lookup = np.full((2 * n + 1, 2 * n + 1), -1)
    lookup[index[:, 0] + n, index[:, 1] + n] = np.arange(len(index))
    inside = np.all(np.abs(pixel) <= n, axis=1)
    owner = np.full(len(pixel), -1)
    owner[inside] = lookup[pixel[inside, 0] + n, pixel[inside, 1] + n]
    used = np.flatnonzero(owner >= 0)
    collect = csr_matrix((np.ones(len(used)), (owner[used], used)), shape=(len(index), len(pixel)))
    return np.stack([(collect @ row.reshape(len(row), -1).T.astype(float)).T for row in patterns])


def bin_template(pattern: np.ndarray, kx: np.ndarray, ky: np.ndarray, wavelength_A: float,
                 bins: DetectorBins) -> np.ndarray:
    """(n_bins,) template pattern integrated over the bins. Template pixels (≈ 0.9 mrad) are
    not much smaller than the bins, so each pixel's intensity is shared between bins by overlap
    area. Assigning whole pixels would make a false bin-to-bin pattern that depends on the cell
    size. The total inside the bins is conserved."""
    scale = 1e3 * float(wavelength_A)
    return _bin_pixels(pattern, scale * np.asarray(kx, float), scale * np.asarray(ky, float), bins)


def _bin_pixels(pattern: np.ndarray, x_mrad: np.ndarray, y_mrad: np.ndarray, bins: DetectorBins,
                size_mrad: np.ndarray | None = None) -> np.ndarray:
    """`bin_template` with the pixel centres in mrad. The overlap area is a product of x and y.
    `size_mrad`: the (x, y) size over which each pixel's intensity is spread; None → the pixel spacing."""
    if size_mrad is None:
        size_mrad = np.array([x_mrad[1] - x_mrad[0], y_mrad[1] - y_mrad[0]])
    index = np.rint(bins.centres_mrad / bins.size_mrad).astype(int)
    n = int(np.abs(index).max())
    edges = bins.size_mrad * (np.arange(-n, n + 2) - 0.5)

    def shares(centres: np.ndarray, width: float) -> np.ndarray:   # (2n + 1, pixels): fraction of each pixel
        low, high = centres - width / 2, centres + width / 2
        overlap = np.minimum(high, edges[1:, None]) - np.maximum(low, edges[:-1, None])
        return np.clip(overlap, 0.0, None) / width

    binned = shares(x_mrad, size_mrad[0]) @ np.asarray(pattern, float) @ shares(y_mrad, size_mrad[1]).T
    return binned[index[:, 0] + n, index[:, 1] + n]


def aperture_weights(angles_mrad: np.ndarray, spacing_mrad: np.ndarray, semiangle_mrad: float,
                     samples: int = 33) -> np.ndarray:
    """(n,) fraction of each grid cell (centres `angles_mrad`, size `spacing_mrad`) inside the
    aperture, from samples² points per cell."""
    offsets = (np.arange(samples) + 0.5) / samples - 0.5
    ox, oy = [(float(d) * o).ravel() for d, o in zip(spacing_mrad, np.meshgrid(offsets, offsets, indexing="ij"))]
    angles = np.asarray(angles_mrad, float)
    radius2 = (angles[:, :1] + ox) ** 2 + (angles[:, 1:] + oy) ** 2
    return np.mean(radius2 <= float(semiangle_mrad) ** 2, axis=1)


def incident_directions(spacing_mrad: np.ndarray, semiangle_mrad: float, tilts_mrad: np.ndarray) -> np.ndarray:
    """(n, 2) grid directions t (mrad) that `tilted_pacbed` gives a weight for any of the tilts."""
    spacing, tilts = np.asarray(spacing_mrad, float), np.atleast_2d(np.asarray(tilts_mrad, float))
    reach = semiangle_mrad + np.abs(tilts).max(axis=0) + spacing
    axes = [d * np.arange(-math.ceil(r / d), math.ceil(r / d) + 1) for d, r in zip(spacing, reach)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 2)
    used = np.zeros(len(grid), bool)
    for tilt in tilts:
        used |= aperture_weights(grid + tilt, spacing, semiangle_mrad) > 0
    return grid[used]


def plane_wave_intensities(stack, material, potential, energy_eV: float, incident_mrad: np.ndarray,
                           max_angle_mrad: float, batch: int = 32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(I₀ (n_waves, nkx, nky), kx, ky in 1/Å): phonon-averaged patterns of plane waves that enter
    along `incident_mrad` (on the cell's reciprocal grid), each a fraction of its own intensity.

    Each frozen-phonon configuration gets its own potential and multislice. abTEM 1.0.9 can't do
    several at once here: ``Potential.build(lazy=False)`` writes every configuration to index 0 and
    leaves the others empty, and `multislice` with an already built potential starts each
    configuration from the previous one's exit wave. Either way the result is wrong without an error.
    A lazy build of one configuration at a time avoids both."""
    from abtem.core.axes import OrdinalAxis
    from abtem.core.backend import get_array_module
    from abtem.core.energy import energy2wavelength
    from abtem.potentials.iam import PotentialArray
    from abtem.prism.utils import plane_waves
    from abtem.waves import Waves

    from wse2_4dstem.sim.potential import build_potential

    lazy = build_potential(stack, potential, material).build(lazy=True)
    vectors = np.asarray(incident_mrad, float) * 1e-3 / energy2wavelength(float(energy_eV))
    periods = vectors * np.asarray(lazy.extent)
    if np.abs(periods - np.rint(periods)).max() > 1e-3:
        raise ValueError("incident directions must be on the cell's reciprocal grid")
    arrays = [lazy.array] if lazy.array.ndim == 3 else [lazy.array[c] for c in range(lazy.array.shape[0])]
    if len(arrays) != max(1, int(potential.n_frozen_phonons)):
        raise RuntimeError(f"{len(arrays)} potentials for {potential.n_frozen_phonons} phonon configurations")
    total = None
    for array in arrays:
        built = PotentialArray(array.compute(), slice_thickness=lazy.slice_thickness, extent=lazy.extent)
        xp = get_array_module(built.array)
        result = []
        for start in range(0, len(vectors), batch):
            part = xp.asarray(vectors[start:start + batch], dtype=xp.float32)
            waves = Waves(plane_waves(part, built.extent, built.gpts) / float(np.prod(built.gpts)),
                          energy=float(energy_eV), extent=built.extent,
                          ensemble_axes_metadata=[OrdinalAxis(values=tuple(range(len(part))))])
            patterns = waves.multislice(built).diffraction_patterns(max_angle=float(max_angle_mrad))
            patterns = patterns.compute().to_cpu()
            if len(patterns.shape) != 3 or patterns.shape[0] != len(part):
                raise RuntimeError(f"unexpected pattern axes {patterns.shape} for {len(part)} waves")
            result.append(np.asarray(patterns.array, np.float32))
        stacked = np.concatenate(result)
        total = stacked if total is None else total + stacked
    kx, ky = [np.asarray(c, float) for c in patterns.coordinates[-2:]]
    return total / np.float32(len(arrays)), kx, ky


# --- template library ------------------------------------------------------------------

def tilted_pacbed(exit_intensity: np.ndarray, incident_mrad: np.ndarray, kx: np.ndarray, ky: np.ndarray,
                  wavelength_A: float, semiangle_mrad: float, tilts_mrad: np.ndarray,
                  bins: DetectorBins, subcells: int = 4) -> np.ndarray:
    """(n_tilts, n_bins) P_τ in the bins, from plane-wave patterns of the UNTILTED stack:
    `exit_intensity` (n_waves, nkx, nky) = I₀(k | t), `incident_mrad` (n_waves, 2) = t.

    For each τ: the waves with |t + τ| ≤ α (t is the direction seen by the untilted crystal, so
    the beam's own direction is t + τ), each with its pattern shifted by +τ (module docstring),
    averaged. A wave stands for all directions in its grid cell, and scattering moves them together.
    So each cell is split into subcells² parts. Each part is weighted by how much of it is inside the
    aperture, and its intensity goes to the bins at its own position. Spreading an edge cell's
    intensity over the whole pixel instead puts some of it outside the disks: about 1 % error with
    the planned cell (sum of |difference| / sum), against 0.1–0.3 % with 4 × 4 parts. That includes the
    reference's own error: about 0.2 % at zero tilt on a 6 × 4 cell, because 4 × 6 probe positions
    don't average perfectly. With positions over the whole cell and the same aperture weights, the
    agreement is better than 1e-6. The parts cost no extra simulations. The aperture has a sharp edge. abTEM's probe edge is about one scan pixel wide in
    amplitude, so the scan differs slightly from the templates there.
    Raises if the waves don't reach α + |τ|, or if the shifted patterns don't cover the bins."""
    scale = 1e3 * float(wavelength_A)
    x, y = scale * np.asarray(kx, float), scale * np.asarray(ky, float)
    spacing = np.array([x[1] - x[0], y[1] - y[0]])       # waves and pixels share the cell's grid
    edge = np.abs(bins.centres_mrad).max() + bins.size_mrad / 2
    reach = np.array([min(-x[0], x[-1]), min(-y[0], y[-1])]) + spacing / 2
    incident = np.asarray(incident_mrad, float)
    part = spacing / subcells
    steps = (np.arange(subcells) + 0.5) / subcells - 0.5
    offsets = np.stack(np.meshgrid(steps, steps, indexing="ij"), axis=-1).reshape(-1, 2) * spacing
    samples = math.ceil(33 / subcells)                   # the edge is as fine for any number of parts
    expected = math.pi * float(semiangle_mrad) ** 2 / float(np.prod(part))
    rows = []
    for tilt in np.atleast_2d(np.asarray(tilts_mrad, float)):
        if np.any(reach - np.abs(tilt) < edge - 1e-6):
            raise ValueError(f"the patterns reach {reach.round(2)} mrad; tilt {tilt} mrad and bins out to "
                             f"{edge} mrad need more")
        weights = np.array([aperture_weights(incident + tilt + offset, part, semiangle_mrad, samples)
                            for offset in offsets])                              # (subcells², n_waves)
        total = weights.sum()
        summed = np.tensordot(weights.astype(exit_intensity.dtype), exit_intensity, axes=1)
        binned = np.zeros(len(bins.centres_mrad))
        for offset, pattern in zip(offsets, summed):
            binned += _bin_pixels(pattern, x + tilt[0] + offset[0], y + tilt[1] + offset[1], bins, part)
        if abs(total / expected - 1.0) > 5e-3:
            raise ValueError(f"the plane waves don't fill the aperture at tilt {tilt} mrad: they must "
                             f"reach α + |τ| (covered {total / expected:.3f} of it)")
        rows.append(binned / total)
    return np.array(rows)


def _read_source(cfg: PacbedLibraryConfig) -> dict[str, Any]:
    """`bragg_library._read_source` (it only needs ``run`` and ``n_frozen_phonons``) with the
    templates' phonon seed and the relaxed plane heights (``vertical`` and ``vertical_record``).
    Raises if a seed is shared with the scan, if the bare SiNx isn't the scan's kind of membrane,
    or if the recorded relaxed structure isn't found here."""
    from wse2_4dstem.config import from_dict
    from wse2_4dstem.storage import load_json

    source = bl._read_source(cfg)
    if source["potential"].seed == int(cfg.phonon_seed):
        raise ValueError(f"phonon_seed {cfg.phonon_seed} is the scan's potential.seed; use another one")
    source["potential"].seed = int(cfg.phonon_seed)
    recorded = load_json(Path(cfg.run) / "run.json")["config"].get("membrane")
    if recorded is not None:
        scan, bare = from_dict(MembraneConfig, dict(recorded)), cfg.bare_membrane.membrane
        if scan.seed == bare.seed:
            raise ValueError(f"bare_membrane.membrane.seed {bare.seed} is the scan's membrane seed; use another one")
        if scan.thickness_A > 0:
            different = [key for key in ("thickness_A", "density_g_cm3", "composition", "min_distance_A", "dw_sigmas_A")
                         if getattr(scan, key) != getattr(bare, key)]
            if different:
                raise ValueError(f"the bare membrane differs from the scan's in {', '.join(different)}")
    try:
        source["vertical"], source["vertical_record"] = bl.vertical_profile(
            bl.VerticalConfig(source="relaxed"), source)
    except FileNotFoundError:
        raise FileNotFoundError(f"the 4a run's relaxed structure {source['structure']} is not here: run 6a on "
                                "the machine where that path exists (the plane heights come from it)") from None
    return source


def _template_plan(cfg: PacbedLibraryConfig, source: dict[str, Any]) -> dict[str, Any]:
    """What every registry shares: bins, tilt nodes, the (T², 2) tilts (τ_x slowest), the plane
    waves they need and the largest detector angle (bins plus tilt, with a margin of two pixels)."""
    from abtem.core.energy import energy2wavelength

    wavelength = energy2wavelength(source["energy_eV"])
    bins = detector_bins(cfg.bins)
    nodes = bl.depth_nodes(float(cfg.tilt_max_mrad), int(cfg.tilt_points))     # Chebyshev nodes, as in 4c
    tilts = np.stack(np.meshgrid(nodes, nodes, indexing="ij"), axis=-1).reshape(-1, 2)
    cell = source["a_A"] * np.array([cfg.repeats[0], cfg.repeats[1] * math.sqrt(3.0)])
    spacing = 1e3 * wavelength / cell
    edge = np.abs(bins.centres_mrad).max() + bins.size_mrad / 2
    return {"wavelength_A": wavelength, "bins": bins, "nodes": nodes, "tilts": tilts, "spacing_mrad": spacing,
            "incident_mrad": incident_directions(spacing, source["semiangle_mrad"], tilts),
            "max_angle_mrad": float(edge + np.abs(nodes).max() + 2 * spacing.max())}


def estimate_cost(cfg: PacbedLibraryConfig) -> dict[str, Any]:
    """What --dry-run prints: registries, tilts, plane waves per registry (only the directions some
    tilt node uses: `incident_directions`), gpts, slices, multislice passes (registries × waves ×
    phonons), bins and the library size, and the same for the bare SiNx. Seconds per pass must be
    measured on the GPU first (``--set shifts=1`` builds one registry and prints its time)."""
    from wse2_4dstem.sim.moire import VACUUM_A
    from wse2_4dstem.sim.potential import atomic_plane_slices

    source = _read_source(cfg)
    plan = _template_plan(cfg, source)
    potential, bare = source["potential"], cfg.bare_membrane
    stack = bl.shifted_stack(source["info"], source["a_A"], np.zeros(2), cfg.repeats, source["flipped"],
                             source["vertical"])
    cell = np.diag(np.asarray(stack.cell))
    if potential.slicing == "atomic_planes":
        n_slices = len(atomic_plane_slices(stack))
    else:
        n_slices = int(math.ceil(float(cell[2]) / float(potential.slicing)))
    waves, phonons, registries = len(plan["incident_mrad"]), int(potential.n_frozen_phonons), cfg.shifts ** 2
    n_bins = len(plan["bins"].centres_mrad)
    cost = {"atoms_per_registry": len(stack), "cell_A": [round(float(v), 2) for v in cell],
            "potential_gpts": [int(math.ceil(v / potential.sampling_A)) for v in cell[:2]], "n_slices": n_slices,
            "pixel_mrad": [round(float(v), 3) for v in plan["spacing_mrad"]],
            "max_angle_mrad": round(plan["max_angle_mrad"], 1),
            "registries": registries, "tilts": len(plan["tilts"]), "plane_waves": waves, "frozen_phonons": phonons,
            "multislice_passes": registries * waves * phonons, "bins": n_bins,
            "library_MB": round(registries * len(plan["tilts"]) * n_bins * 8 / 1e6, 1),
            "bare_gpts": [int(math.ceil(v / potential.sampling_A)) for v in bare.cell_A],
            "bare_passes": int(np.prod(bare.positions)) * phonons}
    if potential.slicing != "atomic_planes":
        cost["bare_slices"] = int(math.ceil((bare.membrane.thickness_A + 2 * VACUUM_A) / float(potential.slicing)))
    return cost


def build_library(cfg: PacbedLibraryConfig, run: "Run") -> PacbedLibrary:
    """Templates for every registry and tilt node, plus the bare SiNx pattern.

    Per registry: the 4c stack (`bragg_library.shifted_stack` with the relaxed plane heights),
    plane waves in the directions some tilt node uses, frozen-phonon-averaged intensities,
    `tilted_pacbed`. The same phonon seed is used for every registry. The 4D plane-wave data are
    never stored. The bare SiNx comes first. ``pacbed_library.npz`` is written after it and after
    every row of registries (to a temporary file first, so an interruption can't damage it), and
    a build resumes from the first missing row (as in 4c), only with exactly the same settings.
    Raises if phonon_seed equals the scan's potential.seed, or if the bare membrane's seed equals
    the scan's membrane seed (`_read_source`)."""
    from wse2_4dstem.config import to_dict
    from wse2_4dstem.materials import load_material
    from wse2_4dstem.structures.layers import lattice_vectors

    source = _read_source(cfg)
    plan = _template_plan(cfg, source)
    a, info, bins = source["a_A"], source["info"], plan["bins"]
    material = load_material(info.get("material", "wse2"))
    meta = {"schema_version": PACBED_LIBRARY_SCHEMA_VERSION, "run": str(cfg.run), "structure_info": info,
            "theta_deg": float(info["theta_actual"]), "flipped": source["flipped"], "energy_eV": source["energy_eV"],
            "semiangle_mrad": source["semiangle_mrad"], "potential": to_dict(source["potential"]),
            "vertical": source["vertical_record"], "config": to_dict(cfg)}
    grid, nodes = bl.library_shift_grid(cfg.shifts), plan["nodes"]
    path = run.path("pacbed_library.npz")
    if path.exists():
        library = _read_library(path)
        _check_same_build(library.meta, meta, path)
    else:
        started = time.perf_counter()
        bare, probe = bare_membrane_pattern(cfg.bare_membrane, source, bins)
        shape = (cfg.shifts, cfg.shifts, len(nodes), len(nodes), len(bins.centres_mrad))
        library = PacbedLibrary(intensity=np.full(shape, np.nan), shifts_fractional=grid, tilt_nodes_mrad=nodes,
                                bins=bins, bare_membrane=bare, probe_disk=probe, a_A=a, meta=meta)
        save_library(library, path)
        print(f"[6a] bare SiNx ({time.perf_counter() - started:.0f} s)", flush=True)
    basis = lattice_vectors(a)
    for row in range(cfg.shifts):
        if np.isfinite(library.intensity[row]).all():
            continue
        started = time.perf_counter()
        for column in range(cfg.shifts):
            stack = bl.shifted_stack(info, a, grid[row, column] @ basis, cfg.repeats, source["flipped"],
                                     source["vertical"])
            waves, kx, ky = plane_wave_intensities(stack, material, source["potential"], source["energy_eV"],
                                                   plan["incident_mrad"], plan["max_angle_mrad"])
            templates = tilted_pacbed(waves, plan["incident_mrad"], kx, ky, plan["wavelength_A"],
                                      source["semiangle_mrad"], plan["tilts"], bins)
            library.intensity[row, column] = templates.reshape(library.intensity.shape[2:])
        save_library(library, path)
        print(f"[6a] row {row + 1}/{cfg.shifts} ({time.perf_counter() - started:.0f} s)", flush=True)
    return library


def _check_same_build(previous: dict[str, Any], meta: dict[str, Any], path: Path) -> None:
    """Raise unless an unfinished library was made with the same settings. The heights are compared
    with `bl._same_heights`: their last digits can depend on the NumPy version."""
    old, new = [json.loads(json.dumps(m, default=float)) for m in (previous, meta)]
    same_heights = bl._same_heights(old.pop("vertical", None), new.pop("vertical", None))
    different = [key for key in sorted(set(old) | set(new)) if old.get(key) != new.get(key)]
    if not same_heights:
        different.append("vertical")
    if different:
        raise ValueError(f"{path} was built with other settings ({', '.join(different)}); start a new run")


def bare_membrane_pattern(cfg: BareMembraneConfig, source: dict[str, Any],
                          bins: DetectorBins) -> tuple[np.ndarray, np.ndarray]:
    """(bare, probe), each (n_bins,): the pattern of bare SiNx at the scan's α, energy and potential
    settings (phonons and seed as the templates), averaged over probe positions spread evenly over
    the cell and over phonons, and the probe's own pattern without a sample. Both are fractions of
    the incident beam and use the same abTEM probe and cell. That way the kernel fitted to the
    pair describes only the SiNx, not a difference between two aperture edges."""
    import abtem
    from abtem.core.energy import energy2wavelength

    from wse2_4dstem.sim.moire import VACUUM_A, amorphous_membrane
    from wse2_4dstem.sim.potential import build_potential

    membrane, cell = cfg.membrane, np.asarray(cfg.cell_A, float)
    slab = amorphous_membrane(np.diag(cell), membrane, VACUUM_A + membrane.thickness_A)
    slab.set_cell(np.diag([*cell, membrane.thickness_A + 2 * VACUUM_A]))
    slab.pbc = True
    sigmas = _MembraneSigmas(dict(membrane.dw_sigmas_A))
    potential = build_potential(slab, source["potential"], sigmas)
    probe = abtem.Probe(energy=source["energy_eV"], semiangle_cutoff=source["semiangle_mrad"])
    probe.grid.match(potential)
    max_angle = float(np.abs(bins.centres_mrad).max() + bins.size_mrad)
    scan = abtem.GridScan(start=(0, 0), end=tuple(float(v) for v in cell), gpts=tuple(int(n) for n in cfg.positions))
    patterns = probe.scan(potential, scan=scan, detectors=abtem.PixelatedDetector(max_angle=max_angle))
    patterns = patterns.compute().to_cpu()
    while len(patterns.shape) > 4:                       # frozen phonons (see CLAUDE.md)
        patterns = patterns.mean(0)
    empty = probe.build(scan=(0.0, 0.0), lazy=False).diffraction_patterns(max_angle=max_angle).to_cpu()
    wavelength = energy2wavelength(source["energy_eV"])

    def binned(pattern, measurement) -> np.ndarray:
        kx, ky = [np.asarray(c, float) for c in measurement.coordinates[-2:]]
        return bin_template(pattern, kx, ky, wavelength, bins)

    return (binned(np.asarray(patterns.array, float).mean((0, 1)), patterns),
            binned(np.squeeze(np.asarray(empty.array, float)), empty))


@dataclass
class _MembraneSigmas:
    """Stands in for a Material in `build_potential`: a bare membrane has no flake atoms."""
    values: dict[str, float]

    def sigmas(self) -> dict[str, float]:
        return self.values


def save_library(library: PacbedLibrary, path: "str | Path") -> "Path":
    """``pacbed_library.npz`` (data contract §7), replaced in one step."""
    path = Path(path).with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + "_writing.npz")
    np.savez_compressed(temporary, intensity=library.intensity, shifts_fractional=library.shifts_fractional,
                        tilt_nodes_mrad=library.tilt_nodes_mrad, bin_centres_mrad=library.bins.centres_mrad,
                        bin_size_mrad=library.bins.size_mrad, bare_membrane=library.bare_membrane,
                        probe_disk=library.probe_disk, a_A=library.a_A, meta=json.dumps(library.meta, default=float))
    os.replace(temporary, path)
    return path


def load_library(path: "str | Path") -> PacbedLibrary:
    """A library from ``pacbed_library.npz`` or its run directory. Raises if it is incomplete."""
    library = _read_library(path)
    if not np.isfinite(library.intensity).all():
        missing = int(np.sum(~np.isfinite(library.intensity).all(axis=(2, 3, 4))))
        raise ValueError(f"{path} is incomplete: {missing} registries are missing (resume its build)")
    return library


def _read_library(path: "str | Path") -> PacbedLibrary:
    path = Path(path)
    if path.is_dir():
        path = path / "pacbed_library.npz"
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        if meta.get("schema_version") != PACBED_LIBRARY_SCHEMA_VERSION:
            raise ValueError(f"{path} has schema version {meta.get('schema_version')}, "
                             f"expected {PACBED_LIBRARY_SCHEMA_VERSION}")
        return PacbedLibrary(intensity=data["intensity"], shifts_fractional=data["shifts_fractional"],
                             tilt_nodes_mrad=data["tilt_nodes_mrad"],
                             bins=DetectorBins(centres_mrad=data["bin_centres_mrad"],
                                               size_mrad=float(data["bin_size_mrad"])),
                             bare_membrane=data["bare_membrane"], probe_disk=data["probe_disk"],
                             a_A=float(data["a_A"]), meta=meta)


# --- SiNx blur -----------------------------------------------------------------------------------

def _ring_matrix(bins: DetectorBins, edges_mrad: np.ndarray, ring: int) -> np.ndarray:
    """(n_bins, n_bins) share of an electron in bin column that ring `ring` scatters into bin row:
    1 / (number of bin offsets in the ring). Offsets that leave the bins are lost."""
    index = np.rint(bins.centres_mrad / bins.size_mrad).astype(int)
    low, high = edges_mrad[ring], edges_mrad[ring + 1]
    reach = int(math.ceil(high / bins.size_mrad))
    steps = bins.size_mrad * np.arange(-reach, reach + 1)
    offsets = np.hypot(steps[:, None], steps[None, :])
    count = int(np.count_nonzero((offsets >= low) & (offsets < high)))
    if not count:
        raise ValueError(f"kernel ring {low:.2f}–{high:.2f} mrad is narrower than the {bins.size_mrad} mrad bins")
    difference = bins.size_mrad * (index[:, None, :] - index[None, :, :])
    distance = np.hypot(difference[..., 0], difference[..., 1])
    return ((distance >= low) & (distance < high)) / count


def fit_membrane_kernel(bare: np.ndarray, probe_disk: np.ndarray, bins: DetectorBins,
                        n_rings: int = 12) -> MembraneKernel:
    """The kernel whose blur of `probe_disk` best matches `bare` (non-negative least squares).
    Uses only what an experiment would have: an empty-membrane pattern and the probe.

    The rings have equal widths, from half a bin (scattering within a bin can't be told from no
    scattering) to the largest bin radius. Scattering further than that is left out."""
    from scipy.optimize import nnls

    bare, probe_disk = np.asarray(bare, float), np.asarray(probe_disk, float)
    outer = float(np.hypot(*bins.centres_mrad.T).max()) + bins.size_mrad / 2
    edges = np.linspace(bins.size_mrad / 2, outer, int(n_rings) + 1)
    columns = [probe_disk] + [_ring_matrix(bins, edges, ring) @ probe_disk for ring in range(int(n_rings))]
    matrix = np.stack(columns, axis=1)
    weights, _ = nnls(matrix, bare)
    total = float(weights.sum())
    if total > 1.01:
        raise ValueError(f"the SiNx kernel adds up to {total:.3f} of the beam: more electrons than came in")
    if total > 1.0:
        weights = weights / total                        # rounding and phonon noise only
    residual = matrix @ weights - bare
    return MembraneKernel(unscattered=float(weights[0]), ring_edges_mrad=edges, ring_weights=weights[1:],
                          fit_residual=float(np.sqrt(np.mean(residual ** 2) / np.mean(bare ** 2))))


def blur(templates: np.ndarray, kernel: MembraneKernel, bins: DetectorBins) -> np.ndarray:
    """(…, n_bins) templates blurred by the kernel. Intensity scattered in from outside the bins is
    missing (the templates stop there), so the outer bins are less reliable."""
    matrix = kernel.unscattered * np.eye(len(bins.centres_mrad))
    for ring, weight in enumerate(kernel.ring_weights):
        if weight > 0:
            matrix += weight * _ring_matrix(bins, kernel.ring_edges_mrad, ring)
    return np.asarray(templates, float) @ matrix.T


# --- fit --------------------------------------------------------------------------------------------

class TemplateModel:
    """p_b(U, τ): the (blurred) templates as a Fourier series in the registry and a Chebyshev series
    in the tilt, clipped to ≥ 1e-9 and normalised over the bins. U in the structure frame, τ in the
    4a frame; both are mapped with the same functions as the scan."""

    def __init__(self, library: PacbedLibrary, frame: dict[str, Any], theta_deg: float,
                 kernel: MembraneKernel | None):
        from numpy.polynomial import chebyshev

        from wse2_4dstem.structures.layers import lattice_vectors

        values = np.asarray(library.intensity, float)                          # (s, s, T, T, n_bins)
        if not np.isfinite(values).all():
            raise ValueError("the library is incomplete")
        if kernel is not None:
            values = blur(values, kernel, library.bins)
        s, t = values.shape[0], values.shape[2]
        self.tilt_max_mrad = float(np.abs(library.tilt_nodes_mrad).max() / math.cos(math.pi / (2 * t)))
        inverse = np.linalg.inv(chebyshev.chebvander(library.tilt_nodes_mrad / self.tilt_max_mrad, t - 1))
        fourier = np.fft.fft2(values, axes=(0, 1)) / s ** 2
        self._coefficients = np.einsum("pk,ql,ijkln->pqijn", inverse, inverse, fourier,
                                       optimize=True).reshape(t, t, s * s, -1)
        frequencies = np.rint(np.fft.fftfreq(s, d=1.0 / s))
        self._modes = np.stack(np.meshgrid(frequencies, frequencies, indexing="ij"), axis=-1).reshape(-1, 2)
        basis = lattice_vectors(library.a_A)
        self._to_fractional = bi.rotation(-theta_deg).T @ np.linalg.inv(basis)      # f = U · F (4c: R⁻¹U)
        self.lattice = bi.top_lattice(library.a_A, theta_deg)                       # U is periodic in these
        self._tilt_matrix = scan_to_library_frame(np.eye(2), frame, theta_deg)      # τ_library = τ_4a · M
        self._cached: tuple[tuple[float, float], np.ndarray] | None = None

    def tilt_to_library(self, tilt_mrad: np.ndarray) -> np.ndarray:
        """4a frame → library frame (where the tilt box is)."""
        return np.asarray(tilt_mrad, float) @ self._tilt_matrix

    def tilt_to_scan(self, tilt_mrad: np.ndarray) -> np.ndarray:
        """Library frame → 4a frame (the matrix is a rotation, with a mirror if turned over)."""
        return np.asarray(tilt_mrad, float) @ self._tilt_matrix.T

    def _at_tilt(self, tilt_mrad: np.ndarray) -> np.ndarray:
        """(s², n_bins) Fourier coefficients at one tilt (4a frame); the last one is kept."""
        from numpy.polynomial import chebyshev

        key = tuple(float(v) for v in tilt_mrad)
        if self._cached is None or self._cached[0] != key:
            scaled = self.tilt_to_library(np.array(key)) / self.tilt_max_mrad
            if np.abs(scaled).max() > 1 + 1e-9:
                raise ValueError(f"tilt {key} mrad is outside the library's tilt box "
                                 f"(± {self.tilt_max_mrad:.2f} mrad in its own frame)")
            tx, ty = [chebyshev.chebvander(np.array([v]), len(self._coefficients) - 1)[0]
                      for v in np.clip(scaled, -1.0, 1.0)]
            self._cached = (key, np.einsum("p,q,pqmn->mn", tx, ty, self._coefficients, optimize=True))
        return self._cached[1]

    def log_probabilities(self, u: np.ndarray, tilt_mrad: np.ndarray) -> np.ndarray:
        """(n_u, n_bins) log p for registries `u` (n_u, 2) at one tilt. Raises outside the tilt box."""
        coefficients = self._at_tilt(tilt_mrad)
        phase = 2 * np.pi * (np.asarray(u, float) @ self._to_fractional) @ self._modes.T
        p = np.cos(phase) @ coefficients.real - np.sin(phase) @ coefficients.imag
        p = np.maximum(p, 1e-9)
        return np.log(p / p.sum(axis=1, keepdims=True))


def window_sums(values: np.ndarray, n: int) -> np.ndarray:
    """(nx − n + 1, ny − n + 1, …) sums over every n × n window of neighbouring positions. Only
    whole windows: a scanned moiré period is not periodic along its own edges."""
    values = np.asarray(values)
    nx, ny = values.shape[:2]
    if not 1 <= n <= min(nx, ny):
        raise ValueError(f"window {n} does not fit in a {nx} × {ny} scan")
    return sum(values[i:nx - n + 1 + i, j:ny - n + 1 + j] for i in range(n) for j in range(n))


def _shortest(vectors: np.ndarray, lattice: np.ndarray) -> np.ndarray:
    """(…, 2) the shortest of each vector + lattice vectors (rows)."""
    fractional = np.asarray(vectors, float) @ np.linalg.inv(lattice)
    fractional = fractional - np.round(fractional)
    images = np.stack([(fractional + [i, j]) @ lattice for i in (0, -1, 1) for j in (0, -1, 1)])
    best = np.argmin(np.sum(images ** 2, axis=-1), axis=0)
    return np.take_along_axis(images, best[None, ..., None], axis=0)[0]


def _refine_registries(counts: np.ndarray, model: TemplateModel, tilt_mrad: np.ndarray, start: np.ndarray,
                       step_A: float, tolerance_A: float, chunk: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Compass search for many windows at once: (P, 2) registries and (P,) log-likelihoods from
    `start` (P, 2), each window with its own step, halved when no neighbour is better."""
    directions = np.array([(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)])
    u_all, value_all = np.array(start, float), np.empty(len(start))
    for first in range(0, len(start), chunk):
        part = slice(first, first + chunk)
        data, u = counts[part], u_all[part].copy()
        value = np.sum(data * model.log_probabilities(u, tilt_mrad), axis=1)
        step = np.full(len(u), float(step_A))
        while True:
            active = np.flatnonzero(step >= tolerance_A)
            if not len(active):
                break
            trial = u[active, None] + step[active, None, None] * directions        # (A, 4, 2)
            log_p = model.log_probabilities(trial.reshape(-1, 2), tilt_mrad).reshape(len(active), 4, -1)
            values = np.einsum("an,adn->ad", data[active], log_p)
            best = values.argmax(axis=1)
            rows = np.arange(len(active))
            better = values[rows, best] > value[active]
            moved = active[better]
            u[moved], value[moved] = trial[rows, best][better], values[rows, best][better]
            step[active[~better]] *= 0.5
        u_all[part], value_all[part] = u, value
    return u_all, value_all


def fit_map(counts: np.ndarray, model: TemplateModel, cfg: StackingMapConfig, seed: int | None) -> StackingFit:
    """Registry of every window (counts (wx, wy, n_bins)) and one tilt.

    If `fit_tilt`: the summed log-likelihood (each window at its best registry on the grid) is
    maximised over τ, first on a grid over the library's whole tilt box (plus the start
    `tilt_mrad`), then with a compass search. Windows overlap, so their counts are correlated.
    That doesn't bias the best τ, but no error bar is quoted from the likelihood. A best τ on the
    edge of the tilt box raises a warning: the true tilt may be outside.

    At that τ, the two best local maxima of each window's registry grid are refined, and the
    better one is kept. `runner_up_gap` is the difference (infinite if there is only one)."""
    shape = counts.shape[:2]
    data = np.asarray(counts, float).reshape(-1, counts.shape[-1])
    electrons = data.sum(axis=1)
    if not np.all(electrons > 0):
        raise ValueError("a window has no counts")
    n = int(cfg.registry_grid)
    fractions = np.stack(np.meshgrid(np.arange(n) / n, np.arange(n) / n, indexing="ij"), axis=-1).reshape(-1, 2)
    grid = fractions @ model.lattice

    def grid_values(tilt: np.ndarray) -> np.ndarray:                           # (W, n²)
        return data @ model.log_probabilities(grid, tilt).T

    tilt = np.asarray(cfg.tilt_mrad, float)
    if cfg.fit_tilt:
        box = model.tilt_max_mrad

        def evaluate(point: np.ndarray) -> tuple[float, np.ndarray]:           # library frame, inside the box
            point = np.clip(point, -box, box)
            return -float(grid_values(model.tilt_to_scan(point)).max(axis=1).sum()), point

        axis = np.linspace(-box, box, int(cfg.tilt_grid))
        points = [np.array([x, y]) for x in axis for y in axis]
        start = model.tilt_to_library(tilt)
        if np.abs(start).max() <= box:
            points.append(start)
        best = min((evaluate(point) for point in points), key=lambda entry: entry[0])
        best = bi._compass_search(evaluate, best[1], float(axis[1] - axis[0]) / 2, float(cfg.tilt_tolerance_mrad))
        if np.abs(best[1]).max() > box - float(cfg.tilt_tolerance_mrad):
            warnings.warn(f"the best tilt {best[1].round(2)} mrad (library frame) is on the edge of the tilt box "
                          f"(± {box:.2f} mrad): the true tilt may be outside", stacklevel=2)
        tilt = model.tilt_to_scan(best[1])

    values = grid_values(tilt)
    candidates, owners = [], []
    for window, row in enumerate(values):
        for maximum in bi._local_minima(-row.reshape(n, n))[:2]:
            candidates.append(grid[maximum])
            owners.append(window)
    owners = np.array(owners)
    step = float(np.linalg.norm(model.lattice, axis=1).max()) / n
    refined, likelihood = _refine_registries(data[owners], model, tilt, np.array(candidates), step / 2,
                                             float(cfg.registry_tolerance_A))
    u, best_value, gap = np.empty((len(data), 2)), np.empty(len(data)), np.full(len(data), np.inf)
    for window in range(len(data)):
        mine = np.flatnonzero(owners == window)
        order = mine[np.argsort(-likelihood[mine])]
        u[window], best_value[window] = refined[order[0]], likelihood[order[0]]
        if len(order) > 1:
            gap[window] = likelihood[order[0]] - likelihood[order[1]]
    return StackingFit(u=np.moveaxis(_shortest(u, model.lattice).reshape(*shape, 2), -1, 0), tilt_mrad=tilt,
                       log_likelihood=(best_value / electrons).reshape(shape),
                       runner_up_gap=(gap / electrons).reshape(shape), seed=seed)


# --- scoring against 2c and the rules ------------------------------------------------------------------

def true_registry(maps: "GroundTruthMaps", xy_structure: np.ndarray, n: int, theta_deg: float) -> np.ndarray:
    """(2, wx, wy) 2c registry U of the two interface layers (`bi.groundtruth_displacement`,
    continuous), averaged over each window's positions."""
    n_bottom = int(float(maps.meta["structure_info"]["n_bottom"]))
    u = bi.groundtruth_displacement(maps, [n_bottom - 1], [n_bottom], theta_deg, xy_structure)
    return _window_mean(np.moveaxis(u, 0, -1), n)


def _window_mean(values: np.ndarray, n: int) -> np.ndarray:
    """(2, wx, wy) window means of (nx, ny, 2)."""
    return np.moveaxis(window_sums(values, n) / n ** 2, -1, 0)


def label_stackings(u: np.ndarray, lattice: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(index of the nearest entry of STACKINGS, distance to it in Å), both modulo `lattice`
    (rows: the top lattice), for `u` (2, …). The label has no threshold; R1 uses the distance of the
    TRUE U."""
    points = np.moveaxis(np.asarray(u, float), 0, -1)
    centres = np.array([[0.0, 0.0], [1 / 3, 1 / 3], [2 / 3, 2 / 3]]) @ lattice         # as STACKINGS
    distances = np.stack([np.linalg.norm(_shortest(points - centre, lattice), axis=-1) for centre in centres])
    return distances.argmin(axis=0), distances.min(axis=0)


def score(fit: StackingFit, truth: np.ndarray, rigid: np.ndarray, lattice: np.ndarray,
          true_tilt_mrad: np.ndarray, rules: StackingRules) -> dict[str, Any]:
    """Numbers for all rules, for one map. `judge` decides which rules apply to the scan:

    - registry error: median and rms, both absolute (modulo the lattice only). R0: median ≤ limit;
    - labels of the "clear" windows (true U within clear_radius_A of a stacking): fraction right,
      overall and per true label, with the number of windows of each and the confusion matrix. A
      label without any clear windows makes R1 "not decidable", never a pass;
    - relaxation: the error after removing one constant shift (`bi.align_to_reference` with
      fit_sign=False) over the rms reconstruction (truth − rigid, mean removed), and the
      centred correlation of the reconstruction parts. "Better than rigid" is < 1. "Measures
      relaxation" also needs both limits. `rigid` is the known twist with the known origin: a
      baseline for the score, never used in the fit;
    - |fitted − true tilt| (vector, 4a frame)."""
    difference = np.linalg.norm(_shortest(np.moveaxis(fit.u - truth, 0, -1), lattice), axis=-1)
    true_label, distance = label_stackings(truth, lattice)
    fitted_label, _ = label_stackings(fit.u, lattice)
    clear = distance <= rules.clear_radius_A
    confusion = np.zeros((len(STACKINGS), len(STACKINGS)), int)                 # rows: true, columns: fitted
    np.add.at(confusion, (true_label[clear], fitted_label[clear]), 1)
    windows = confusion.sum(axis=1)
    right_each = [float(confusion[i, i] / windows[i]) if windows[i] else None for i in range(len(STACKINGS))]

    aligned, gauge = bi.align_to_reference(fit.u, truth, lattice, fit_sign=False)
    relaxation = bi.compare(aligned, truth, rigid, float(np.linalg.norm(lattice[0])))
    parts = [(field - rigid).reshape(2, -1) for field in (aligned, truth)]
    fitted_part, true_part = [part - part.mean(axis=1, keepdims=True) for part in parts]
    norm = float(np.sqrt(np.sum(fitted_part ** 2) * np.sum(true_part ** 2)))
    return {
        "seed": fit.seed,
        "registry_error_median_A": float(np.median(difference)),
        "registry_error_rms_A": float(np.sqrt(np.mean(difference ** 2))),
        "clear_windows": {name: int(count) for name, count in zip(STACKINGS, windows)},
        "right": float(np.trace(confusion) / windows.sum()) if windows.sum() else None,
        "right_each": dict(zip(STACKINGS, right_each)),
        "confusion": confusion.tolist(),
        "aligned_error_A": relaxation["rms_A"], "aligned_shift_A": gauge["shift_A"],
        "reconstruction_rms_A": relaxation["reconstruction_rms_A"],
        "error_over_reconstruction": relaxation["error_over_reconstruction"],
        "correlation": float(np.sum(fitted_part * true_part) / norm) if norm > 0 else 0.0,
        "tilt_mrad": [float(v) for v in fit.tilt_mrad],
        "tilt_error_mrad": float(np.linalg.norm(np.asarray(fit.tilt_mrad) - np.asarray(true_tilt_mrad))),
    }


def judge(scores: list[dict[str, Any]], scan: dict[str, Any], rules: StackingRules) -> dict[str, Any]:
    """The verdict for one scan from the scores of all seeds: a rule passes only if EVERY seed
    passes. `scan`: ``membrane`` and ``tilted`` (bools), ``approved`` (`_approved_settings`).
    R0: scan without SiNx and without tilt. R1 and R2: SiNx without tilt. R3: SiNx with tilt (it includes R1). True, False or
    (R1 and R3, if a label has no clear windows and nothing else fails) "not decidable". Rules that
    don't apply are None. Without the approved settings (which include the noise, its five seeds
    and fitting the tilt), so is everything: such a run is extra information only, not a verdict."""
    verdict: dict[str, Any] = {"R0": None, "R1": None, "R2": None, "R2_measures_relaxation": None, "R3": None}
    if not scan["approved"] or not scores:
        return verdict

    def labels(entry: dict[str, Any]) -> bool | str:
        each = [value for value in entry["right_each"].values() if value is not None]
        if entry["right"] is not None and (entry["right"] < rules.min_right or min(each) < rules.min_right_each):
            return False
        return True if len(each) == len(STACKINGS) else "not decidable"

    def combine(results: list[bool | str]) -> bool | str:
        if any(result is False for result in results):
            return False
        return "not decidable" if "not decidable" in results else True

    def ratio(entry: dict[str, Any]) -> float:
        value = entry["error_over_reconstruction"]
        return math.inf if value is None else value

    if scan["membrane"] and scan["tilted"]:
        verdict["R3"] = combine([result for entry in scores for result in
                                 (labels(entry), entry["tilt_error_mrad"] <= rules.tilt_tolerance_mrad)])
    elif scan["membrane"]:
        verdict["R1"] = combine([labels(entry) for entry in scores])
        verdict["R2"] = all(ratio(entry) < 1.0 for entry in scores)
        verdict["R2_measures_relaxation"] = verdict["R2"] and all(
            ratio(entry) <= rules.max_error_over_reconstruction and entry["correlation"] >= rules.min_correlation
            for entry in scores)
    elif not scan["tilted"]:
        verdict["R0"] = all(entry["registry_error_median_A"] <= rules.control_median_error_A for entry in scores)
    return verdict


def _approved_settings(cfg: StackingMapConfig) -> bool:
    """Whether everything except the input paths has its default value, which are the approved
    settings (a test pins the rules, window, dose and seeds)."""
    from dataclasses import replace

    return replace(cfg, run="", library="", groundtruth="") == StackingMapConfig()


def check_matches(library: PacbedLibrary, scan: "bi.ScanData", scan_config: dict[str, Any]) -> None:
    """Raise unless `library` fits this 4a scan (`scan_config`: the config in its run.json): the
    same stack, a, θ, flip, energy and α; other phonon and membrane seeds; a detector that covers
    all bins; a true tilt inside the tilt box."""
    from abtem.core.energy import energy2wavelength

    meta, info, problems = library.meta, library.meta["structure_info"], []
    for key in ("material", "n_bottom", "n_top", "interface"):
        if str(info.get(key)) != str(scan.structure_info.get(key)):
            problems.append(f"{key}: library {info.get(key)}, scan {scan.structure_info.get(key)}")
    a, theta = bi.lattice_constant(scan.structure_info), float(scan.structure_info["theta_actual"])
    for name, ours, theirs, tolerance in (("a", library.a_A, a, 1e-6 * a), ("θ", meta["theta_deg"], theta, 1e-6),
                                          ("α", meta["semiangle_mrad"], scan.semiangle_mrad, 1e-9),
                                          ("wavelength", energy2wavelength(meta["energy_eV"]), scan.wavelength_A,
                                           1e-9 * scan.wavelength_A)):
        if abs(float(ours) - float(theirs)) > tolerance:
            problems.append(f"{name}: library {ours}, scan {theirs}")
    if bool(meta["flipped"]) != bool(scan.frame.get("flipped_about_x")):
        problems.append(f"flipped: library {meta['flipped']}, scan {scan.frame.get('flipped_about_x')}")
    if int(meta["potential"]["seed"]) == int(scan_config["potential"]["seed"]):
        problems.append(f"the same phonon seed ({meta['potential']['seed']})")
    membrane, bare = scan_config.get("membrane"), meta["config"]["bare_membrane"]["membrane"]
    if membrane is not None and int(membrane["seed"]) == int(bare["seed"]):
        problems.append(f"the same membrane seed ({bare['seed']})")
    needed = float(np.hypot(*library.bins.centres_mrad.T).max()) + library.bins.size_mrad / math.sqrt(2.0)
    reach = 1e3 * scan.wavelength_A * min(-scan.kx[0], scan.kx[-1], -scan.ky[0], scan.ky[-1])
    if reach < needed:
        problems.append(f"the detector reaches {reach:.1f} mrad, the bins {needed:.1f}")
    tilt = scan_to_library_frame(_true_tilt(scan.frame), scan.frame, theta)
    box = float(library.tilt_nodes_mrad.max() / math.cos(math.pi / (2 * len(library.tilt_nodes_mrad))))
    if np.abs(tilt).max() > box:
        problems.append(f"the scan's tilt {tilt.round(2)} mrad (library frame) is outside ± {box:.2f} mrad")
    if problems:
        raise ValueError("the library does not match this scan: " + "; ".join(problems))


def _true_tilt(frame: dict[str, Any]) -> np.ndarray:
    """4a's tilt as τ (4a frame): it tilts about x by shifting each atom along +y by z·τ_y."""
    return np.array([0.0, float(frame.get("specimen_tilt_mrad", 0.0))])


def run_stacking_map(cfg: StackingMapConfig, run: "Run") -> dict[str, Any]:
    """06b: load the scan, bin it, add noise (one seed at a time, on the bins), sum the windows, fit,
    score, judge. Writes ``stacking_map.npz`` (data contract §8) and ``summary.json``.

    Checks first (`check_matches`): the library matches the scan (stack, flip, energy, α, a, θ); the
    phonon and membrane seeds differ; the scan's detector covers all bins; the true tilt is inside
    the tilt box. The noise is drawn per position and bin before the windows are summed, because
    neighbouring windows share positions. 2c is only read after all fits are done."""
    from wse2_4dstem.config import to_dict
    from wse2_4dstem.storage import load_json

    library = load_library(cfg.library)
    scan = bi.load_scan(cfg.run)
    scan_config = load_json(Path(cfg.run) / "run.json")["config"]
    check_matches(library, scan, scan_config)
    if cfg.dose_e is not None and not cfg.seeds:
        raise ValueError("a map with noise needs at least one seed")
    theta, n = float(scan.structure_info["theta_actual"]), int(cfg.window)
    membrane = scan_config.get("membrane")
    has_membrane = membrane is not None and float(membrane["thickness_A"]) > 0
    use_blur = has_membrane if cfg.membrane_blur is None else bool(cfg.membrane_blur)
    kernel = fit_membrane_kernel(library.bare_membrane, library.probe_disk, library.bins) if use_blur else None
    model = TemplateModel(library, scan.frame, theta, kernel)
    binned = bin_scan(scan.patterns, scan.kx, scan.ky, scan.wavelength_A, scan.frame, theta, library.bins)

    fits = []
    for seed in ([None] if cfg.dose_e is None else [int(value) for value in cfg.seeds]):
        started = time.perf_counter()
        counts = binned if seed is None else float(cfg.dose_e) * bi.add_shot_noise([binned], float(cfg.dose_e), seed)[0]
        fits.append(fit_map(window_sums(counts, n), model, cfg, seed))
        print(f"[6b] seed {seed}: tilt {fits[-1].tilt_mrad.round(3)} mrad ({time.perf_counter() - started:.0f} s)",
              flush=True)

    positions = bi.to_structure(bi.grid_points(scan.x, scan.y), scan.frame)
    xy = np.moveaxis(_window_mean(positions, n), 0, -1)
    true_tilt = _true_tilt(scan.frame)
    setting = {"membrane": has_membrane, "tilted": bool(np.any(true_tilt != 0.0)), "approved": _approved_settings(cfg)}
    summary: dict[str, Any] = {
        "schema_version": STACKING_MAP_SCHEMA_VERSION, "run": str(cfg.run), "library": str(cfg.library),
        "groundtruth": str(cfg.groundtruth), "config": to_dict(cfg), "scan": setting,
        "windows": list(fits[0].log_likelihood.shape), "true_tilt_mrad": true_tilt.tolist(),
        "kernel": None if kernel is None else {
            "unscattered": kernel.unscattered, "ring_edges_mrad": kernel.ring_edges_mrad.tolist(),
            "ring_weights": kernel.ring_weights.tolist(), "fit_residual": kernel.fit_residual},
        "fits": [{"seed": fit.seed, "tilt_mrad": fit.tilt_mrad.tolist(),
                  "mean_log_likelihood_per_electron": float(fit.log_likelihood.mean())} for fit in fits]}
    extra: dict[str, np.ndarray] = {}
    if cfg.groundtruth:
        from wse2_4dstem.groundtruth.fields import load_maps

        path = Path(cfg.groundtruth)
        maps = load_maps(path / "groundtruth.npz" if path.is_dir() else path)
        theta_2c = float(maps.meta["structure_info"]["theta_actual"])
        if abs(theta_2c - theta) > 1e-6:
            raise ValueError(f"2c structure has θ = {theta_2c}°, the scan {theta}°: not the same structure")
        truth = true_registry(maps, positions, n, theta)
        rigid = bi.rigid_twist_displacement(xy, theta)
        summary["scores"] = [score(fit, truth, rigid, model.lattice, true_tilt, cfg.rules) for fit in fits]
        summary["verdict"] = judge(summary["scores"], setting, cfg.rules)
        extra["u_groundtruth"] = truth
    np.savez_compressed(run.path("stacking_map.npz"), xy_structure=xy, u=np.stack([fit.u for fit in fits]),
                        tilt_mrad=np.stack([fit.tilt_mrad for fit in fits]),
                        log_likelihood=np.stack([fit.log_likelihood for fit in fits]),
                        runner_up_gap=np.stack([fit.runner_up_gap for fit in fits]),
                        seeds=np.array([-1 if fit.seed is None else fit.seed for fit in fits]),
                        meta=json.dumps(summary, default=float), **extra)
    run.write_json("summary.json", summary)
    return summary
