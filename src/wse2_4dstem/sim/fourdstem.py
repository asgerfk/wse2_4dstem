"""4D-STEM scans: probe positions × diffraction patterns.

Two regimes (benchmarked on the laptop, monolayer, 80 kV):
- small α (~1–2 mrad, non-overlapping disks, strain mapping): needs a large cell (~16 nm) so
  the disks are several pixels wide. Use PRISM (`method: prism`): ~200 s setup, then
  ~0.03 s per position, vs ~5 s per position with multislice.
- large α (~20–30 mrad, overlapping disks, atomic resolution): small cell (~3 nm), multislice
  at ~0.1 s per position.

File size = positions × pattern pixels × 4 bytes, so `detector.max_angle_mrad` is always set.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from ase import Atoms

from wse2_4dstem.materials import load_material
from wse2_4dstem.sim.potential import PotentialConfig, build_potential
from wse2_4dstem.storage import save_zarr
from wse2_4dstem.structures.stacks import StackSpec
from wse2_4dstem.tilt.geometry import wavelength_A

if TYPE_CHECKING:
    from abtem.measurements import DiffractionPatterns

    from wse2_4dstem.runs import Run


@dataclass
class ProbeConfig:
    semiangle_mrad: float = 1.5
    defocus_A: float = 0.0
    aberrations: dict[str, float] = field(default_factory=dict)   # abTEM names, e.g. {"C30": ...}


@dataclass
class ScanConfig:
    region: str = "unit_cell"                   # "unit_cell" (one orthogonal cell, centred) or "custom"
    start_A: list[float] | None = None          # custom region only
    end_A: list[float] | None = None
    step_A: float | None = 0.2                  # sets gpts from the region; or give gpts directly
    gpts: list[int] | None = None


@dataclass
class DetectorConfig:
    max_angle_mrad: float = 60.0
    downsample_to: int | None = None            # e.g. 128 → EMPAD-sized patterns
    virtual: dict[str, list[float]] = field(default_factory=lambda: {
        "bf": [0.0, 1.5], "adf": [40.0, 100.0], "haadf": [100.0, 200.0],
    })                                          # name → [inner, outer] mrad; clipped to max_angle


@dataclass
class FourDSTEMConfig:
    """Config for scripts/01b_fourdstem_basic.py."""
    energy_eV: float = 80e3
    structure: StackSpec = field(default_factory=StackSpec)
    potential: PotentialConfig = field(default_factory=PotentialConfig)
    probe: ProbeConfig = field(default_factory=ProbeConfig)
    scan: ScanConfig = field(default_factory=ScanConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    method: str = "multislice"                  # "multislice" or "prism"
    prism_interpolation: int = 1                # 1 = exact PRISM


def scan_region(atoms: Atoms, cfg: FourDSTEMConfig) -> tuple[tuple[float, float], tuple[float, float], tuple[int, int]]:
    """Scan start, end and gpts in Å.

    ``region: unit_cell`` scans one orthogonal primitive cell (a × a√3) at the centre of the
    simulation cell — enough for a periodic crystal, and what the BSc benchmarks used.
    """
    cell = np.asarray(atoms.cell)
    if cfg.scan.region == "unit_cell":
        a = load_material(cfg.structure.material).a_A
        size = np.array([a, a * math.sqrt(3)])
        start = np.array([cell[0, 0], cell[1, 1]]) / 2 - size / 2
        end = start + size
    elif cfg.scan.region == "custom":
        if cfg.scan.start_A is None or cfg.scan.end_A is None:
            raise ValueError("scan.region 'custom' needs start_A and end_A")
        start, end = np.asarray(cfg.scan.start_A, float), np.asarray(cfg.scan.end_A, float)
    else:
        raise ValueError(f"unknown scan.region {cfg.scan.region!r} (use 'unit_cell' or 'custom')")
    return tuple(start), tuple(end), scan_gpts(start, end, cfg.scan)


def scan_gpts(start, end, scan: ScanConfig) -> tuple[int, int]:
    """Probe positions per axis: ``scan.gpts`` if given, else the region length / ``step_A``."""
    if scan.gpts is not None:
        return tuple(int(value) for value in scan.gpts)
    if scan.step_A:
        return tuple(max(1, int(math.ceil(length / scan.step_A)))
                     for length in np.asarray(end, float) - np.asarray(start, float))
    raise ValueError("scan needs either gpts or step_A")


def pattern_shape(atoms: Atoms, cfg: FourDSTEMConfig) -> tuple[int, int]:
    """Pixels per diffraction pattern: 2·q_max / Δq with Δq = 1 / cell edge."""
    q_max = (cfg.detector.max_angle_mrad / 1000.0) / wavelength_A(cfg.energy_eV)
    cell = np.asarray(atoms.cell)
    return tuple(int(2 * q_max * length) + 1 for length in (cell[0, 0], cell[1, 1]))


def estimate_size_bytes(cfg: FourDSTEMConfig, atoms: Atoms) -> int:
    """Predicted size of the 4D dataset (printed in --dry-run so surprises are caught early)."""
    _, _, gpts = scan_region(atoms, cfg)
    if cfg.detector.downsample_to:
        detector_pixels = int(cfg.detector.downsample_to) ** 2
    else:
        nx, ny = pattern_shape(atoms, cfg)
        detector_pixels = nx * ny
    return int(gpts[0] * gpts[1] * detector_pixels * 4)


def _aberrations(cfg: FourDSTEMConfig) -> dict[str, float]:
    aberrations = dict(cfg.probe.aberrations)
    if cfg.probe.defocus_A:
        aberrations["defocus"] = float(cfg.probe.defocus_A)
    return aberrations


def run_scan(atoms: Atoms, cfg: FourDSTEMConfig, run: "Run" | None = None) -> "DiffractionPatterns":
    """4D scan of a stack built from ``cfg.structure`` over `scan_region` (see `simulate_scan`)."""
    return simulate_scan(atoms, load_material(cfg.structure.material), cfg, *scan_region(atoms, cfg), run=run)


def simulate_scan(atoms: Atoms, material, cfg, start, end, gpts, *, run: "Run" | None = None,
                  extra_sigmas: dict[str, float] | None = None) -> "DiffractionPatterns":
    """Build potential (+ S-matrix for PRISM), probe, GridScan and PixelatedDetector
    (``max_angle=cfg.detector.max_angle_mrad``); compute; average frozen phonons (`.mean(0)`,
    see CLAUDE.md); save zarr in the run dir; return the 4D DiffractionPatterns.

    `cfg` is any config with energy_eV, potential, probe, detector, method and
    prism_interpolation (FourDSTEMConfig or moire.MoireFourDSTEMConfig)."""
    import abtem

    potential = build_potential(atoms, cfg.potential, material, extra_sigmas)
    scan = abtem.GridScan(start=start, end=end, gpts=gpts)
    detector = abtem.PixelatedDetector(max_angle=float(cfg.detector.max_angle_mrad))
    aberrations = _aberrations(cfg)

    if cfg.method == "multislice":
        probe = abtem.Probe(energy=float(cfg.energy_eV),
                            semiangle_cutoff=float(cfg.probe.semiangle_mrad),
                            aberrations=aberrations)
        probe.grid.match(potential)
        measurement = probe.scan(potential, scan=scan, detectors=detector)
    elif cfg.method == "prism":
        s_matrix = abtem.SMatrix(semiangle_cutoff=float(cfg.probe.semiangle_mrad),
                                 energy=float(cfg.energy_eV),
                                 potential=potential,
                                 interpolation=int(cfg.prism_interpolation))
        ctf = None
        if aberrations:
            ctf = abtem.CTF(semiangle_cutoff=float(cfg.probe.semiangle_mrad),
                            energy=float(cfg.energy_eV),
                            aberration_coefficients=aberrations)
        measurement = s_matrix.scan(scan=scan, detectors=detector, ctf=ctf)
    else:
        raise ValueError(f"unknown method {cfg.method!r} (use 'multislice' or 'prism')")

    patterns = measurement.compute().to_cpu()    # CuPy → NumPy on GPU runs; no-op on the CPU
    while len(patterns.shape) > 4:               # any leftover ensemble axis (frozen phonons)
        patterns = patterns.mean(0)
    if cfg.detector.downsample_to:
        patterns = downsample(patterns, int(cfg.detector.downsample_to))
    if run is not None and not run.dry_run:
        save_zarr(patterns, run.path("patterns.zarr"))
    return patterns


def downsample(patterns: "DiffractionPatterns", n_pixels: int) -> "DiffractionPatterns":
    """Rebin each pattern to n × n pixels over the same angular range (EMPAD-like).

    abTEM 1.0.9 needs both arguments here: with only `gpts` it dereferences `sampling=None`,
    and with only `sampling` it insists on a scalar. Passing the current sampling together
    with the target gpts makes it derive the new sampling correctly.
    """
    return patterns.interpolate(sampling=patterns.sampling, gpts=(int(n_pixels), int(n_pixels)))


def virtual_images(patterns: "DiffractionPatterns",
                   detectors: dict[str, list[float]]) -> dict[str, np.ndarray]:
    """Annular integrations (``DiffractionPatterns.integrate_radial``) → real-space images.

    Detectors reaching past the recorded angular range are clipped; ones starting outside it
    are skipped (e.g. a HAADF range when only 60 mrad was saved).
    """
    max_angle = float(np.min(patterns.max_angles))
    images: dict[str, np.ndarray] = {}
    for name, (inner, outer) in detectors.items():
        if inner >= max_angle:
            continue                              # detector lies outside the recorded angles
        images[name] = np.asarray(
            patterns.integrate_radial(float(inner), float(min(outer, max_angle))).array
        )
    return images


def center_of_mass(patterns: "DiffractionPatterns", energy_eV: float) -> tuple[np.ndarray, np.ndarray]:
    """CoM shift maps in mrad (``DiffractionPatterns.center_of_mass``, converted from 1/Å)."""
    com = np.asarray(patterns.center_of_mass().array)
    scale = wavelength_A(energy_eV) * 1000.0
    return com.real * scale, com.imag * scale
