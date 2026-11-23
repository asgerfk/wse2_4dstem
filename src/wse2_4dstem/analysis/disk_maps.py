"""Task 4d — Bragg-disk intensity maps of any 4a run, without fitting a displacement. 4b cannot
serve the untwisted references: at θ = 0 there is no rigid twist to start from and no
reconstruction to compare with. The maps use 4b's own measurement (`bragg_interferometry.
measure_disks`), so twisted and untwisted runs are measured the same way. At θ = 0 the two disks
of a beam coincide, so region "overlap" is the whole disk.

The number compared across runs is each disk's contrast, std/mean of its intensity over the scan.
A twisted scan has the moiré in it. An untwisted scan without membrane should be flat, and with
the membrane its contrast is what the membrane alone adds: the floor below which a moiré signal
cannot be told from the support.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from wse2_4dstem.analysis import bragg_interferometry as bi

if TYPE_CHECKING:
    from wse2_4dstem.runs import Run

DISK_MAPS_SCHEMA_VERSION = 1


@dataclass
class DiskMapsConfig:
    """Config for scripts/04d_disk_maps.py."""
    run: str = ""                      # 4a run directory
    families: list[str] = field(default_factory=lambda: ["10", "11"])
    region: str = "overlap"            # as 4b: overlap | union
    background: str = "none"           # as 4b: none | between_spots (the 4b runs so far used none)


@dataclass
class DiskMaps:
    x: np.ndarray                      # (nx,) scan positions, Å, 4a frame
    y: np.ndarray                      # (ny,)
    family: list[str]                  # "10" / "11" per disk
    g_bottom: np.ndarray               # (n, 2) 1/Å, 4a frame
    intensity: np.ndarray              # (n, nx, ny) integrated disk intensity, background removed if set
    meta: dict[str, Any]               # schema version, source run, structure info, config


def extract_disk_maps(cfg: DiskMapsConfig) -> DiskMaps:
    """Read the 4a run and integrate its disks exactly as `bragg_interferometry.run_analysis` does."""
    from wse2_4dstem.config import to_dict

    if cfg.background not in bi.BACKGROUNDS:
        raise ValueError(f"unknown background {cfg.background!r} (use one of {bi.BACKGROUNDS})")
    scan = bi.load_scan(cfg.run)
    a = bi.lattice_constant(scan.structure_info)
    theta = float(scan.structure_info["theta_actual"])
    disks = bi.bragg_disks(a, theta, scan.frame, list(cfg.families))
    intensity, _, _, ratio = bi.measure_disks(scan, disks, cfg.region, cfg.background)
    meta = {"schema_version": DISK_MAPS_SCHEMA_VERSION, "run": str(cfg.run), "config": to_dict(cfg), "a_A": a,
            "theta_deg": theta, "semiangle_mrad": scan.semiangle_mrad, "structure_info": scan.structure_info,
            "disk_over_background": [float(value) for value in ratio]}
    return DiskMaps(x=np.asarray(scan.x), y=np.asarray(scan.y), family=list(disks.family),
                    g_bottom=np.asarray(disks.g_bottom), intensity=intensity, meta=meta)


def contrast_statistics(intensity: np.ndarray, family: list[str]) -> dict[str, dict[str, Any]]:
    """Per family: each disk's contrast std/mean over the scan, and their mean, minimum and maximum."""
    intensity = np.asarray(intensity, float)
    means = intensity.mean(axis=(1, 2))
    if (means <= 0).any():
        raise ValueError("contrast needs a positive mean intensity in every disk")
    contrast = intensity.std(axis=(1, 2)) / means
    labels = np.asarray(family).astype(str)
    return {name: {"per_disk": [float(value) for value in contrast[labels == name]],
                   "mean": float(contrast[labels == name].mean()), "min": float(contrast[labels == name].min()),
                   "max": float(contrast[labels == name].max())}
            for name in dict.fromkeys(labels.tolist())}


def save_disk_maps(maps: DiskMaps, path: str | Path) -> Path:
    """``disk_maps.npz``: see docs/data_contracts.md §6."""
    path = Path(path).with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, x=maps.x, y=maps.y, family=np.asarray(maps.family), g_bottom=maps.g_bottom,
                        intensity=maps.intensity, meta=json.dumps(maps.meta, default=float))
    return path


def load_disk_maps(path: str | Path) -> DiskMaps:
    """A `DiskMaps` from ``disk_maps.npz`` or its run directory."""
    path = Path(path)
    if path.is_dir():
        path = path / "disk_maps.npz"
    data = np.load(path.with_suffix(".npz"), allow_pickle=False)
    return DiskMaps(x=data["x"], y=data["y"], family=[str(value) for value in data["family"]],
                    g_bottom=data["g_bottom"], intensity=data["intensity"], meta=json.loads(str(data["meta"])))


def run_analysis(cfg: DiskMapsConfig, run: "Run") -> dict[str, Any]:
    """Write ``disk_maps.npz`` and ``summary.json`` (the contrast statistics), return the summary."""
    maps = extract_disk_maps(cfg)
    save_disk_maps(maps, run.path("disk_maps.npz"))
    summary = {**maps.meta, "contrast": contrast_statistics(maps.intensity, maps.family)}
    run.write_json("summary.json", summary)
    for family, numbers in summary["contrast"].items():
        print(f"[4d] {{{family[0]},{family[1]}}} contrast (std/mean): mean {numbers['mean']:.4f}, "
              f"range {numbers['min']:.4f}–{numbers['max']:.4f}")
    return summary
