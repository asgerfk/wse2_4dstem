"""Task 5c — how deep a twist relaxation reaches: graphite vs diamond (vs WSe₂), against θ.

Input: one 2c run per relaxed twisted stack (``groundtruth.npz``) and, optionally, the 5b
elastic constants of its force field. For every case and block:

- **measured profile** w_j = ⟨u_j · u_0⟩ / ⟨u_0 · u_0⟩, j = layers from the interface, from
  `bragg_library.depth_weights_from_groundtruth` (the definition the WSe₂ numbers use), with
  how much of each layer's field the scaled interface pattern explains;
- **depth** of layer j in layers, in Å (reference-plane heights from 2c) and in moiré periods L;
- **decay length**, one-step ℓ₁ = −1/ln w₁ (as in the WSe₂ notes) and from a log fit over the
  layers with w ≥ `w_floor`;
- **interface strength**: rms reconstruction of the interface layer and its local-twist spread;
- **prediction** (if elastic constants are given): the discrete chain of `relax.elastic` with
  X = (C66/C44)(q d)² and a free outer surface after the block's n layers,
    first_harmonic: q = 4π/(√3 L) only,
    spectral:       each moiré harmonic G of u_0 decays with its own λ(|G|), weighted by
                    |u_0(G)|² — sharp domain walls (diamond) put weight on higher harmonics,
  with no parameter fitted to the relaxation, so the comparison tests the elastic picture.

Wavenumbers here are angular (rad/Å, with 2π), unlike the abTEM reciprocal vectors elsewhere.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from wse2_4dstem.config import from_dict

DEPTH_COMPARISON_SCHEMA_VERSION = 1


@dataclass
class DepthCase:
    label: str                         # e.g. "graphite 6+6 1°"
    groundtruth: str                   # 2c run directory or its groundtruth.npz
    elastic: str | None = None         # 5b run directory or its summary.json; None → no prediction
    group: str = ""                    # curves with the same group share a colour (e.g. "diamond")
    substrate_block: Literal["bottom", "top"] | None = None   # task 5e: block held by the SiNx wall (2c doesn't record
                                       # it); its z displacement is measured but not predicted
    bending: str | None = None         # task 5f: 5f run directory or its summary.json; adds a second z prediction
                                       # with the layers' bending rigidity. None → only the one without

    def __post_init__(self) -> None:
        if self.substrate_block not in (None, "bottom", "top"):
            raise ValueError(f"case '{self.label}': substrate_block must be bottom, top or null, "
                             f"got {self.substrate_block!r}")


@dataclass
class DepthComparisonConfig:
    """Config for scripts/05c_depth_comparison.py."""
    cases: list[DepthCase] = field(default_factory=list)
    results: str | None = None         # base of relative case paths; None → the site's data root, relative → repo root
    samples: int = 60                  # grid per cell edge for the projections (as in 4c)
    w_floor: float = 0.01              # log fit uses layers with w ≥ this (below it, noise dominates)
    prediction: Literal["first_harmonic", "spectral", "both"] = "both"
    anisotropic: bool = False          # task 5d: also predict with the full stiffness (C14) → "predicted_anisotropic";
                                       # every case then needs a 5b run with full_stiffness: true
    vertical: bool = False             # task 5e: also the z displacement → "vertical" per block
    vertical_reference: int = 1        # layer (0 = interface) that w_z is relative to and the z prediction starts from;
                                       # 1, because layer 0 has a local corrugation that does not reach deeper
    slope_order: int = 8               # harmonics |m1|, |m2| ≤ this in the rms slope

    def __post_init__(self) -> None:
        self.cases = [case if isinstance(case, DepthCase) else from_dict(DepthCase, case, where=f"cases[{index}].")
                      for index, case in enumerate(self.cases)]
        if self.prediction not in ("first_harmonic", "spectral", "both"):
            raise ValueError(f"prediction must be first_harmonic, spectral or both, got {self.prediction!r}")
        if self.vertical_reference < 0:
            raise ValueError(f"vertical_reference must be ≥ 0 (0 = interface layer), got {self.vertical_reference}")
        if self.slope_order < 1:
            raise ValueError(f"slope_order must be ≥ 1, got {self.slope_order}")


# --- the chain model ---------------------------------------------------------------------

def moire_wavenumber(theta_deg: float, a_A: float) -> float:
    """|G| of the first moiré star, 4π/(√3 L) with L = a / (2 sin(θ/2)), in rad/Å."""
    period = a_A / (2.0 * math.sin(math.radians(theta_deg) / 2.0))
    return 4.0 * math.pi / (math.sqrt(3.0) * period)


def _chain_k(x: float) -> float:
    """k with cosh k = 1 + X/2, written so small X keeps its precision (k ≈ √X)."""
    if x < 0:
        raise ValueError(f"X must be ≥ 0, got {x}")
    return 2.0 * math.asinh(math.sqrt(x) / 2.0)


def chain_decay(x: float) -> float:
    """λ of the semi-infinite chain: the root of λ + 1/λ − 2 = X with |λ| < 1, i.e. e^(−k)."""
    return math.exp(-_chain_k(x))


def chain_profile(x: float, n_layers: int) -> np.ndarray:
    """w_j, j = 0..n−1, of an n-layer block driven at its interface layer (w_0 = 1) with a free
    outer surface: u_{j+1} + u_{j−1} − (2 + X) u_j = 0 inside, u_{n−2} − (1 + X) u_{n−1} = 0 at
    the surface. Closed form w_j = cosh((n − ½ − j)k) / cosh((n − ½)k), evaluated with
    exponentials so large X·n does not overflow. Tends to λ^j for n → ∞ and flattens towards
    the surface for a block thinner than the decay length."""
    if n_layers < 1:
        raise ValueError(f"need at least one layer, got {n_layers}")
    k = _chain_k(x)
    j = np.arange(n_layers, dtype=float)
    top = 2 * n_layers - 1
    return np.exp(-j * k) * (1.0 + np.exp(-(top - 2 * j) * k)) / (1.0 + np.exp(-top * k))


def predicted_profile(c66_GPa: float, c44_GPa: float, d_A: float, n_layers: int,
                      wavenumbers: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Σ_G weight_G · chain_profile(X(|G|), n) / Σ weight_G with X = (C66/C44)(|G| d)²; with a
    single wavenumber and weight 1 this is the first-harmonic prediction."""
    wavenumbers = np.atleast_1d(np.asarray(wavenumbers, float))
    weights = np.atleast_1d(np.asarray(weights, float))
    ratio = c66_GPa / c44_GPa
    total = np.zeros(n_layers)
    for wavenumber, weight in zip(wavenumbers, weights):
        total += weight * chain_profile(ratio * (wavenumber * d_A) ** 2, n_layers)
    return total / weights.sum()


# --- measuring the 2c maps ---------------------------------------------------------------

def _layer_field(maps, layer: int, samples: int) -> np.ndarray:
    """(samples, samples, 2) in-plane displacement of one layer on a fractional grid of the
    periodic cell (index [i, j] ↔ fractional ((i + ½)/s, (j + ½)/s)), mean removed."""
    from wse2_4dstem.analysis import bragg_interferometry as bi

    steps = (np.arange(samples) + 0.5) / samples
    fractional = np.stack(np.meshgrid(steps, steps, indexing="ij"), axis=-1)
    points = fractional @ np.asarray(maps.meta["cell_xy_A"], float)
    u = bi._mean_inplane_displacement(maps, [layer], points.reshape(-1, 2)).reshape(samples, samples, 2)
    return u - u.reshape(-1, 2).mean(axis=0)


def field_spectrum(u: np.ndarray, cell_xy: np.ndarray, min_share: float = 1e-6
                   ) -> tuple[np.ndarray, np.ndarray]:
    """(|G| in rad/Å, share of Σ|u|²) of the harmonics of a periodic in-plane field sampled on
    a fractional grid (`_layer_field`); harmonics are G = m₁b₁ + m₂b₂ with b the reciprocal
    vectors (2π) of `cell_xy`. Harmonics with a share below `min_share` are dropped; shares are
    of the full power, so they sum to ≤ 1."""
    samples = u.shape[0]
    power = sum(np.abs(np.fft.fft2(u[..., component])) ** 2 for component in range(u.shape[-1]))
    power[0, 0] = 0.0
    share = power / power.sum()
    m = np.fft.fftfreq(samples, d=1.0 / samples)                 # integer harmonic indices
    m1, m2 = np.meshgrid(m, m, indexing="ij")
    reciprocal = 2 * np.pi * np.linalg.inv(np.asarray(cell_xy, float)).T   # rows b1, b2
    g = np.stack([m1, m2], axis=-1) @ reciprocal
    magnitude = np.linalg.norm(g, axis=-1)
    keep = share > min_share
    return magnitude[keep], share[keep]


def interface_spectrum(maps, layer: int, samples: int) -> tuple[np.ndarray, np.ndarray]:
    """`field_spectrum` of one layer's 2c in-plane displacement."""
    return field_spectrum(_layer_field(maps, layer, samples), np.asarray(maps.meta["cell_xy_A"], float))


def _decay_lengths(w: np.ndarray, w_floor: float) -> tuple[float | None, float | None]:
    """(one-step −1/ln w₁, log-fit −1/slope over the leading layers with w ≥ w_floor), in layers."""
    one_step = -1.0 / math.log(w[1]) if len(w) > 1 and 0 < w[1] < 1 else None
    usable = 0
    while usable < len(w) and w[usable] >= w_floor:
        usable += 1
    if usable < 2:
        return one_step, None
    slope = np.polyfit(np.arange(usable), np.log(w[:usable]), 1)[0]
    return one_step, (-1.0 / slope if slope < 0 else None)


def _resolve(path: str, base: Path, filename: str) -> Path:
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = base / resolved
    return resolved / filename if resolved.is_dir() else resolved


def _scaled(value: float | None, factor: float) -> float | None:
    return None if value is None else value * factor


def _bending_rigidity(case: DepthCase, cfg: DepthComparisonConfig, material: str,
                      elastic: dict[str, Any] | None, base: Path) -> float:
    """D (eV) of the case's 5f run, after checking that it can be used: see `measure_case`."""
    where = f"case '{case.label}': bending"
    if not cfg.vertical:
        raise ValueError(f"{where} only affects the z prediction, so it needs vertical: true")
    if elastic is None or not elastic.get("stiffness_GPa"):
        raise ValueError(f"{where} needs an elastic run with stiffness_GPa (5b, full_stiffness: true)")
    result = json.loads(_resolve(case.bending, base, "summary.json").read_text(encoding="utf-8"))
    if result["material"] != material:
        raise ValueError(f"{where} run is for material '{result['material']}', but the structure is '{material}'")
    for key in ("material", "forcefield"):
        if result[key] != elastic.get(key):
            raise ValueError(f"{where} run has {key} '{result[key]}', but the elastic run has '{elastic.get(key)}'")
    return float(result["d_eV"])


def measure_case(case: DepthCase, cfg: DepthComparisonConfig, base: Path) -> dict[str, Any]:
    """One case → {"label", "group", "material", "theta_deg", "moire_period_A", "n_bottom",
    "n_top", "interface", "depth_source", "elastic", "blocks": {"bottom"|"top": {"w",
    "explained", "depth_layers", "depth_A", "depth_over_L", "decay_one_step_layers",
    "decay_one_step_A", "decay_fit_layers", "decay_fit_A", "interface_rms_A",
    "interface_twist_std_deg", "predicted_first_harmonic", "predicted_spectral"}}}; with
    ``cfg.anisotropic`` each block also has "predicted_anisotropic" (full stiffness with C14,
    `anisotropic_depth`), and the case needs a 5b run with ``stiffness_GPa``.

    With ``cfg.vertical`` (task 5e) each block also has "vertical": the dict of
    `vertical_depth.measure_vertical` plus "predicted_w_z" and "predicted_rms_A" from
    `predict_vertical`, and the case has "substrate_block". Both predictions are None for the
    ``substrate_block`` and without ``stiffness_GPa``; the measured part needs no elastic run.
    A block without layer ``cfg.vertical_reference`` raises.

    For a case with ``bending`` (task 5f), "vertical" also has "predicted_w_z_bending" and "predicted_rms_A_bending" (`predict_vertical` with the 5f run's
    ``d_eV``; None wherever the others are None) and the case has "bending_eV". The predictions
    without bending and the in-plane ones (which bending changes by at most 1e-4) stay as they
    are, and cases without ``bending`` get no new key. Raises if the 5f run's material or force
    field differs from the 5b run's, or if ``bending`` is set without ``elastic``, without
    ``stiffness_GPa`` or without ``cfg.vertical`` (it would be silently ignored).

    Depth in Å from 2c's ``layer_heights_A`` when present; otherwise j × the elastic d (if
    given) or the material's d_interlayer_A, recorded in ``depth_source``."""
    from wse2_4dstem.analysis import anisotropic_depth as ad
    from wse2_4dstem.analysis import vertical_depth as vd
    from wse2_4dstem.analysis.bragg_library import depth_weights_from_groundtruth
    from wse2_4dstem.groundtruth.fields import load_maps
    from wse2_4dstem.materials import load_material

    maps = load_maps(_resolve(case.groundtruth, base, "groundtruth.npz"))
    info = maps.meta["structure_info"]
    material = str(info["material"])
    theta = float(info["theta_actual"])
    a = float(info["a_used"])
    period = float(info.get("moire_period_A") or a / (2 * math.sin(math.radians(theta) / 2)))
    n_bottom, n_top = int(info["n_bottom"]), int(info["n_top"])
    weights, diagnostics = depth_weights_from_groundtruth(maps, samples=cfg.samples)

    elastic = None
    if case.elastic:
        elastic = json.loads(_resolve(case.elastic, base, "summary.json").read_text(encoding="utf-8"))
    stiffness = None
    if cfg.anisotropic:
        if elastic is None:
            raise ValueError(f"case '{case.label}': anisotropic: true needs an elastic run (5b, full_stiffness: true)")
        stiffness = ad.TrigonalStiffness.from_summary(elastic)
    vertical_stiffness = None
    if cfg.vertical and elastic is not None and elastic.get("stiffness_GPa"):
        vertical_stiffness = ad.TrigonalStiffness.from_summary(elastic)
    bending_eV = None
    if case.bending is not None:
        bending_eV = _bending_rigidity(case, cfg, material, elastic, base)

    heights = maps.meta.get("layer_heights_A")
    layers = list(maps.meta["layers"])
    if heights is not None:
        depth_source = "layer_heights_A"
    elif elastic is not None:
        depth_source, spacing = "elastic d_A", float(elastic["d_A"])
    else:
        depth_source, spacing = "material d_interlayer_A", float(load_material(material).d_interlayer_A)

    twist_std = {row["layer"]: row["local_rotation_std_deg"]
                 for row in (maps.meta["summary"].get("depth_profile") or {}).get("layers", [])}

    blocks: dict[str, dict[str, Any]] = {}
    for name, w, order in (("bottom", weights.bottom, list(range(n_bottom - 1, -1, -1))),
                           ("top", weights.top, list(range(n_bottom, n_bottom + n_top)))):
        w = np.asarray(w, float)
        if heights is not None:
            z = np.array([heights[layers.index(layer)] for layer in order])
            depth_A = np.abs(z - z[0])
        else:
            depth_A = spacing * np.arange(len(order))
        mean_spacing = float(depth_A[-1] / (len(order) - 1)) if len(order) > 1 else float("nan")
        one_step, fit = _decay_lengths(w, cfg.w_floor)
        block: dict[str, Any] = {
            "w": w.tolist(),
            "explained": list(diagnostics[f"explained_{name}"]),
            "depth_layers": list(range(len(order))),
            "depth_A": depth_A.tolist(),
            "depth_over_L": (depth_A / period).tolist(),
            "decay_one_step_layers": one_step,
            "decay_one_step_A": _scaled(one_step, mean_spacing),
            "decay_fit_layers": fit,
            "decay_fit_A": _scaled(fit, mean_spacing),
            "interface_rms_A": float(diagnostics["interface_rms_A"][name]),
            "interface_twist_std_deg": twist_std.get(order[0]),
            "predicted_first_harmonic": None,
            "predicted_spectral": None,
        }
        if elastic is not None:
            args = (float(elastic["c66_GPa"]), float(elastic["c44_GPa"]), float(elastic["d_A"]), len(order))
            if cfg.prediction in ("first_harmonic", "both"):
                block["predicted_first_harmonic"] = predicted_profile(
                    *args, np.array([moire_wavenumber(theta, a)]), np.array([1.0])).tolist()
            if cfg.prediction in ("spectral", "both"):
                block["predicted_spectral"] = predicted_profile(
                    *args, *interface_spectrum(maps, order[0], cfg.samples)).tolist()
        if stiffness is not None:
            block["predicted_anisotropic"] = ad.predicted_profile(
                stiffness, *ad.interface_harmonics(maps, order[0], cfg.samples), float(elastic["d_A"]),
                len(order), *ad.block_frame(info, name), name).tolist()
        if cfg.vertical:
            if len(order) <= cfg.vertical_reference:
                raise ValueError(f"case '{case.label}': the {name} block has {len(order)} layer(s), too few for "
                                 f"vertical_reference: {cfg.vertical_reference}")
            vertical = {**vd.measure_vertical(maps, order, cfg.samples, cfg.vertical_reference, cfg.slope_order),
                        "predicted_w_z": None, "predicted_rms_A": None}
            rigidities = {"": 0.0} if bending_eV is None else {"": 0.0, "_bending": bending_eV}
            for suffix, rigidity in rigidities.items():
                predicted = {"predicted_w_z": None, "predicted_rms_A": None}
                if vertical_stiffness is not None and name != case.substrate_block:
                    predicted = vd.predict_vertical(vertical_stiffness, maps, name, order, cfg.samples,
                                                    cfg.vertical_reference, float(elastic["d_A"]), rigidity)
                vertical.update({key + suffix: values for key, values in predicted.items()})
            block["vertical"] = vertical
        blocks[name] = block

    extra: dict[str, Any] = {"substrate_block": case.substrate_block} if cfg.vertical else {}
    if bending_eV is not None:
        extra["bending_eV"] = bending_eV
    return {"label": case.label, "group": case.group or material, "material": material,
            "theta_deg": theta, "moire_period_A": period, "n_bottom": n_bottom, "n_top": n_top,
            "interface": info.get("interface"), "depth_source": depth_source,
            "groundtruth": str(case.groundtruth), "blocks": blocks,
            "elastic": None if elastic is None else {key: elastic[key] for key in ("c66_GPa", "c44_GPa", "d_A", "a_A")},
            **extra}


def compare(cfg: DepthComparisonConfig, base: Path) -> dict[str, Any]:
    """``measure_case`` for every case → {"schema_version": 1, "cases": [...]}. Relative case
    paths are taken from `base` (the config's `results`, or the site's data root)."""
    return {"schema_version": DEPTH_COMPARISON_SCHEMA_VERSION,
            "cases": [measure_case(case, cfg, base) for case in cfg.cases]}
