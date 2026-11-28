"""Displacement, strain, rotation and interlayer-spacing maps on a regular grid.

All fields are computed per layer (in-plane quantities) or per pair of adjacent layers
(interlayer spacing, stacking), from the relaxed positions and ``positions_rigid``.

    u(r)        = r_relaxed − r_rigid                   (per layer, metal sublattice)
    local twist φ = ½ (∂u_y/∂x − ∂u_x/∂y)               (antisymmetric part of ∇u)
    strain ε    = ½ (∇u + ∇uᵀ);  dilation = ε_xx + ε_yy (symmetric part)
    spacing     = z_metal(layer i+1) − z_metal(layer i)  (vertical strain = spacing / d₀ − 1)

Atoms are tiled over the neighbouring periodic images before interpolation, so the grid is
filled all the way to the cell edges and gradients stay correct there.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from ase import Atoms
from scipy.interpolate import griddata

from wse2_4dstem.structures import LAYER, POSITIONS_RIGID, SUBLAYER, SUBLAYER_METAL
from wse2_4dstem.structures.layers import lattice_vectors
from wse2_4dstem.structures.twisted import minimum_image_xy

GROUNDTRUTH_SCHEMA_VERSION = 1

_SUBLATTICES = {"metal": SUBLAYER_METAL,      # MX₂
                "lattice": SUBLAYER_METAL}    # the same tag by its general name (carbon)


@dataclass
class GroundTruthConfig:
    """Config for scripts/02c_groundtruth.py."""
    structure: str = ""                    # relaxed structure from 02b (can be set with --set)
    grid_spacing_A: float = 1.0
    sublattice: str = "metal"              # which atoms define the layer position/displacement
    layers: list[int] | None = None        # None → all layers
    interpolation: str = "linear"          # scattered → grid (scipy.interpolate.griddata), periodic images padded


@dataclass
class GroundTruthMaps:
    x: np.ndarray
    y: np.ndarray
    fields: dict[str, np.ndarray] = field(default_factory=dict)   # name → (n, ny, nx) or (ny, nx)
    units: dict[str, str] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)


def make_grid(atoms: Atoms, spacing_A: float) -> tuple[np.ndarray, np.ndarray]:
    """Regular Cartesian grid covering the (hexagonal) cell."""
    corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]) @ np.asarray(atoms.cell)[:2, :2]
    x = np.arange(corners[:, 0].min(), corners[:, 0].max() + spacing_A / 2, spacing_A)
    y = np.arange(corners[:, 1].min(), corners[:, 1].max() + spacing_A / 2, spacing_A)
    return x, y


def _mask(atoms: Atoms, layer: int, sublattice: str) -> np.ndarray:
    if sublattice not in _SUBLATTICES:
        raise ValueError(f"unknown sublattice {sublattice!r} (known: {sorted(_SUBLATTICES)})")
    return ((np.asarray(atoms.arrays[LAYER]) == layer)
            & (np.asarray(atoms.arrays[SUBLAYER]) == _SUBLATTICES[sublattice]))


def _interpolate(points: np.ndarray, values: np.ndarray, grid: tuple[np.ndarray, np.ndarray],
                 cell: np.ndarray, method: str = "linear") -> np.ndarray:
    """Scattered → grid, with the 8 neighbouring periodic images tiled in first."""
    inplane = np.asarray(cell)[:2, :2]
    tiled_points = []
    tiled_values = []
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            tiled_points.append(points + i * inplane[0] + j * inplane[1])
            tiled_values.append(values)
    x, y = grid
    mesh = np.stack(np.meshgrid(x, y, indexing="xy"), axis=-1)
    return griddata(np.vstack(tiled_points), np.concatenate(tiled_values), mesh, method=method)


def displacement_field(atoms: Atoms, layer: int, grid: tuple[np.ndarray, np.ndarray],
                       sublattice: str = "metal", method: str = "linear") -> np.ndarray:
    """In-plane and out-of-plane displacement u = r − r_rigid of one layer, on the grid, shape (3, ny, nx)."""
    mask = _mask(atoms, layer, sublattice)
    positions = atoms.get_positions()[mask]
    rigid = np.asarray(atoms.arrays[POSITIONS_RIGID])[mask]

    displacement = np.zeros_like(positions)
    displacement[:, :2] = minimum_image_xy(positions[:, :2] - rigid[:, :2], np.asarray(atoms.cell))
    displacement[:, 2] = positions[:, 2] - rigid[:, 2]

    return np.stack([_interpolate(rigid[:, :2], displacement[:, component], grid, atoms.cell, method)
                     for component in range(3)])


def _gradients(component: np.ndarray, grid: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    x, y = grid
    d_dy, d_dx = np.gradient(component, y, x)      # array is indexed [y, x]
    return d_dx, d_dy


def local_rotation_deg(u: np.ndarray, grid: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """φ = ½(∂u_y/∂x − ∂u_x/∂y) in degrees."""
    dux_dx, dux_dy = _gradients(u[0], grid)
    duy_dx, duy_dy = _gradients(u[1], grid)
    return np.degrees(0.5 * (duy_dx - dux_dy))


def strain_tensor(u: np.ndarray, grid: tuple[np.ndarray, np.ndarray]) -> dict[str, np.ndarray]:
    """ε_xx, ε_yy, ε_xy and dilation from the in-plane displacement."""
    dux_dx, dux_dy = _gradients(u[0], grid)
    duy_dx, duy_dy = _gradients(u[1], grid)
    return {
        "eps_xx": dux_dx,
        "eps_yy": duy_dy,
        "eps_xy": 0.5 * (dux_dy + duy_dx),
        "dilation": dux_dx + duy_dy,
    }


def interlayer_spacing(atoms: Atoms, lower_layer: int, grid: tuple[np.ndarray, np.ndarray],
                       sublattice: str = "metal", method: str = "linear") -> np.ndarray:
    """Metal-plane height difference between `lower_layer` and the layer above, on the grid (Å)."""
    heights = []
    for layer in (lower_layer, lower_layer + 1):
        mask = _mask(atoms, layer, sublattice)
        positions = atoms.get_positions()[mask]
        heights.append(_interpolate(positions[:, :2], positions[:, 2], grid, atoms.cell, method))
    return heights[1] - heights[0]


def stacking_map(atoms: Atoms, lower_layer: int, grid: tuple[np.ndarray, np.ndarray],
                 sublattice: str = "metal", method: str = "linear") -> np.ndarray:
    """Local registry: in-plane offset of the upper layer's metal lattice relative to the
    lower one, reduced to the primitive cell, shape (2, ny, nx).

    The registry is periodic, so cos/sin of 2π·fraction are interpolated and the angle is
    recovered afterwards — interpolating the fraction directly would smear the 1 → 0 wrap.
    """
    cell = np.asarray(atoms.cell)
    basis = lattice_vectors(float(atoms.info["a_used"]))

    lower = atoms.get_positions()[_mask(atoms, lower_layer, sublattice)]
    upper = atoms.get_positions()[_mask(atoms, lower_layer + 1, sublattice)]

    offsets = np.zeros((len(lower), 2))
    for index, site in enumerate(lower):
        deltas = minimum_image_xy(upper[:, :2] - site[:2], cell)
        offsets[index] = deltas[np.argmin(np.linalg.norm(deltas, axis=1))]
    fractional = offsets @ np.linalg.inv(basis)

    components = []
    for column in range(2):
        angle = 2 * np.pi * fractional[:, column]
        cos = _interpolate(lower[:, :2], np.cos(angle), grid, cell, method)
        sin = _interpolate(lower[:, :2], np.sin(angle), grid, cell, method)
        components.append(np.mod(np.arctan2(sin, cos) / (2 * np.pi), 1.0))
    return np.stack(components)


def compute_all(atoms: Atoms, cfg: GroundTruthConfig) -> GroundTruthMaps:
    """All of the above for the requested layers/interfaces, plus summary numbers
    (spacing range per interface, max |φ|, domain-wall width estimate) in ``meta``."""
    n_layers = int(atoms.info["n_bottom"]) + int(atoms.info["n_top"])
    layers = list(cfg.layers) if cfg.layers else list(range(n_layers))
    grid = make_grid(atoms, cfg.grid_spacing_A)

    displacement, rotation, strains = [], [], {key: [] for key in ("eps_xx", "eps_yy", "eps_xy", "dilation")}
    for layer in layers:
        u = displacement_field(atoms, layer, grid, cfg.sublattice, cfg.interpolation)
        displacement.append(u)
        rotation.append(local_rotation_deg(u, grid))
        for key, value in strain_tensor(u, grid).items():
            strains[key].append(value)

    interfaces = [layer for layer in range(n_layers - 1) if layer in layers and layer + 1 in layers]
    spacing = [interlayer_spacing(atoms, layer, grid, cfg.sublattice, cfg.interpolation)
               for layer in interfaces]
    stacking = [stacking_map(atoms, layer, grid, cfg.sublattice, cfg.interpolation)
                for layer in interfaces]

    fields = {
        "displacement": np.stack(displacement),          # (layer, 3, ny, nx)
        "local_rotation": np.stack(rotation),            # (layer, ny, nx)
        **{key: np.stack(value) for key, value in strains.items()},
        "interlayer_spacing": np.stack(spacing) if spacing else np.empty((0,)),
        "stacking": np.stack(stacking) if stacking else np.empty((0,)),
    }
    units = {
        "displacement": "A", "local_rotation": "deg", "eps_xx": "1", "eps_yy": "1",
        "eps_xy": "1", "dilation": "1", "interlayer_spacing": "A", "stacking": "fraction of a1,a2",
    }

    twisted_interface = int(atoms.info["n_bottom"]) - 1
    meta = {
        "schema_version": GROUNDTRUTH_SCHEMA_VERSION,
        "layers": layers,
        "interfaces": interfaces,
        "grid_spacing_A": cfg.grid_spacing_A,
        "sublattice": cfg.sublattice,
        "cell_xy_A": np.asarray(atoms.cell)[:2, :2].tolist(),   # in-plane cell, to pick one period of the grid
        "structure_info": {key: value for key, value in atoms.info.items()},
        "summary": {
            "max_abs_local_rotation_deg": float(np.nanmax(np.abs(fields["local_rotation"]))),
            "max_abs_dilation": float(np.nanmax(np.abs(fields["dilation"]))),
            "interlayer_spacing_range_A": [
                [float(np.nanmin(layer_map)), float(np.nanmax(layer_map))] for layer_map in spacing
            ],
            "twisted_interface": twisted_interface if twisted_interface in interfaces else None,
        },
    }
    # mean height of each layer's reference sublattice, so depth can be given in Å (task 5c);
    # optional key, older maps lack it (contract §3, no version bump)
    meta["layer_heights_A"] = [float(atoms.get_positions()[_mask(atoms, layer, cfg.sublattice), 2].mean())
                               for layer in layers]
    maps = GroundTruthMaps(x=grid[0], y=grid[1], fields=fields, units=units, meta=meta)
    maps.meta["summary"]["depth_profile"] = depth_profile(maps)
    return maps


def _one_period(maps: GroundTruthMaps) -> np.ndarray:
    """Grid points inside one copy of the cell. The grid is the cell's bounding box, so it
    covers parts of the cell twice; statistics over all points would weight those parts double.
    Maps saved before ``cell_xy_A`` existed fall back to the whole grid."""
    x, y = np.meshgrid(maps.x, maps.y, indexing="xy")
    if "cell_xy_A" not in maps.meta:
        return np.ones_like(x, dtype=bool)
    fractional = np.stack([x, y], axis=-1) @ np.linalg.inv(np.asarray(maps.meta["cell_xy_A"]))
    return np.all((fractional >= 0.0) & (fractional < 1.0), axis=-1)


def depth_profile(maps: GroundTruthMaps) -> dict | None:
    """How strongly each layer and interface is modulated, against distance from the twisted
    interface — the numbers behind "how far into the stack does the reconstruction reach".

    Position is in layer units with 0 at the twisted interface t (between layers t and t+1,
    t = n_bottom − 1): layer l sits at l − t − ½ and interface i at i − t, so the bottom block
    is negative. For 2+2: layers at −1.5, −0.5, 0.5, 1.5 and interfaces at −1, 0, 1.

    Per layer (metal sublattice):
      local_rotation_std_deg        spread of the local-twist map
      inplane_displacement_rms_A    RMS of |u_xy − ⟨u_xy⟩| (the layer's rigid shift removed)
      vertical_displacement_std_A   spread of u_z (corrugation)
    Per interface:
      spacing_mean_A, spacing_std_A, spacing_range_A

    Spreads are standard deviations over the finite grid points, not peak-to-peak, which
    follows single interpolation outliers. Dilation is left out: in the 2° relaxations it is
    at the interpolation noise floor (std ≈ 4e-4 in every layer, twisted or not).

    Returns None if the twisted interface is not among the computed interfaces. Shape:
        {"twisted_interface": t,
         "layers":     [{"layer": l, "position": l − t − 0.5, "local_rotation_std_deg": ..., ...}, ...],
         "interfaces": [{"interface": i, "position": i − t, "spacing_std_A": ..., ...}, ...]}
    """
    twisted = maps.meta["summary"].get("twisted_interface")
    if twisted is None:
        return None
    inside = _one_period(maps)

    def values(field: np.ndarray) -> np.ndarray:
        return field[inside & np.isfinite(field)]

    layers = []
    for index, layer in enumerate(maps.meta["layers"]):
        u = maps.fields["displacement"][index]
        finite = inside & np.isfinite(u[0]) & np.isfinite(u[1])
        inplane = u[:2][:, finite]
        inplane = inplane - inplane.mean(axis=1, keepdims=True)
        layers.append({
            "layer": layer,
            "position": layer - twisted - 0.5,
            "local_rotation_std_deg": float(values(maps.fields["local_rotation"][index]).std()),
            "inplane_displacement_rms_A": float(np.sqrt((inplane ** 2).sum(axis=0).mean())),
            "vertical_displacement_std_A": float(values(u[2]).std()),
        })

    interfaces = []
    for index, interface in enumerate(maps.meta["interfaces"]):
        spacing = values(maps.fields["interlayer_spacing"][index])
        interfaces.append({
            "interface": interface,
            "position": interface - twisted,
            "spacing_mean_A": float(spacing.mean()),
            "spacing_std_A": float(spacing.std()),
            "spacing_range_A": [float(spacing.min()), float(spacing.max())],
        })
    return {"twisted_interface": twisted, "layers": layers, "interfaces": interfaces}


def save_maps(maps: GroundTruthMaps, path: str | Path) -> Path:
    """npz per docs/data_contracts.md §3."""
    path = Path(path).with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"x": maps.x, "y": maps.y, "meta": json.dumps(maps.meta, default=float)}
    payload.update({f"field__{name}": value for name, value in maps.fields.items()})
    payload.update({f"units__{name}": value for name, value in maps.units.items()})
    np.savez_compressed(path, **payload)
    return path


def load_maps(path: str | Path) -> GroundTruthMaps:
    data = np.load(Path(path).with_suffix(".npz"), allow_pickle=False)
    fields = {key[len("field__"):]: data[key] for key in data.files if key.startswith("field__")}
    units = {key[len("units__"):]: str(data[key]) for key in data.files if key.startswith("units__")}
    return GroundTruthMaps(x=data["x"], y=data["y"], fields=fields, units=units,
                           meta=json.loads(str(data["meta"])))
