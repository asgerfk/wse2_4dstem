"""Task 5e — how the out-of-plane (z) displacement fades with depth, measured and predicted.

Why. The w of tasks 5c and 5d projects only the in-plane displacement. The z displacement
(corrugation) behaves differently. In a layered crystal, a low C44 stops the in-plane twist
pattern quickly, with a decay length of ≈ √(C44/C66)/q (continuum limit), but lets the layers
bend together, so z reaches about √(C33/C44)/q. For thick blocks (5b constants, q = 4π/(√3 L)),
the z-dominated mode decays over 0.45 L in graphite, 0.23 L in WSe₂ and 0.21 L in diamond, where
it is the mode that C14 mixes into the in-plane tail. The twist pattern decays over 0.015,
0.051 and 0.129 L (diamond: without C14).

Measured, per layer of a block (2c displacement, layer mean removed, j = layers from the
interface):
- ``rms_A`` and ``peak_to_peak_A`` of z_j, and ``inplane_rms_A`` for comparison. These do not
  depend on a reference layer, so always show rms_A next to w_z;
- ``w_z`` = ⟨z_j · z_r⟩ / ⟨z_r · z_r⟩ relative to the reference layer r, and ``explained_z``,
  the fraction of z_j that the scaled z_r pattern explains (as for the in-plane w);
- ``slope_rms_mrad``: rms of |∇z_j|, the layer's local tilt, from the moiré harmonics with
  |m1|, |m2| ≤ ``slope_order``.

Reference layer. Layer 0 also has a local corrugation that does not reach deeper. Measured
against layer 1, with the model clamped there as well, the rms of w_z/model − 1 over the deeper
layers with w_z > 0.02 changes as follows (scratch check, 2026-11-29, r = 0 → 1):
graphite 1° 5 → < 1 %, WSe₂ 1° (free) 11 → 4 %, diamond 1°, 2° and 5° 2–6 → 1–3 % (bottom
block) and 19 → 3–5 % (top block). Graphite at 5° stays poor (38 → 34 %). The default is 1.

Predicted. `anisotropic_depth.slab_displacements` for layers r … n − 1, with the reference
layer's measured complex x, y and z amplitudes clamped and a free outer surface. Nothing is
fitted below it. Starting at r > 0 is the same model: each layer is coupled only to its
neighbours, so the part of the solution below layer r depends only on U_r. The harmonics are
chosen by their total (x, y and z) power: an in-plane cut as in 5d would lose up to 18 % of
the z power (diamond 1°, top block, r = 0).

Result (05c, ``depth_comparison/vertical.yaml``, reference layer 1). The rms of w_z/model − 1
over the deeper layers with w_z > 0.02 is 0.3–0.5 % for graphite at 0.5–2°, 4 % at 3° and 34 %
at 5°; 1–6 % for diamond (both blocks, all four angles); and 3.7 / 2.2 / 17 % for the free WSe₂
blocks at 1 / 2 / 3°. The model is worst at the largest angles of graphite (3° and 5°) and WSe₂
(3°), where it lets z reach too deep.

With bending (task 5f, optional, shown next to the result above). ½·D·q⁴·|u_z|² per layer, with
D calculated from each layered material's own force field (`relax.bending`, not fitted to the
depth profiles): 1.402 eV for graphite and 13.296 eV for WSe₂. The same rms errors, without →
with bending: graphite at 0.5 / 1 / 2 / 3 / 5° (bottom block) 0.3 → 0.5, 0.4 → 1.0, 0.3 → 2.0,
4.0 → 3.2 and 34 → 2.2 %; the free WSe₂ blocks at 1 / 2 / 3° 3.7 → 5.1, 2.2 → 6.6 and
17 → 5.1 %. It removes the large errors but makes the small ones worse: with bending, z fades
too fast in every case, so something smaller is still missing. Diamond gets no bending term.

Not included:
- forces that reach past the neighbouring layer (ILP). In graphite at 0.5° and 1°, layer 1
  moves more than layer 0, which this model cannot give; whether ILP is the cause is untested;
- the substrate. It is not recorded in the 2c data, so a case names the block it holds
  (``DepthCase.substrate_block``). That block is measured but not predicted;
- different constants near the surfaces or the interface, and nonlinear elasticity. The
  constants come from the force field: REBO overestimates diamond's C14 (see
  configs/forcefields/rebo_diamond.yaml).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from wse2_4dstem.analysis import anisotropic_depth as ad
from wse2_4dstem.analysis.anisotropic_depth import BlockName, TrigonalStiffness

if TYPE_CHECKING:
    from wse2_4dstem.groundtruth.fields import GroundTruthMaps

MIN_SHARE = 1e-8               # harmonics below this share of the reference layer's x, y, z power are dropped
MIN_CORRUGATION_A = 1e-9       # a reference layer flatter than this (rms z) has no meaningful w_z


def _check_reference(order: list[int], reference: int) -> None:
    if not 0 <= reference < len(order):
        raise ValueError(f"the block has {len(order)} layer(s), so there is no layer {reference} to use as the "
                         f"reference (0 = interface layer)")


def _rms_slope(z: np.ndarray, cell_xy: np.ndarray, slope_order: int) -> float:
    """rms |∇z| (rad) of a periodic field on the fractional grid, from |m1|, |m2| ≤ `slope_order`."""
    samples = z.shape[0]
    power = np.abs(np.fft.fft2(z) / samples ** 2) ** 2
    m = np.rint(np.fft.fftfreq(samples, d=1.0 / samples)).astype(int)
    m1, m2 = np.meshgrid(m, m, indexing="ij")
    g = np.stack([m1, m2], axis=-1) @ (2 * np.pi * np.linalg.inv(cell_xy).T)
    low = (np.abs(m1) <= slope_order) & (np.abs(m2) <= slope_order)
    return float(np.sqrt(((g ** 2).sum(axis=-1) * power)[low].sum()))


def measure_vertical(maps: "GroundTruthMaps", order: list[int], samples: int, reference: int,
                     slope_order: int) -> dict[str, Any]:
    """Measured z decay of one block: {"reference_layer", "rms_A", "peak_to_peak_A",
    "inplane_rms_A", "slope_rms_mrad", "w_z", "explained_z"} (lists, one value per layer).

    `order` lists the block's layers from the interface outwards. w_z[reference] = 1; layers
    above the reference (j < reference) get a w_z too, which can be larger than 1. Raises
    ValueError if the block has no layer `reference`, or if that layer has no z corrugation
    (w_z would be undefined)."""
    _check_reference(order, reference)
    field = np.stack([ad._sample_displacement(maps, layer, samples) for layer in order])
    field -= field.mean(axis=(1, 2), keepdims=True)
    z = field[..., 2]
    power = (z ** 2).sum(axis=(1, 2))
    rms = np.sqrt(power / samples ** 2)
    if rms[reference] < MIN_CORRUGATION_A:
        raise ValueError(f"layer {reference} from the interface has no z corrugation (rms {rms[reference]:.1e} Å), "
                         f"so w_z relative to it is undefined")
    w = (z * z[reference]).sum(axis=(1, 2)) / power[reference]
    residual = ((z - w[:, None, None] * z[reference]) ** 2).sum(axis=(1, 2))
    cell_xy = np.asarray(maps.meta["cell_xy_A"], float)
    return {
        "reference_layer": int(reference),
        "rms_A": rms.tolist(),
        "peak_to_peak_A": (z.max(axis=(1, 2)) - z.min(axis=(1, 2))).tolist(),
        "inplane_rms_A": np.sqrt((field[..., :2] ** 2).sum(axis=-1).mean(axis=(1, 2))).tolist(),
        "slope_rms_mrad": [1e3 * _rms_slope(layer, cell_xy, slope_order) for layer in z],
        "w_z": w.tolist(),
        "explained_z": (1 - residual / np.maximum(power, 1e-300)).tolist(),
    }


def predict_vertical(stiffness: TrigonalStiffness, maps: "GroundTruthMaps", block: BlockName,
                     order: list[int], samples: int, reference: int, d_A: float,
                     bending_eV: float = 0.0) -> dict[str, Any]:
    """Predicted z decay of one block: {"predicted_w_z", "predicted_rms_A"} (lists, one value per
    layer; None for j < reference, where the model has no value).

    Both start from the measured layer `reference`: predicted_w_z[reference] = 1, and
    predicted_rms_A[reference] is the measured rms_A up to the dropped harmonics. The same
    projection as the measured w_z: Re Σ_G U_r,z*·U_j,z / Σ_G |U_r,z|².

    `bending_eV` (task 5f): each layer's bending rigidity, passed on to `slab_displacements`."""
    _check_reference(order, reference)
    g, u_reference = ad.interface_harmonics(maps, order[reference], samples, min_share=MIN_SHARE, power="all")
    tensor = ad.block_tensor(stiffness, maps.meta["structure_info"], block)
    n_layers = len(order) - reference
    projected, power = np.zeros(n_layers), np.zeros(n_layers)
    for wavevector, amplitude in zip(g, u_reference):
        z = ad.slab_displacements(tensor, wavevector, amplitude, d_A, n_layers, block, bending_eV)[:, 2]
        projected += (z * amplitude[2].conj()).real
        power += np.abs(z) ** 2
    above: list[float | None] = [None] * reference
    return {"predicted_w_z": above + (projected / power[0]).tolist(),
            "predicted_rms_A": above + np.sqrt(power).tolist()}
