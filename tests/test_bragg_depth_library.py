"""Depth-profile library (4c, `depth.profile` ≠ "none"). Each test pins the model to an
independent result: the rigid-block library (all w = 1), a known profile recovered by 2c, a
known field recovered by the fit, or an abTEM scan."""
from __future__ import annotations

import math

import numpy as np
import pytest

from wse2_4dstem.analysis import bragg_interferometry as bi
from wse2_4dstem.analysis import bragg_library as bl
from wse2_4dstem.structures.layers import lattice_vectors

A = 3.282


def _wrapped(delta: np.ndarray, cell: np.ndarray) -> np.ndarray:
    fractional = delta @ np.linalg.inv(cell)
    return (fractional - np.round(fractional)) @ cell


def _same_sites(first, second, shift=np.zeros(2)) -> None:
    """Every atom of `second` sits on an atom of `first` + shift (modulo the cell), per layer
    and sublayer, at the same height."""
    from wse2_4dstem.structures import LAYER, SUBLAYER

    cell = np.asarray(first.cell)[:2, :2]
    assert len(first) == len(second)
    for layer in np.unique(first.arrays[LAYER]):
        for sublayer in np.unique(first.arrays[SUBLAYER]):
            ref = (first.arrays[LAYER] == layer) & (first.arrays[SUBLAYER] == sublayer)
            new = (second.arrays[LAYER] == layer) & (second.arrays[SUBLAYER] == sublayer)
            assert new.sum() == ref.sum()
            for position in second.positions[new]:
                lateral = np.linalg.norm(_wrapped(first.positions[ref, :2] + shift - position[:2], cell), axis=1)
                nearest = np.argmin(lateral)
                assert lateral[nearest] < 1e-9
                assert first.positions[ref, 2][nearest] == pytest.approx(position[2], abs=1e-9)


def test_depth_config_defaults_to_rigid_blocks():
    from wse2_4dstem.config import from_dict, load_yaml

    cfg = from_dict(bl.BraggLibraryConfig, load_yaml("bragg_library/default.yaml"))
    assert cfg.depth == bl.DepthConfig() and cfg.depth.profile == "none"
    assert from_dict(bl.BraggLibraryConfig, load_yaml("bragg_library/depth_groundtruth.yaml")).depth.profile == "groundtruth"
    with pytest.raises(KeyError, match="decay"):
        from_dict(bl.DepthConfig, {"decay": 1.0})
    info = {"n_bottom": 3, "n_top": 2, "interface": "parallel"}
    weights, record = bl.depth_weights(bl.DepthConfig(top_share=0.3), info)
    assert np.array_equal(weights.bottom, np.ones(3)) and np.array_equal(weights.top, np.ones(2))
    assert weights.top_share == 0.3 and record["profile"] == "none"
    with pytest.raises(ValueError, match="unknown depth profile"):
        bl.depth_weights(bl.DepthConfig(profile="linear"), info)
    with pytest.raises(ValueError, match="top_share"):
        bl.depth_weights(bl.DepthConfig(profile="exponential", top_share=None), info)
    with pytest.raises(ValueError, match="groundtruth"):
        bl.depth_weights(bl.DepthConfig(profile="groundtruth"), info)


def test_exponential_weights_start_at_one_and_decay():
    weights, record = bl.depth_weights(bl.DepthConfig(profile="exponential", decay_layers=0.8),
                                       {"n_bottom": 4, "n_top": 6, "interface": "parallel"})
    assert np.allclose(weights.bottom, np.exp(-np.arange(4) / 0.8))
    assert np.allclose(weights.top, np.exp(-np.arange(6) / 0.8))
    assert weights.top[0] == 1.0 and record["decay_layers"] == 0.8
    with pytest.raises(ValueError, match="decay_layers"):
        bl.depth_weights(bl.DepthConfig(profile="exponential", decay_layers=0.0), {"n_bottom": 1, "n_top": 1})


def test_chebyshev_nodes():
    nodes = bl.depth_nodes(0.6, 7)
    assert np.all(np.diff(nodes) > 0) and np.all(np.abs(nodes) < 0.6)
    assert np.allclose(nodes, -nodes[::-1]) and nodes[3] == pytest.approx(0.0, abs=1e-15)
    assert np.allclose(np.sort(0.6 * np.cos(np.pi * (np.arange(7) + 0.5) / 7)), nodes)
    with pytest.raises(ValueError):
        bl.depth_nodes(0.6, 1)


@pytest.mark.parametrize("interface", ["parallel", "antiparallel"])
def test_depth_stack_with_unit_weights_is_the_rigid_stack_at_v_plus_d(interface):
    """With w = 1 the depth stack is the rigid-block stack at U = V + d, translated in-plane by
    −(1 − τ)d (a global translation, which Bragg intensities do not see). The same holds for
    1+1 with any τ, since a block of one layer has only w[0] = 1."""
    v, d = np.array([0.9, -0.4]), np.array([0.21, 0.13])
    info = {"n_bottom": 3, "n_top": 2, "interface": interface, "material": "wse2"}
    weights = bl.DepthWeights(np.ones(3), np.ones(2), 0.3)
    rigid = bl.shifted_stack(info, A, v + d, [2, 2], flipped=False)
    depth = bl.depth_shifted_stack(info, A, v, d, weights, [2, 2], flipped=False)
    _same_sites(rigid, depth, shift=-(1 - 0.3) * d)
    info_1p1 = {"n_bottom": 1, "n_top": 1, "interface": interface, "material": "wse2"}
    _same_sites(bl.shifted_stack(info_1p1, A, v + d, [2, 2], flipped=True),
                bl.depth_shifted_stack(info_1p1, A, v, d, bl.DepthWeights(np.ones(1), np.ones(1), 0.7),
                                       [2, 2], flipped=True),
                shift=-(1 - 0.7) * d * [1, -1])                       # turned over: y → −y


def test_depth_stack_moves_each_layer_by_its_weight():
    """Layer at depth j of the top block moves by V + τ w_t[j] d, of the bottom block by
    −(1 − τ) w_b[j] d (relative to the unshifted stack); the interface registry is V + d."""
    from wse2_4dstem.structures import LAYER

    info = {"n_bottom": 3, "n_top": 3, "interface": "parallel", "material": "wse2"}
    weights = bl.DepthWeights(np.array([1.0, 0.4, 0.1]), np.array([1.0, 0.3, 0.05]), 0.45)
    v, d = np.array([0.5, 1.1]), np.array([-0.3, 0.2])
    plain = bl.depth_shifted_stack(info, A, np.zeros(2), np.zeros(2), weights, [2, 2], flipped=False)
    moved = bl.depth_shifted_stack(info, A, v, d, weights, [2, 2], flipped=False)
    cell = np.asarray(plain.cell)[:2, :2]
    shifts = {}
    for layer in range(6):
        mask = plain.arrays[LAYER] == layer
        delta = _wrapped(moved.positions[mask, :2] - plain.positions[mask, :2], cell)
        assert np.allclose(delta, delta[0], atol=1e-9)                  # the layer moves rigidly
        shifts[layer] = delta[0]
    for j in range(3):
        assert np.allclose(_wrapped(shifts[2 - j] + 0.55 * weights.bottom[j] * d, cell), 0, atol=1e-9)
        assert np.allclose(_wrapped(shifts[3 + j] - v - 0.45 * weights.top[j] * d, cell), 0, atol=1e-9)
    assert np.allclose(_wrapped(shifts[3] - shifts[2] - (v + d), cell), 0, atol=1e-9)
    with pytest.raises(ValueError, match="weights"):
        bl.depth_shifted_stack(info, A, v, d, bl.DepthWeights(np.ones(2), np.ones(3), 0.5), [2, 2], False)


def _displaced_stack(n: int, weights: list[float], amplitude: float):
    """Rigid twisted parallel n+n stack at 5° with a smooth moiré-periodic in-plane field
    f(r) = amplitude·(sin 2πf₁, sin 2πf₂) (f: fractional coordinates of the supercell) added
    to every atom: +w[j]·f on the top layer at depth j, −w[j]·f on the bottom one."""
    from wse2_4dstem.structures import LAYER, POSITIONS_RIGID
    from wse2_4dstem.structures.twisted import TwistedStackConfig, build_twisted_stack

    atoms = build_twisted_stack(TwistedStackConfig(theta_deg=5.0, n_bottom=n, n_top=n, interface="parallel"))
    rigid = np.asarray(atoms.arrays[POSITIONS_RIGID])[:, :2]
    fractional = rigid @ np.linalg.inv(np.asarray(atoms.cell)[:2, :2])
    field = amplitude * np.sin(2 * np.pi * fractional)
    layer = np.asarray(atoms.arrays[LAYER])
    depth = np.where(layer >= n, layer - n, n - 1 - layer)
    sign = np.where(layer >= n, 1.0, -1.0)
    positions = atoms.get_positions()
    positions[:, :2] += (sign * np.asarray(weights)[depth])[:, None] * field
    atoms.set_positions(positions)
    return atoms


def test_depth_weights_recover_a_known_profile_from_2c_fields():
    """Known input recovered through the real 2c code: a 3+3 stack displaced with
    w = (1, 0.4, 0.12) per block gives back those weights (1 %), τ = 0.5 and an explained
    fraction ≈ 1 per layer."""
    from wse2_4dstem.groundtruth.fields import GroundTruthConfig, compute_all

    w_true = [1.0, 0.4, 0.12]
    maps = compute_all(_displaced_stack(3, w_true, 0.15), GroundTruthConfig(grid_spacing_A=1.0))
    weights, diagnostics = bl.depth_weights_from_groundtruth(maps)
    assert np.allclose(weights.top, w_true, rtol=0.01) and np.allclose(weights.bottom, w_true, rtol=0.01)
    assert weights.top_share == pytest.approx(0.5, abs=0.005)
    assert min(diagnostics["explained_top"] + diagnostics["explained_bottom"]) > 0.99
    assert diagnostics["interface_rms_A"]["top"] == pytest.approx(0.15, rel=0.05)   # rms of (sin, sin)·0.15


def _synthetic_rigid(shifts: int, seed: int) -> bl.BraggLibrary:
    """A smooth, lattice-periodic stand-in rigid library with a few harmonics per beam."""
    hk, family, g = bl.library_beams(A, ["10", "11"])
    grid = bl.library_shift_grid(shifts)
    rng = np.random.default_rng(seed)
    intensity = np.empty((len(hk), shifts, shifts))
    for index in range(len(hk)):
        value = rng.uniform(1, 2) * np.ones((shifts, shifts))
        for m in ((1, 0), (0, 1), (1, 1), (2, -1)):
            phase = 2 * np.pi * (grid[..., 0] * m[0] + grid[..., 1] * m[1])
            value += rng.uniform(-0.3, 0.3) * np.cos(phase) + rng.uniform(-0.3, 0.3) * np.sin(phase)
        intensity[index] = value
    return bl.BraggLibrary(hk=hk, family=family, g_structure=g, shifts_fractional=grid,
                           intensity=intensity, a_A=A, meta={})


def _synthetic_depth(function, shifts: int = 12, d_max: float = 0.6, points: int = 7) -> bl.BraggLibrary:
    """A depth library with entries function(U) (n, P) evaluated at U = V + … for every V on the
    grid and d on the Chebyshev nodes: function(v (2, P), d (2, P))."""
    hk, family, g = bl.library_beams(A, ["10", "11"])
    grid = bl.library_shift_grid(shifts)
    nodes = bl.depth_nodes(d_max, points)
    v = (grid @ lattice_vectors(A))[:, :, None, None, :] + np.zeros((1, 1, points, points, 1))
    d = np.stack(np.meshgrid(nodes, nodes, indexing="ij"), axis=-1)[None, None] + np.zeros((shifts, shifts, 1, 1, 1))
    values = function(v.reshape(-1, 2).T, d.reshape(-1, 2).T).reshape(len(hk), shifts, shifts, points, points)
    return bl.BraggLibrary(hk=hk, family=family, g_structure=g, shifts_fractional=grid, intensity=values,
                           a_A=A, meta={"depth": {"d_max_A": d_max}}, d_nodes_A=nodes)


def _from_rigid(rigid: bl.BraggLibrary, factor: float = 1.0):
    model = bl.LibraryModel(rigid, rigid.hk, theta_deg=0.0)
    return lambda v, d: model.values(v + factor * d)


def test_depth_model_interpolates_with_analytic_gradient_and_reduces_to_rigid():
    """Synthetic libraries: (a) a depth library made from a rigid one, L(V, d) = L_rigid(V + d),
    reproduces `LibraryModel` inside the box (to the Chebyshev error); (b) entries come back at
    the nodes; (c) analytic gradients match finite differences; (d) a subset `index` gives the
    same values; (e) outside the box d is clamped; a rigid library raises."""
    theta = 3.0
    rigid = _synthetic_rigid(12, seed=4)
    library = _synthetic_depth(_from_rigid(rigid))
    rng = np.random.default_rng(5)
    rotation = bi.rotation(theta)
    v = rng.uniform(-5, 5, size=(2, 40))
    d = rng.uniform(-0.55, 0.55, size=(2, 40))
    u_rigid, u = rotation @ v, rotation @ (v + d)                       # R⁻¹U_rigid = V, R⁻¹U = V + d
    model = bl.DepthLibraryModel(library, library.hk, theta, u_rigid)
    reference = bl.LibraryModel(rigid, rigid.hk, theta).values(u)
    error = np.max(np.abs(model.values(u) - reference))
    assert error < 0.02, error                                         # amplitude ~1; degree-6 Chebyshev

    nodes = library.d_nodes_A
    i, j, p, q = 3, 7, 1, 5
    v_node = library.shifts_fractional[i, j] @ lattice_vectors(A)
    at_node = bl.DepthLibraryModel(library, library.hk, theta, (rotation @ v_node)[:, None])
    u_node = rotation @ (v_node + np.array([nodes[p], nodes[q]]))
    assert np.allclose(at_node.values(u_node[:, None])[:, 0], library.intensity[:, i, j, p, q], atol=1e-10)

    step = 1e-6
    numeric = np.stack([(model.values(u + step * e[:, None]) - model.values(u - step * e[:, None])) / (2 * step)
                        for e in np.eye(2)], axis=-1)
    assert np.allclose(model.gradients(u), numeric, atol=1e-5)
    subset = np.array([4, 17, 31])
    assert np.allclose(model.values(u[:, subset], subset), model.values(u)[:, subset])
    assert np.allclose(model.gradients(u[:, subset], subset), model.gradients(u)[:, subset])
    with pytest.raises(ValueError, match="positions"):
        model.values(u[:, subset])

    first = bl.DepthLibraryModel(library, library.hk, theta, u_rigid[:, :1])
    at_d = lambda dx, dy: rotation @ (v[:, :1] + np.array([[dx], [dy]]))   # noqa: E731
    assert np.allclose(first.values(at_d(0.9, 0.1)), first.values(at_d(0.6, 0.1)), atol=1e-12)
    assert first.outside_box(at_d(0.9, 0.1))[0] and not first.outside_box(at_d(0.59, 0.1))[0]
    by_d = first.gradients(at_d(0.9, 0.1)) @ rotation                    # ∂L/∂d = ∂L/∂U · R
    assert np.allclose(by_d[..., 0], 0.0) and np.abs(by_d[..., 1]).max() > 1e-3
    with pytest.raises(ValueError, match="no depth axes"):
        bl.DepthLibraryModel(rigid, rigid.hk, theta, u_rigid)


def _depth_fit_case():
    """Intensities from a synthetic depth library with a genuine depth dependence
    (L = L₁(V + d) + 0.5 L₂(V + 0.4 d)) at U = rigid 3° + a 0.15 Å bump, per-disk offset and
    scale, 1 % noise."""
    library_1, library_2 = _synthetic_rigid(12, seed=4), _synthetic_rigid(12, seed=9)
    one, two = _from_rigid(library_1), _from_rigid(library_2, factor=0.4)
    library = _synthetic_depth(lambda v, d: one(v, d) + 0.5 * two(v, d))
    x, y = np.linspace(0, 60, 30, endpoint=False), np.linspace(0, 52, 26, endpoint=False)
    points = bi.grid_points(x, y)
    u_rigid = bi.rigid_twist_displacement(points, 3.0)
    u_true = u_rigid + 0.15 * np.exp(-np.sum((points - [30, 26]) ** 2, axis=-1) / 200)[None]
    model = bl.DepthLibraryModel(library, library.hk, 3.0, u_rigid.reshape(2, -1))
    rng = np.random.default_rng(6)
    offset, scale = rng.uniform(0, 0.5, len(library.hk)), rng.uniform(0.5, 2, len(library.hk))
    values = model.values(u_true.reshape(2, -1)).reshape(-1, *u_true.shape[1:])
    intensities = (offset[:, None, None] + scale[:, None, None] * values) * (1 + 0.01 * rng.standard_normal(values.shape))
    return model, intensities, u_true, u_rigid


def test_depth_fit_recovers_a_known_field_absolutely():
    model, intensities, u_true, u_rigid = _depth_fit_case()
    cfg = bi.BraggInterferometryConfig(model="library")
    fit = bi.fit_displacement(intensities, model, u_rigid, cfg)
    aligned, gauge = bi.align_to_reference(fit.u, u_true, bi.top_lattice(A, 3.0), fit_sign=False, fit_shift=False)
    assert np.sqrt(np.mean(np.sum((aligned - u_true) ** 2, axis=0))) < 0.02 * A
    assert not model.outside_box(fit.u.reshape(2, -1)).any()


def test_residual_at_reference_is_the_fit_residual_at_the_fitted_u():
    """`residual_at` at the fitted U equals the fit's residual rms (same normalisation and
    linear parameters); at the true U it is the noise (1 %), at the rigid twist larger (the bump
    covers ~10 % of the map, so the map-wide rms rises by ~1.4×)."""
    model, intensities, u_true, u_rigid = _depth_fit_case()
    fit = bi.fit_displacement(intensities, model, u_rigid, bi.BraggInterferometryConfig(model="library"))
    assert bi.residual_at(intensities, model, fit.u) == pytest.approx(float(np.sqrt(np.mean(fit.residual ** 2))), rel=1e-9)
    assert bi.residual_at(intensities, model, u_true) == pytest.approx(0.01, rel=0.1)
    assert bi.residual_at(intensities, model, u_rigid) > 1.3 * bi.residual_at(intensities, model, u_true)


@pytest.mark.slow
def test_end_to_end_depth_library_on_a_scan_with_depth_dependent_displacements(depth_scan_run, tmp_path):
    """abTEM: the conftest 2+2 scan whose layers carry w = (1, 0.3) of a known in-plane field.
    A depth library with the profile measured from that scan's 2c maps (shifts 6, 3 × 3 d nodes)
    fits U absolutely to < 0.05 a rms with d inside its box, and describes the data better at
    the true U than at the rigid twist."""
    from wse2_4dstem.runs import start_run
    from wse2_4dstem.sites import Site

    depth = bl.DepthConfig(profile="groundtruth", groundtruth=str(depth_scan_run["groundtruth"]),
                           d_max_A=0.2, d_points=3)
    cfg = bl.BraggLibraryConfig(run=str(depth_scan_run["run_dir"]), shifts=6, repeats=[3, 2],
                                n_frozen_phonons=1, depth=depth)
    library_root = tmp_path / "library"
    bl.build_library(cfg, start_run("bragg_library", cfg, site=Site(name="test", data_root=str(library_root))))
    library_path = next(library_root.glob("bragg_library/*/library.npz"))
    library = bl.load_library(library_path)
    assert library.has_depth and library.meta["depth"]["top"] == pytest.approx([1.0, 0.3], rel=0.02)

    analysis = bi.BraggInterferometryConfig(run=str(depth_scan_run["run_dir"]), groundtruth=str(depth_scan_run["groundtruth"]),
                                            model="library", library=str(library_path))
    run = start_run("bragg", analysis, site=Site(name="test", data_root=str(tmp_path)))
    summary = bi.run_analysis(analysis, run)
    interface = summary["comparison"]["interface"]
    assert interface["absolute"]["rms_A"] < 0.05 * A, summary["comparison"]
    assert summary["library"]["depth"]["outside_box_fraction"] == 0.0
    assert interface["residual_at_reference"] < interface["residual_at_rigid"]
