"""Free origin of the rigid registry in 4b (`origin.mode: search`). The fast fit tests use a
synthetic depth library and data with a known U₀ and reconstruction; the slow ones an abTEM scan
whose positions are reported with a known offset."""
from __future__ import annotations

import dataclasses
import warnings
from functools import lru_cache

import numpy as np
import pytest
from test_bragg_depth_library import A, _from_rigid, _synthetic_depth, _synthetic_rigid

from wse2_4dstem.analysis import bragg_interferometry as bi
from wse2_4dstem.analysis import bragg_library as bl
from wse2_4dstem.config import from_dict, load_yaml

THETA = 3.0
FADING = {"top": [1.0, 0.3], "bottom": [1.0, 0.3]}


def test_origin_is_fixed_by_default_and_the_search_config_only_changes_the_mode():
    assert bi.BraggInterferometryConfig().origin == bi.OriginConfig(mode="fixed")
    search = from_dict(bi.BraggInterferometryConfig, load_yaml("bragg/free_origin.yaml"))
    assert search == bi.BraggInterferometryConfig(model="library", origin=bi.OriginConfig(mode="search"))


def test_unknown_origin_keys_and_modes_raise():
    with pytest.raises(KeyError, match="origin.range_A"):
        from_dict(bi.BraggInterferometryConfig, {"origin": {"range_A": 1.0}})
    with pytest.raises(ValueError, match="origin.mode"):
        bi.run_analysis(bi.BraggInterferometryConfig(origin=bi.OriginConfig(mode="free")), run=None)


def test_check_origin_needs_a_depth_library_whose_weights_fade():
    search = bi.OriginConfig(mode="search")
    bi.check_origin(search, "library", FADING)
    bi.check_origin(search, "library", {"top": [1.0], "bottom": [1.0, 0.3]})          # 2+1
    for model, depth in (("harmonic1", None), ("cos2", None), ("library", None)):
        with pytest.raises(ValueError, match="depth library"):
            bi.check_origin(search, model, depth)
        bi.check_origin(bi.OriginConfig(), model, depth)                               # "fixed" is always fine
    for depth in ({"top": [1.0], "bottom": [1.0]}, {"top": [1.0] * 6, "bottom": [1.0] * 6}):
        with pytest.raises(ValueError, match="fade"):                                  # 1+1, rigid 6+6
            bi.check_origin(search, "library", depth)
    for change in ({"coarse_step_A": 0.0}, {"refine_step_A": -0.1}, {"tolerance_A": 0.0}, {"tolerance_A": 0.2},
                   {"n_starts": 0}):
        with pytest.raises(ValueError, match="origin"):
            bi.check_origin(dataclasses.replace(search, **change), "library", FADING)


@pytest.mark.parametrize("step", [0.4, 0.25, 10.0])
def test_origin_grid_covers_one_cell_and_contains_zero(step):
    lattice = bi.top_lattice(A, THETA)
    grid = bi.origin_grid(lattice, step)
    n = round(np.sqrt(len(grid)))
    assert len(grid) == n * n and np.allclose(grid[0], 0.0)
    assert A / n <= step and (n == 1 or A / (n - 1) > step)          # fine enough, no finer than needed
    fractional = grid @ np.linalg.inv(lattice)
    assert fractional.min() > -1e-9 and fractional.max() < 1 - 1e-9   # one cell: no two are images
    assert len(np.unique(np.round(fractional * n).astype(int), axis=0)) == n * n
    assert np.allclose(fractional * n, np.round(fractional * n))      # the uniform n × n grid


def test_local_minima_are_periodic_sorted_and_ties_count_once():
    values = np.full((6, 6), 5.0)
    values[0, 0], values[5, 5] = 1.0, 2.0                             # neighbours across the edge: one minimum
    values[3, 3] = values[3, 4] = 1.5                                 # a tie: one minimum
    assert list(bi._local_minima(values)[:2]) == [0, 3 * 6 + 3]
    assert 5 * 6 + 5 not in bi._local_minima(values) and 3 * 6 + 4 not in bi._local_minima(values)
    assert list(bi._local_minima(np.array([[1.0]]))) == [0]


def test_shortest_image_is_the_nearest_lattice_copy():
    lattice = bi.top_lattice(A, THETA)
    short = np.array([0.4, -0.3])
    for i in range(-2, 3):
        for j in range(-2, 3):
            assert np.allclose(bi._shortest_image(short + [i, j] @ lattice, lattice), short)
    rng = np.random.default_rng(0)
    for vector in rng.uniform(-8, 8, (50, 2)):                        # circumradius of the hexagonal cell
        assert np.linalg.norm(bi._shortest_image(vector, lattice)) <= A / np.sqrt(3) + 1e-9


# --- synthetic data with a known U₀ --------------------------------------------------------------

def _case(origin_A, noise: float = 0.01):
    """(make_model, intensities, u_rigid, d_true): data of a depth-dependent synthetic library
    (L = L₁(V + d) + 0.5 L₂(V + 0.4 d)) whose rigid registry is the 3° twist plus `origin_A` and
    whose reconstruction d (in U's frame) is a 0.15 Å bump; per-disk offset and scale."""
    one, two = _from_rigid(_synthetic_rigid(6, seed=4)), _from_rigid(_synthetic_rigid(6, seed=9), factor=0.4)
    library = _synthetic_depth(lambda v, d: one(v, d) + 0.5 * two(v, d), shifts=6, points=5)   # small: fast

    def make_model(rigid):
        return bl.DepthLibraryModel(library, library.hk, THETA, rigid)

    points = bi.grid_points(np.linspace(0, 60, 16, endpoint=False), np.linspace(0, 52, 14, endpoint=False))
    u_rigid = bi.rigid_twist_displacement(points, THETA)
    d_true = 0.15 * np.exp(-np.sum((points - [30, 26]) ** 2, axis=-1) / 200)[None] * np.ones((2, 1, 1))
    shifted = u_rigid + np.asarray(origin_A, float)[:, None, None]
    values = make_model(shifted.reshape(2, -1)).values((shifted + d_true).reshape(2, -1))
    values = values.reshape(-1, *u_rigid.shape[1:])
    rng = np.random.default_rng(6)
    offset, scale = rng.uniform(0, 0.5, len(values)), rng.uniform(0.5, 2, len(values))
    intensities = (offset[:, None, None] + scale[:, None, None] * values) * (1 + noise * rng.standard_normal(values.shape))
    return make_model, intensities, u_rigid, d_true


@lru_cache(maxsize=None)                                              # several tests share a search
def _search(origin_A: tuple[float, float]) -> tuple[bi.OriginResult, np.ndarray, np.ndarray, tuple]:
    case = _case(origin_A)
    make_model, intensities, u_rigid, d_true = case
    cfg = bi.BraggInterferometryConfig(model="library", origin=bi.OriginConfig(mode="search"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                               # the ambiguity warning has its own test
        result = bi.search_origin(intensities, make_model, u_rigid, cfg)
    d = result.fit.u - u_rigid - result.origin_A[:, None, None]
    return result, d, d_true, case


@pytest.mark.slow
@pytest.mark.parametrize("origin_A", [(0.0, 0.0), (0.13, -0.21), (1.1, 0.7)])
def test_search_recovers_a_known_origin(origin_A):
    result, d, d_true, (make_model, intensities, u_rigid, _) = _search(origin_A)
    error = bi._shortest_image(result.origin_A - np.array(origin_A), bi.top_lattice(A, THETA))
    assert np.linalg.norm(error) < 0.03, (result.origin_A, origin_A)
    assert np.sqrt(np.mean(np.sum((d - d_true) ** 2, axis=0))) < 0.02 * A
    # what it reports is consistent: the model belongs to the fit, and no evaluated fit is better
    assert result.residual_rms == pytest.approx(bi.residual_at(intensities, result.model, result.fit.u), rel=1e-9)
    assert result.residual_rms == pytest.approx(result.fits[:, 2].min())
    assert result.residual_rms <= result.residual_rms_fixed
    assert len(result.coarse) == len(bi.origin_grid(bi.top_lattice(A, THETA), 0.4))


@pytest.mark.slow
def test_search_beats_the_fixed_origin_only_when_there_is_an_offset():
    with_offset, _, _, (make_model, intensities, u_rigid, _) = _search((1.1, 0.7))
    assert with_offset.residual_rms < 0.5 * with_offset.residual_rms_fixed
    fixed_model = make_model(u_rigid.reshape(2, -1))                  # |U₀| > d_max: d cannot absorb it
    fixed = bi.fit_displacement(intensities, fixed_model, u_rigid, bi.BraggInterferometryConfig(model="library"))
    assert fixed_model.outside_box(fixed.u.reshape(2, -1)).any()
    assert not with_offset.model.outside_box(with_offset.fit.u.reshape(2, -1)).any()

    without, _, _, _ = _search((0.0, 0.0))
    assert np.linalg.norm(without.origin_A) < 0.03
    assert without.residual_rms == pytest.approx(without.residual_rms_fixed, rel=0.02)


@pytest.mark.slow
def test_search_is_periodic_in_the_top_lattice():
    """A top-lattice vector in the data's U₀ changes nothing, including near a cell boundary,
    where the refinement crosses it: d never picks up a lattice vector."""
    lattice = bi.top_lattice(A, THETA)
    first, d_first, _, _ = _search((0.13, -0.21))
    second, d_second, _, _ = _search(tuple(np.array([0.13, -0.21]) + [2, -1] @ lattice))
    assert np.allclose(first.origin_A, second.origin_A, atol=1e-6)
    assert first.residual_rms == pytest.approx(second.residual_rms, rel=1e-6)
    assert np.allclose(d_first, d_second, atol=1e-6)

    boundary = 0.5 * lattice[0]
    result, d, d_true, _ = _search(tuple(boundary))
    assert np.linalg.norm(bi._shortest_image(result.origin_A - boundary, lattice)) < 0.03
    assert np.linalg.norm(result.origin_A) <= A / np.sqrt(3) + 1e-9
    assert np.sqrt(np.mean(np.sum((d - d_true) ** 2, axis=0))) < 0.02 * A


def test_residual_at_reference_allows_for_the_origin():
    """At the true U (reference + U₀) the model at U₀ is off by the noise only; at the reference
    without U₀ it gets a spurious d = −U₀."""
    origin = np.array([0.3, -0.2])
    make_model, intensities, u_rigid, d_true = _case(origin)
    model = make_model((u_rigid + origin[:, None, None]).reshape(2, -1))
    reference = u_rigid + d_true
    right = bi.residual_at(intensities, model, reference + origin[:, None, None])
    assert right == pytest.approx(0.01, rel=0.1)
    assert bi.residual_at(intensities, model, reference) > 3 * right


@pytest.mark.slow
def test_an_ambiguous_origin_warns(monkeypatch):
    """The warning compares the full fits at the starts with ORIGIN_AMBIGUOUS."""
    make_model, intensities, u_rigid, _ = _case((0.13, -0.21))
    cfg = bi.BraggInterferometryConfig(model="library", origin=bi.OriginConfig(
        mode="search", refine_step_A=0.1, tolerance_A=0.1))           # few fits: only the warning matters
    for threshold, warns in ((0.0, True), (1.0, False)):
        monkeypatch.setattr(bi, "ORIGIN_AMBIGUOUS", threshold)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = bi.search_origin(intensities, make_model, u_rigid, cfg)
        assert 0.0 < result.runner_up_ratio < 1.0
        assert any("ambiguous" in str(w.message) for w in caught) == warns


@pytest.mark.slow
def test_wrong_starts_fall_back_to_zero(monkeypatch):
    """If the starts miss the right minimum and U₀ = 0 fits better, the search refines from 0
    too, so its result is never worse than the fixed origin."""
    make_model, intensities, u_rigid, _ = _case((0.06, 0.0))
    cfg = bi.BraggInterferometryConfig(model="library", origin=bi.OriginConfig(
        mode="search", refine_step_A=0.06, tolerance_A=0.06))
    n = round(np.sqrt(len(bi.origin_grid(bi.top_lattice(A, THETA), cfg.origin.coarse_step_A))))
    monkeypatch.setattr(bi, "_local_minima", lambda values: np.array([(n // 2) * n + n // 2]))
    result = bi.search_origin(intensities, make_model, u_rigid, cfg)
    assert np.allclose(result.origin_A, [0.06, 0.0], atol=1e-9)
    assert result.residual_rms < result.residual_rms_fixed


# --- abTEM -----------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def depth_library(depth_scan_run, tmp_path_factory):
    """The small depth library of test_bragg_depth_library's end-to-end test, on the 2+2 scan."""
    from wse2_4dstem.runs import start_run
    from wse2_4dstem.sites import Site

    root = tmp_path_factory.mktemp("origin_library")
    depth = bl.DepthConfig(profile="groundtruth", groundtruth=str(depth_scan_run["groundtruth"]),
                           d_max_A=0.2, d_points=3)
    cfg = bl.BraggLibraryConfig(run=str(depth_scan_run["run_dir"]), shifts=6, repeats=[3, 2],
                                n_frozen_phonons=1, depth=depth)
    bl.build_library(cfg, start_run("bragg_library", cfg, site=Site(name="test", data_root=str(root))))
    return next(root.glob("bragg_library/*/library.npz"))


def _analyse(depth_scan_run, library, root, *, groundtruth: bool, name: str):
    from wse2_4dstem.runs import start_run
    from wse2_4dstem.sites import Site

    cfg = bi.BraggInterferometryConfig(
        run=str(depth_scan_run["run_dir"]), model="library", library=str(library),
        groundtruth=str(depth_scan_run["groundtruth"]) if groundtruth else "",
        origin=bi.OriginConfig(mode="search"))
    run = start_run("bragg", cfg, name=name, site=Site(name="test", data_root=str(root)))
    summary = bi.run_analysis(cfg, run)
    return summary, bi.load_fit(run.path("bragg_fit.npz"))


@pytest.mark.slow
def test_end_to_end_a_moved_scan_origin_is_found(depth_scan_run, depth_library, tmp_path, monkeypatch):
    """The scan positions are reported as r + δ. The true rigid registry is then
    (R − 1) r = U_rigid(r + δ) − (R − 1) δ, so the search must find U₀ = −(R − 1) δ (relative to
    the unmoved scan), and the same reconstruction. This pins the sign and the frame. The
    reference is never used: a run without 2c gives the same result.

    It is also the case where refining only the lowest coarse minimum failed (2026-11-29, see
    `search_origin`): the true U₀ is 0.18 Å from the grid, and a wrong minimum ranks first."""
    summary, unmoved = _analyse(depth_scan_run, depth_library, tmp_path, groundtruth=True, name="unmoved")
    assert np.linalg.norm(unmoved["origin_A"]) < 0.1
    assert summary["fit"]["origin"]["residual_rms"] == pytest.approx(summary["fit"]["residual_rms"])

    delta = np.array([7.0, -5.0])                                     # Å, 4a frame
    load_scan = bi.load_scan

    def moved_scan(run_dir):
        scan = load_scan(run_dir)
        return dataclasses.replace(scan, x=scan.x + delta[0], y=scan.y + delta[1])

    monkeypatch.setattr(bi, "load_scan", moved_scan)
    moved_summary, moved = _analyse(depth_scan_run, depth_library, tmp_path, groundtruth=True, name="moved")
    _, blind = _analyse(depth_scan_run, depth_library, tmp_path, groundtruth=False, name="blind")
    assert np.array_equal(moved["origin_A"], blind["origin_A"])
    assert np.array_equal(moved["u_structure"], blind["u_structure"])

    scan = load_scan(depth_scan_run["run_dir"])
    theta = float(scan.structure_info["theta_actual"])
    delta_structure = bi.to_structure(delta, scan.frame)
    expected = -(bi.rotation(theta) - np.eye(2)) @ delta_structure
    assert np.linalg.norm(expected) > 0.5                             # far outside d_max = 0.2 Å
    lattice = bi.top_lattice(bi.lattice_constant(scan.structure_info), theta)
    error = bi._shortest_image(moved["origin_A"] - unmoved["origin_A"] - expected, lattice)
    assert np.linalg.norm(error) < 0.04, (moved["origin_A"], unmoved["origin_A"], expected)

    d_unmoved, d_moved = (fit["u_structure"] - fit["u_rigid_structure"] - fit["origin_A"][:, None, None]
                          for fit in (unmoved, moved))
    assert np.sqrt(np.mean(np.sum((d_moved - d_unmoved) ** 2, axis=0))) < 0.04
    # residual_at_rigid is taken at U_rigid + U₀, i.e. the same true registry in both runs
    # (the 2c reference itself is sampled δ away in the moved run, so it is not compared)
    rigid = [s["comparison"]["interface"]["residual_at_rigid"] for s in (summary, moved_summary)]
    assert rigid[0] == pytest.approx(rigid[1], rel=0.1)
    assert moved_summary["fit"]["origin"]["residual_rms"] < 0.7 * moved_summary["fit"]["origin"]["residual_rms_fixed"]
