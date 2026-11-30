"""Task 6: PACBED templates (6a) and stacking maps (6b).

The first tests pin the configs and the approved rules. Where possible, the others compare with an
independent result: an exact multislice probe scan, a really sheared or twisted stack, or a known
registry, tilt or blur that must be recovered."""
from __future__ import annotations

import numpy as np
import pytest

from wse2_4dstem.analysis import bragg_interferometry as bi
from wse2_4dstem.analysis import bragg_library as bl
from wse2_4dstem.analysis import pacbed
from wse2_4dstem.config import from_dict, load_yaml
from wse2_4dstem.sim.moire import MoireFourDSTEMConfig



def test_configs_match_the_dataclass_defaults_and_unknown_keys_raise():
    assert from_dict(pacbed.PacbedLibraryConfig, load_yaml("pacbed_library/default.yaml")) == pacbed.PacbedLibraryConfig()
    assert from_dict(pacbed.StackingMapConfig, load_yaml("stacking_map/default.yaml")) == pacbed.StackingMapConfig()
    with pytest.raises(KeyError, match="rules.min_rigth"):
        from_dict(pacbed.StackingMapConfig, {"rules": {"min_rigth": 0.5}})


def test_the_approved_rules_are_unchanged():
    """Approved on 2026-11-29, before any result. If this fails, someone changed a rule."""
    rules = pacbed.StackingRules()
    assert (rules.control_median_error_A, rules.clear_radius_A, rules.min_right, rules.min_right_each) == (0.5, 0.6, 0.9, 0.8)
    assert (rules.max_error_over_reconstruction, rules.min_correlation, rules.tilt_tolerance_mrad) == (0.5, 0.8, 1.0)
    cfg = pacbed.StackingMapConfig()
    assert (cfg.window, cfg.dose_e, cfg.seeds) == (3, 1e4, [0, 1, 2, 3, 4])


def test_scan_and_templates_fit_together():
    """The scan config is the approved one, its detector covers all bins, the tilt box covers S3,
    and neither the phonon nor the membrane seed is shared with the templates."""
    scan = from_dict(MoireFourDSTEMConfig, load_yaml("fourdstem_moire/tenmrad_200kV.yaml"))
    library = pacbed.PacbedLibraryConfig()
    assert (scan.energy_eV, scan.probe.semiangle_mrad, scan.method) == (200e3, 10.0, "multislice")
    assert (scan.scan.step_A, scan.scan.region, scan.membrane.thickness_A) == (2.0, "moire_period", 200)
    assert scan.potential.sampling_A == 0.05 and scan.potential.n_frozen_phonons == 2
    assert scan.detector.max_angle_mrad >= library.bins.max_angle_mrad + library.bins.size_mrad
    assert library.tilt_max_mrad > 5.0
    assert library.phonon_seed != scan.potential.seed
    assert library.bare_membrane.membrane.seed != scan.membrane.seed


# --- 6a: bins, frames and templates ------------------------------------------------------------------

def test_bins_are_symmetric_with_one_on_the_beam():
    """The bin set is unchanged by k → −k and by swapping x and y, has one bin centred at 0, and
    ends at max_angle."""
    cfg = pacbed.BinConfig()
    bins = pacbed.detector_bins(cfg)
    centres = {tuple(c) for c in bins.centres_mrad.round(9)}
    assert len(centres) == len(bins.centres_mrad)
    assert centres == {(-x + 0.0, -y + 0.0) for x, y in centres} == {(y, x) for x, y in centres}
    assert (0.0, 0.0) in centres
    radius = np.hypot(*bins.centres_mrad.T)
    assert radius.max() <= cfg.max_angle_mrad and radius.max() > cfg.max_angle_mrad - cfg.size_mrad


def test_bin_template_conserves_intensity_and_hardly_depends_on_the_cell_size():
    """Known disks (analytic bin integrals) sampled on the grids of two cell sizes: the total
    inside the bins is conserved, and both give the analytic values within 3 %. The
    nearest-pixel rule must fail the same limit. (Limit set before the first run.)"""
    wavelength, alpha = 0.02508, 10.0
    bins = pacbed.detector_bins(pacbed.BinConfig(max_angle_mrad=40.0))
    disks = [(np.array([0.0, 0.0]), 0.6), (np.array([8.8, 0.3]), 0.25), (np.array([-4.1, 7.5]), 0.15)]
    size = np.full(2, bins.size_mrad)
    exact = sum(w * pacbed.aperture_weights(bins.centres_mrad - c, size, alpha, samples=101) for c, w in disks)
    exact = exact * bins.size_mrad ** 2 / (np.pi * alpha ** 2)
    for cell in ((26.4, 28.6), (60.0, 60.0)):
        k = [np.arange(-n, n + 1) / length for length in cell for n in [int(np.ceil(0.045 / wavelength * length))]]
        spacing = 1e3 * wavelength / np.array(cell)
        points = 1e3 * wavelength * np.stack(np.meshgrid(*k, indexing="ij"), axis=-1).reshape(-1, 2)
        pattern = sum(w * pacbed.aperture_weights(points - c, spacing, alpha) for c, w in disks)
        pattern = pattern * np.prod(spacing) / (np.pi * alpha ** 2)
        binned = pacbed.bin_template(pattern.reshape(len(k[0]), len(k[1])), k[0], k[1], wavelength, bins)
        assert binned.sum() == pytest.approx(pattern.sum(), rel=1e-9)
        assert np.abs(binned - exact).sum() / exact.sum() < 0.03
        if cell[0] < 30:                                  # the template cell
            owner = np.rint(points / bins.size_mrad) * bins.size_mrad
            nearest = np.array([pattern[(owner == c).all(axis=1)].sum() for c in bins.centres_mrad])
            assert np.abs(nearest - exact).sum() / exact.sum() > 0.03


@pytest.mark.parametrize("flipped", [False, True])
def test_scan_to_library_frame_agrees_with_4c(flipped):
    """With θ = 0, a Bragg spot g of the scan lands where 4c reads its beam. With θ, the spots of
    the two blocks land symmetrically around the template's spot (± θ/2), flipped or not."""
    a, theta = 3.3, 2.0
    frame = {"frame_rotation_deg": 31.0, "flipped_about_x": flipped}

    def direction(vectors):
        return np.degrees(np.arctan2(vectors[:, 1], vectors[:, 0]))

    untwisted = bi.bragg_disks(a, 0.0, frame, ["10", "11"])
    spots = bl.spot_positions(untwisted.g_structure, flipped)
    np.testing.assert_allclose(pacbed.scan_to_library_frame(untwisted.g_bottom, frame, 0.0), spots, atol=1e-12)
    twisted = bi.bragg_disks(a, theta, frame, ["10", "11"])
    bottom = pacbed.scan_to_library_frame(twisted.g_bottom, frame, theta)
    top = pacbed.scan_to_library_frame(twisted.g_top, frame, theta)
    for block, expected in ((bottom, spots), (top, spots)):
        np.testing.assert_allclose(np.linalg.norm(block, axis=1), np.linalg.norm(expected, axis=1), rtol=1e-12)
    low, high = [(direction(block) - direction(spots) + 180) % 360 - 180 for block in (bottom, top)]
    np.testing.assert_allclose(low, -high, atol=1e-9)
    np.testing.assert_allclose(np.abs(high), theta / 2, atol=1e-9)


@pytest.mark.slow
def test_plane_waves_average_the_frozen_phonons():
    """`plane_wave_intensities` is the mean over separately displaced static stacks. Guards against
    two abTEM 1.0.9 bugs for built potentials with several configurations (see its docstring): the
    first version used only one configuration. As many waves as configurations, so that averaging
    the wrong axis can't pass either."""
    import abtem
    from abtem.core.energy import energy2wavelength

    from wse2_4dstem.materials import load_material
    from wse2_4dstem.sim.potential import PotentialConfig

    material = load_material("wse2")
    info = {"material": "wse2", "n_bottom": 1, "n_top": 1, "interface": "parallel"}
    stack = bl.shifted_stack(info, 3.3, np.array([0.7, 0.4]), [3, 2], False)
    spacing = 1e3 * energy2wavelength(200e3) / np.diag(np.asarray(stack.cell))[:2]
    incident = np.array([[0, 0], [1, 0], [1, 2]]) * spacing
    settings = {"sampling_A": 0.1, "slicing": 0.5}

    def intensities(atoms, phonons):
        potential = PotentialConfig(**settings, n_frozen_phonons=phonons, seed=1)
        return pacbed.plane_wave_intensities(atoms, material, potential, 200e3, incident, 60.0)[0]

    configurations = abtem.FrozenPhonons(stack, num_configs=3, sigmas=material.sigmas(), seed=1).to_atoms_ensemble()
    separate = np.array([intensities(atoms, 1) for atoms in configurations.trajectory])
    mean = separate.mean(0)
    assert np.abs(intensities(stack, 3) - mean).sum() / mean.sum() < 1e-5
    assert min(np.abs(one - mean).sum() for one in separate) / mean.sum() > 1e-3      # the test can tell


@pytest.mark.slow
def test_untilted_template_is_the_position_average_of_an_exact_scan():
    """A small 1+1 stack, one fixed phonon configuration: at τ = 0, the plane-wave average behind
    `tilted_pacbed` equals the mean of an exact probe scan and doesn't change with defocus. The
    stack's period is the whole cell, so the positions cover it, finely enough that every pair of
    beam directions averages out. Same aperture and whole pixels (subcells=1) on both sides, so
    nothing but rounding should differ: limit 1e-3, set before the first run."""
    from abtem.core.energy import energy2wavelength

    from wse2_4dstem.materials import load_material
    from wse2_4dstem.sim.potential import PotentialConfig

    energy, alpha = 200e3, 10.0
    material = load_material("wse2")
    info = {"material": "wse2", "n_bottom": 1, "n_top": 1, "interface": "parallel"}
    stack = bl.shifted_stack(info, 3.3, np.array([0.7, 0.4]), [4, 3], False)
    stack.set_positions(stack.get_positions() + np.random.default_rng(0).normal(0.0, 0.07, (len(stack), 3)))
    stack.wrap()
    potential = PotentialConfig(sampling_A=0.1, slicing=0.5, n_frozen_phonons=1)
    bins = pacbed.detector_bins(pacbed.BinConfig(max_angle_mrad=40.0))
    wavelength = energy2wavelength(energy)
    cell = np.diag(np.asarray(stack.cell))[:2]
    spacing = 1e3 * wavelength / cell
    counts = 2 * np.ceil((alpha + 2 * spacing) / spacing).astype(int) + 1
    positions = [(i * cell[0] / counts[0], j * cell[1] / counts[1]) for i in range(counts[0]) for j in range(counts[1])]
    exact, defocused = [_exact_position_average(stack, material, potential, energy, alpha, positions, bins, defocus)
                        for defocus in (0.0, 200.0)]

    incident = pacbed.incident_directions(spacing, alpha, np.zeros((1, 2)))
    waves, kx, ky = pacbed.plane_wave_intensities(stack, material, potential, energy, incident, 60.0)
    template = pacbed.tilted_pacbed(waves, incident, kx, ky, wavelength, alpha, np.zeros((1, 2)), bins, subcells=1)[0]
    error, change = [np.abs(other - exact).sum() / exact.sum() for other in (template, defocused)]
    print(f"template {error:.2e}, defocus {change:.2e}")
    assert error < 1e-3 and change < 1e-3


def _exact_position_average(stack, material, potential, energy, alpha, positions, bins, defocus_A=0.0):
    """Binned mean pattern of an exact multislice scan over `positions` (static stack) with a sharp
    aperture: the intensity weight of each reciprocal pixel is the fraction of it inside. abTEM's own
    probe has a soft amplitude edge, one pixel wide. That alone changes the binned pattern by 5 % with the
    templates' 6 × 4 cell, and by 1.2 % with 24 × 16 cells (measured 2026-11-30)."""
    from abtem.core.axes import OrdinalAxis
    from abtem.core.energy import energy2wavelength
    from abtem.waves import Waves

    from wse2_4dstem.sim.potential import build_potential

    assert potential.n_frozen_phonons == 1        # built with several configurations, abTEM 1.0.9 is wrong
    wavelength = energy2wavelength(energy)
    built = build_potential(stack, potential, material).build(lazy=False)
    (nx, ny), extent = built.gpts, np.asarray(built.extent)
    spacing = 1e3 * wavelength / extent
    index = np.stack(np.meshgrid(np.rint(np.fft.fftfreq(nx) * nx), np.rint(np.fft.fftfreq(ny) * ny),
                                 indexing="ij"), axis=-1)
    angles = index * spacing
    near = np.hypot(angles[..., 0], angles[..., 1]) < alpha + 2 * spacing.max()
    amplitude = np.zeros((nx, ny))
    amplitude[near] = np.sqrt(pacbed.aperture_weights(angles[near], spacing, alpha))
    amplitude /= np.linalg.norm(amplitude)
    k2 = np.sum((index / extent) ** 2, axis=-1)
    amplitude = amplitude * np.exp(1j * np.pi * wavelength * float(defocus_A) * k2)
    mean = 0.0
    for start in range(0, len(positions), 6):
        array = np.array([np.fft.ifft2(amplitude * np.exp(-2j * np.pi * (index @ (np.array(r) / extent))))
                          for r in positions[start:start + 6]], np.complex64)
        waves = Waves(array, energy=energy, extent=built.extent,
                      ensemble_axes_metadata=[OrdinalAxis(values=tuple(range(len(array))))])
        patterns = waves.multislice(built).diffraction_patterns(max_angle=60.0)
        while len(patterns.shape) > 3:
            patterns = patterns.mean(0)
        patterns = patterns.compute().to_cpu()
        mean = mean + np.asarray(patterns.array, float).sum(0) / len(positions)
    kx, ky = [np.asarray(c, float) for c in patterns.coordinates[-2:]]
    return pacbed.bin_template(mean, kx, ky, wavelength, bins)


@pytest.mark.slow
@pytest.mark.parametrize("tilt", [(0.0, 5.0), (0.0, -5.0), (3.0, 0.0)])
def test_tilted_template_matches_a_sheared_stack(tilt):
    """Pins the sign and size of the tilt transformation (module docstring): `tilted_pacbed` from
    the untilted stack's plane waves against an exact position-averaged scan of the stack sheared
    the way 4a does it (3+3 layers, so that tilt matters). The opposite sign must fail.

    The limits were set before the first run. The first version of the reference failed them, because
    abTEM's soft aperture edge on the templates' small cell was 5 % off. The reference now has the
    templates' sharp edge and a much larger cell (pixels of 0.3 mrad, close to the real scan's).
    The limits are unchanged. Spreading the edge cells over whole pixels (``subcells=1``) still
    fails them for this cell."""
    from abtem.core.energy import energy2wavelength

    from wse2_4dstem.materials import load_material
    from wse2_4dstem.sim.diffraction import shear_atoms_along
    from wse2_4dstem.sim.potential import PotentialConfig

    a, energy, alpha, tilt = 3.3, 200e3, 10.0, np.array(tilt)
    info = {"material": "wse2", "n_bottom": 3, "n_top": 3, "interface": "parallel", "a_used": a}
    stack = bl.shifted_stack(info, a, np.array([0.7, 0.4]), [6, 4], False)      # no symmetric registry
    material = load_material("wse2")
    potential = PotentialConfig(sampling_A=0.1, n_frozen_phonons=1)
    bins = pacbed.detector_bins(pacbed.BinConfig(max_angle_mrad=40.0))
    wavelength = energy2wavelength(energy)

    # a static crystal repeats every a × √3a: 4 × 6 positions average out all interference
    size = np.linalg.norm(tilt)
    reference = bl.shifted_stack(info, a, np.array([0.7, 0.4]), [24, 16], False)
    sheared = shear_atoms_along(reference, float(np.degrees(size * 1e-3)), tilt / size)
    positions = [(i * a / 4, j * a * np.sqrt(3) / 6) for i in range(4) for j in range(6)]
    exact = _exact_position_average(sheared, material, potential, energy, alpha, positions, bins)

    tilts = np.array([tilt, -tilt, [0.0, 0.0]])
    spacing = 1e3 * wavelength / np.diag(np.asarray(stack.cell))[:2]
    incident = pacbed.incident_directions(spacing, alpha, tilts)
    waves, kx, ky = pacbed.plane_wave_intensities(stack, material, potential, energy, incident, 60.0)
    def distances(subcells):
        models = pacbed.tilted_pacbed(waves, incident, kx, ky, wavelength, alpha, tilts, bins, subcells)
        return [np.abs(m - exact).sum() / exact.sum() for m in models]

    right, opposite, untilted = distances(4)
    print(f"tilt {tilt}: right {right:.4f}, opposite {opposite:.4f}, untilted {untilted:.4f}")
    assert right < 0.03
    assert opposite > 3 * right and untilted > 3 * right
    right, opposite, untilted = distances(1)
    assert not (right < 0.03 and opposite > 3 * right and untilted > 3 * right)


def test_tilted_pacbed_needs_enough_incident_directions():
    """Raises if the plane waves don't reach α + |τ|, or if the shifted patterns miss some bins."""
    wavelength, alpha, cell = 0.02508, 10.0, np.array([13.2, 17.1])
    spacing = 1e3 * wavelength / cell
    bins = pacbed.detector_bins(pacbed.BinConfig(max_angle_mrad=20.0))          # bins reach 21 mrad
    kx, ky = [np.arange(-n, n + 1) / length for length, n in zip(cell, np.ceil(30 / spacing).astype(int))]
    tilt, zero = np.array([[0.0, 5.0]]), np.zeros((1, 2))

    def run(incident, tilts, crop=slice(None)):
        waves = np.ones((len(incident), len(kx), len(ky[crop])), np.float32)
        return pacbed.tilted_pacbed(waves, incident, kx, ky[crop], wavelength, alpha, tilts, bins)

    untilted = pacbed.incident_directions(spacing, alpha, zero)
    assert run(untilted, zero).shape == (1, len(bins.centres_mrad))
    with pytest.raises(ValueError, match="fill the aperture"):
        run(untilted, tilt)
    enough = pacbed.incident_directions(spacing, alpha, tilt)
    assert np.isfinite(run(enough, tilt)).all()
    with pytest.raises(ValueError, match="need more"):                          # 23 mrad: enough for the bins
        run(enough, tilt, np.abs(ky) * 1e3 * wavelength < 23.5)                # alone, not with the tilt


def _source_run(root, atoms, membrane=True):
    """A 4a run directory as far as 6a reads it: the S1 config made coarse, and `atoms` as the structure."""
    from wse2_4dstem.cli import apply_overrides
    from wse2_4dstem.config import to_dict
    from wse2_4dstem.storage import save_json
    from wse2_4dstem.structures.io import write_structure

    root.mkdir(parents=True, exist_ok=True)
    structure = root / "relaxed.extxyz"
    write_structure(atoms, structure)
    cfg = from_dict(MoireFourDSTEMConfig, apply_overrides(load_yaml("fourdstem_moire/tenmrad_200kV.yaml"), [
        "potential.sampling_A=0.15", "potential.slicing=1.0"]))
    cfg.structure = str(structure)
    cfg.membrane = cfg.membrane if membrane else None
    save_json(root / "run.json", {"config": to_dict(cfg)})
    save_json(root / "summary.json", {
        "structure_info": {key: atoms.info[key] for key in ("material", "n_bottom", "n_top", "interface",
                                                            "theta_actual", "a_used", "moire_period_A")},
        "frame": {"frame_rotation_deg": 0.0, "flipped_about_x": True}})
    return root


def _small_library_config(source):
    cfg = pacbed.PacbedLibraryConfig(run=str(source), shifts=2, repeats=[3, 2], tilt_max_mrad=2.0, tilt_points=2,
                                     n_frozen_phonons=2, bins=pacbed.BinConfig(size_mrad=4.0, max_angle_mrad=24.0))
    cfg.bare_membrane.cell_A, cfg.bare_membrane.positions = [15.0, 15.0], [2, 2]
    return cfg


@pytest.mark.slow
def test_library_round_trip_resume_and_seed_checks(rigid_bilayer, tmp_path, monkeypatch):
    """Save and load give the same library. An unfinished library is refused. A resumed build only adds
    the missing rows and refuses other settings. Equal phonon or membrane seeds raise. Also: each
    entry is the template of its registry and tilt (axis order), and the bare SiNx scatters
    electrons out of the probe without making any."""
    from wse2_4dstem.materials import load_material
    from wse2_4dstem.runs import start_run
    from wse2_4dstem.sites import Site
    from wse2_4dstem.structures.layers import lattice_vectors

    source_run = _source_run(tmp_path / "source", rigid_bilayer)
    cfg = _small_library_config(source_run)
    cost = pacbed.estimate_cost(cfg)
    run = start_run("pacbed_library", cfg, site=Site(name="test", data_root=str(tmp_path)))
    simulated = []
    original = pacbed.plane_wave_intensities

    def counted(*args, **kwargs):
        simulated.append(len(args[4]))
        return original(*args, **kwargs)

    monkeypatch.setattr(pacbed, "plane_wave_intensities", counted)
    built = pacbed.build_library(cfg, run)
    assert len(simulated) == 4 and simulated == [cost["plane_waves"]] * 4
    loaded = pacbed.load_library(run.run_dir)
    for name in ("intensity", "shifts_fractional", "tilt_nodes_mrad", "bare_membrane", "probe_disk"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(built, name))
    np.testing.assert_array_equal(loaded.bins.centres_mrad, built.bins.centres_mrad)
    assert (loaded.a_A, loaded.bins.size_mrad) == (built.a_A, 4.0)
    assert loaded.meta["flipped"] is True and loaded.meta["potential"]["seed"] == cfg.phonon_seed
    assert sorted(path.name for path in run.run_dir.glob("*.npz")) == ["pacbed_library.npz"]

    # one entry, independently of the build loop: registry (1, 0), tilt (second τ_x, first τ_y)
    source = pacbed._read_source(cfg)
    plan = pacbed._template_plan(cfg, source)
    tilt = np.array([[loaded.tilt_nodes_mrad[1], loaded.tilt_nodes_mrad[0]]])
    stack = bl.shifted_stack(source["info"], loaded.a_A, 0.5 * lattice_vectors(loaded.a_A)[0], cfg.repeats, True,
                             source["vertical"])
    waves, kx, ky = original(stack, load_material("wse2"), source["potential"], 200e3, plan["incident_mrad"],
                             plan["max_angle_mrad"])
    expected = pacbed.tilted_pacbed(waves, plan["incident_mrad"], kx, ky, plan["wavelength_A"], 10.0, tilt, loaded.bins)
    np.testing.assert_allclose(loaded.intensity[1, 0, 1, 0], expected[0], rtol=1e-4)
    assert np.abs(loaded.intensity[1, 0, 0, 1] - expected[0]).sum() > 1e-3          # the axis order matters

    # bare SiNx: never more electrons than the probe, and fewer in the bins inside the aperture
    assert loaded.probe_disk.sum() == pytest.approx(1.0, abs=1e-3)
    assert 0.5 < loaded.bare_membrane.sum() <= 1.0 + 1e-3
    inner = np.hypot(*loaded.bins.centres_mrad.T) < 6.0
    assert loaded.bare_membrane[inner].sum() < loaded.probe_disk[inner].sum()

    # an interrupted build: refused by load_library, then resumed for the missing row only
    partial = pacbed._read_library(run.run_dir)
    partial.intensity[1] = np.nan
    pacbed.save_library(partial, run.path("pacbed_library.npz"))
    with pytest.raises(ValueError, match="2 registries are missing"):
        pacbed.load_library(run.run_dir)
    simulated.clear()
    monkeypatch.setattr(pacbed, "bare_membrane_pattern", lambda *args: pytest.fail("the bare SiNx was redone"))
    resumed = pacbed.build_library(cfg, run)
    assert len(simulated) == 2
    np.testing.assert_allclose(resumed.intensity, built.intensity, rtol=1e-5)
    other = _small_library_config(source_run)
    other.n_frozen_phonons = 1
    with pytest.raises(ValueError, match="other settings .*config"):
        pacbed.build_library(other, run)

    # seeds and inputs that must be refused
    for change, message in ((("phonon_seed", 0), "phonon_seed"), (("seed", 0), "membrane seed"),
                            (("thickness_A", 100.0), "differs from the scan's in thickness_A")):
        wrong = _small_library_config(source_run)
        setattr(wrong if change[0] == "phonon_seed" else wrong.bare_membrane.membrane, *change)
        with pytest.raises(ValueError, match=message):
            pacbed.estimate_cost(wrong)
    without = _small_library_config(_source_run(tmp_path / "no_membrane", rigid_bilayer, membrane=False))
    assert pacbed.estimate_cost(without)["multislice_passes"] == cost["multislice_passes"]
    (tmp_path / "source" / "relaxed.extxyz").unlink()
    with pytest.raises(FileNotFoundError, match="where that path exists"):
        pacbed.estimate_cost(cfg)


# --- 6b: blur, fit and rules ---------------------------------------------------------------------------

def _disk_bins(bins, centres, weights, alpha):
    """Analytic bin integrals of disks (total weight 1 per disk)."""
    size = np.full(2, bins.size_mrad)
    return sum(w * pacbed.aperture_weights(bins.centres_mrad - c, size, alpha, samples=101)
               for c, w in zip(centres, weights)) * bins.size_mrad ** 2 / (np.pi * alpha ** 2)


@pytest.mark.parametrize("flipped", [False, True])
def test_bin_scan_matches_the_template_bins(flipped):
    """A pattern with known disks in the template frame, sampled on the scan's grid (0.27 × 0.15
    mrad) after rotating and flipping them into the 4a frame, gives the analytic bins within
    3 % (limit set before the first run). Fractions of the incident beam stay fractions. A wrong
    flip must fail the limit."""
    wavelength, alpha, theta = 0.02508, 10.0, 2.0
    frame = {"frame_rotation_deg": 31.0, "flipped_about_x": flipped}
    bins = pacbed.detector_bins(pacbed.BinConfig(max_angle_mrad=40.0))
    centres = np.array([[0.0, 0.0], [8.8, 0.3], [-4.1, 17.5]])
    weights = [0.6, 0.25, 0.15]
    to_library = pacbed.scan_to_library_frame(np.eye(2), frame, theta)            # rows: the images of x and y
    np.testing.assert_allclose(to_library @ to_library.T, np.eye(2), atol=1e-12)
    scan_centres = centres @ to_library.T                                         # the inverse
    np.testing.assert_allclose(pacbed.scan_to_library_frame(scan_centres, frame, theta), centres, atol=1e-12)
    kx, ky = [np.arange(-n, n + 1) * step for step, n in ((1.0637e-2, 170), (6.1415e-3, 290))]
    points = 1e3 * wavelength * np.stack(np.meshgrid(kx, ky, indexing="ij"), axis=-1)
    spacing = 1e3 * wavelength * np.array([kx[1] - kx[0], ky[1] - ky[0]])
    pattern = sum(w * (np.hypot(*np.moveaxis(points - c, -1, 0)) <= alpha) for c, w in zip(scan_centres, weights))
    pattern = pattern * np.prod(spacing) / (np.pi * alpha ** 2)
    patterns = np.stack([[pattern, 0.5 * pattern]]).astype(np.float32)            # (1, 2, nkx, nky)
    exact = _disk_bins(bins, centres, weights, alpha)
    binned = pacbed.bin_scan(patterns, kx, ky, wavelength, frame, theta, bins)
    assert binned.shape == (1, 2, len(bins.centres_mrad))
    assert binned[0, 0].sum() == pytest.approx(pattern.sum(), rel=1e-5)
    np.testing.assert_allclose(binned[0, 1], 0.5 * binned[0, 0], rtol=1e-5)
    assert np.abs(binned[0, 0] - exact).sum() < 0.03
    wrong = pacbed.bin_scan(patterns, kx, ky, wavelength, {**frame, "flipped_about_x": not flipped}, theta, bins)
    assert np.abs(wrong[0, 0] - exact).sum() > 0.03


def test_membrane_kernel_recovers_a_known_blur():
    """A disk blurred by a known kernel gives that kernel back. Blurring templates never creates
    intensity, and the kernel "no scattering" changes nothing."""
    bins = pacbed.detector_bins(pacbed.BinConfig())
    disk = _disk_bins(bins, [np.zeros(2)], [1.0], 10.0)
    edges = np.linspace(1.0, np.hypot(*bins.centres_mrad.T).max() + 1.0, 13)
    weights = 0.3 * np.exp(-np.arange(12) / 2.0) / np.exp(-np.arange(12) / 2.0).sum()
    known = pacbed.MembraneKernel(unscattered=0.65, ring_edges_mrad=edges, ring_weights=weights, fit_residual=0.0)
    bare = pacbed.blur(disk, known, bins)
    fitted = pacbed.fit_membrane_kernel(bare, disk, bins)
    assert fitted.unscattered == pytest.approx(0.65, abs=1e-6) and fitted.fit_residual < 1e-6
    np.testing.assert_allclose(fitted.ring_edges_mrad, edges)
    np.testing.assert_allclose(fitted.ring_weights, weights, atol=1e-6)

    # one electron in the central bin: the ring weights are fractions of the beam, and nothing is lost
    point = (np.hypot(*bins.centres_mrad.T) == 0).astype(float)
    spread = pacbed.blur(point, known, bins)
    radius = np.hypot(*bins.centres_mrad.T)
    assert spread.min() >= 0 and spread[point > 0][0] == pytest.approx(0.65)
    for low, high, weight in zip(edges[:-2], edges[1:-1], weights):
        assert spread[(radius >= low) & (radius < high)].sum() == pytest.approx(weight, rel=1e-9)
    templates = np.random.default_rng(0).random((2, 3, len(point)))
    assert np.all(pacbed.blur(templates, known, bins).sum(-1) <= templates.sum(-1) * (0.95 + 1e-12))
    nothing = pacbed.MembraneKernel(1.0, edges, np.zeros(12), 0.0)
    np.testing.assert_allclose(pacbed.blur(templates, nothing, bins), templates)
    with pytest.raises(ValueError, match="more electrons"):
        pacbed.fit_membrane_kernel(1.2 * disk, disk, bins)


SYNTHETIC_FRAME = {"frame_rotation_deg": 31.0, "flipped_about_x": True}


class _Synthetic:
    """A made-up library with a known formula: smooth in the registry (harmonics the 6 × 6 grid can
    hold) and in the tilt (quadratic, which 3 Chebyshev nodes hold)."""

    a, theta, tilt_max = 3.3, 2.0, 6.0

    def __init__(self):
        rng = np.random.default_rng(5)
        self.bins = pacbed.detector_bins(pacbed.BinConfig(max_angle_mrad=16.0))
        n = len(self.bins.centres_mrad)
        self.base = np.exp(-np.hypot(*self.bins.centres_mrad.T) / 15.0)
        self.modes = np.array([[1, 0], [0, 1], [1, -1], [2, 0], [1, 1]])
        self.amplitude, self.phase = 0.12 * rng.random((5, n)), 2 * np.pi * rng.random((5, n))
        self.slope, self.coupling = 0.15 * (2 * rng.random((2, n)) - 1), 0.08 * (2 * rng.random((2, n)) - 1)
        nodes = bl.depth_nodes(self.tilt_max, 3)
        grid = bl.library_shift_grid(6)
        intensity = np.array([[[[self.intensity(f, np.array([x, y])) for y in nodes] for x in nodes]
                               for f in row] for row in grid])
        self.library = pacbed.PacbedLibrary(
            intensity=intensity, shifts_fractional=grid, tilt_nodes_mrad=nodes, bins=self.bins,
            bare_membrane=self.base, probe_disk=self.base, a_A=self.a, meta={})

    def intensity(self, f, tilt_library):
        """(n_bins,) at fractional registry f and tilt in the library frame."""
        scaled = np.asarray(tilt_library) / self.tilt_max
        waves = self.amplitude * np.cos(2 * np.pi * (self.modes @ f)[:, None] + self.phase)
        return self.base * (1 + waves.sum(0) + scaled @ self.slope + waves[0] / 0.12 * (scaled ** 2 @ self.coupling))

    def probability(self, u, tilt_scan):
        """(n_bins,) at U (structure frame) and tilt (4a frame), without the code under test for U."""
        from wse2_4dstem.structures.layers import lattice_vectors

        f = np.linalg.solve(lattice_vectors(self.a).T, bi.rotation(-self.theta) @ u)
        p = self.intensity(f, pacbed.scan_to_library_frame(np.asarray(tilt_scan, float), SYNTHETIC_FRAME, self.theta))
        return p / p.sum()

    def model(self):
        return pacbed.TemplateModel(self.library, SYNTHETIC_FRAME, self.theta, None)


@pytest.fixture(scope="module")
def synthetic():
    return _Synthetic()


def _mod_lattice(difference, lattice):
    """Lengths of (P, 2) vectors modulo the lattice, by brute force."""
    shifts = np.array([(i, j) for i in range(-3, 4) for j in range(-3, 4)]) @ lattice
    return np.linalg.norm(difference[:, None] + shifts, axis=-1).min(axis=1)


def test_fit_recovers_known_registries_and_tilt(synthetic):
    """Counts drawn from a smooth synthetic library, at known registries all over the cell (also
    near its edges) and a known tilt: the registries modulo the lattice and the tilt are recovered
    within the expected noise (Cramér–Rao bound, from the formula alone: rms error 0.7–1.3 × the
    bound, tilt within 5 σ plus the search step). With `fit_tilt` off and the wrong tilt, the
    registries are worse. Limits set before the first run."""
    rng = np.random.default_rng(1)
    model, electrons, tilt = synthetic.model(), 3000, np.array([1.0, 4.0])
    lattice = bi.top_lattice(synthetic.a, synthetic.theta)
    fractions = rng.random((120, 2))
    fractions[:4] = [[0.0, 0.0], [0.999, 0.5], [0.5, 0.001], [0.999, 0.999]]
    registries = fractions @ lattice
    p = np.array([synthetic.probability(u, tilt) for u in registries])
    np.testing.assert_allclose(model.log_probabilities(registries, tilt), np.log(p), atol=1e-9)

    def derivative(of, step):
        return np.stack([(of(step * e) - of(-step * e)) / (2 * step) for e in np.eye(2)])        # (2, n_bins)

    bounds, tilt_information = [], np.zeros((2, 2))
    for u, probability in zip(registries, p):
        by_u = derivative(lambda d: np.log(synthetic.probability(u + d, tilt)), 1e-4)
        by_tilt = derivative(lambda d: np.log(synthetic.probability(u, tilt + d)), 1e-3)
        bounds.append(np.trace(np.linalg.inv(electrons * (by_u * probability) @ by_u.T)))
        tilt_information += electrons * (by_tilt * probability) @ by_tilt.T
    bound = float(np.sqrt(np.mean(bounds)))
    counts = np.array([rng.multinomial(electrons, row) for row in p]).reshape(12, 10, -1)
    cfg = pacbed.StackingMapConfig()
    fit = pacbed.fit_map(counts, model, cfg, seed=0)
    error = _mod_lattice(np.moveaxis(fit.u, 0, -1).reshape(-1, 2) - registries, lattice)
    rms, tilt_sigma = np.sqrt(np.mean(error ** 2)), np.sqrt(np.trace(np.linalg.inv(tilt_information)))
    print(f"rms {rms:.4f} A, bound {bound:.4f}; tilt {fit.tilt_mrad.round(3)}, sigma {tilt_sigma:.3f}")
    assert 0.7 * bound < rms < 1.3 * bound
    assert np.linalg.norm(fit.tilt_mrad - tilt) < 5 * tilt_sigma + cfg.tilt_tolerance_mrad
    assert fit.seed == 0 and fit.log_likelihood.shape == fit.runner_up_gap.shape == (12, 10)
    assert (fit.runner_up_gap >= 0).all()

    exact = p.reshape(12, 10, -1)                                                # noise-free
    # a fine search step: with the default 0.01 Å, the step itself is the error at the right tilt
    fixed = {name: pacbed.fit_map(exact, model, pacbed.StackingMapConfig(
                 fit_tilt=False, tilt_mrad=list(value), registry_tolerance_A=1e-4), None)
             for name, value in (("right", tilt), ("wrong", np.zeros(2)))}
    errors = {name: np.median(_mod_lattice(np.moveaxis(f.u, 0, -1).reshape(-1, 2) - registries, lattice))
              for name, f in fixed.items()}
    assert errors["right"] < cfg.registry_tolerance_A and errors["wrong"] > 5 * errors["right"]


def test_a_tilt_on_the_edge_of_the_box_warns(synthetic):
    """Data with a tilt outside the box: the best tilt is on the edge, with a warning. A tilt inside
    it doesn't warn, and the model refuses one outside."""
    import warnings

    model = synthetic.model()
    registries = np.random.default_rng(2).random((12, 2)) @ model.lattice

    def data(tilt_library):
        tilt = model.tilt_to_scan(np.array(tilt_library))
        return np.array([synthetic.probability(u, tilt) for u in registries]).reshape(4, 3, -1)

    with pytest.warns(UserWarning, match="edge of the tilt box"):
        pacbed.fit_map(data([8.0, 0.0]), model, pacbed.StackingMapConfig(), None)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fit = pacbed.fit_map(data([3.0, -2.0]), model, pacbed.StackingMapConfig(), None)
    np.testing.assert_allclose(model.tilt_to_library(fit.tilt_mrad), [3.0, -2.0], atol=0.2)
    with pytest.raises(ValueError, match="outside the library's tilt box"):
        model.log_probabilities(registries, model.tilt_to_scan(np.array([0.0, 6.5])))


def test_windows_are_whole_and_don_t_wrap():
    """`window_sums` against a loop; no periodic wrap-around. (That the noise is shared by
    overlapping windows is checked in the end-to-end test.)"""
    values = np.random.default_rng(0).random((6, 5, 4))
    summed = pacbed.window_sums(values, 3)
    assert summed.shape == (4, 3, 4)
    for i in range(4):
        for j in range(3):
            np.testing.assert_allclose(summed[i, j], values[i:i + 3, j:j + 3].sum((0, 1)))
    with pytest.raises(ValueError, match="does not fit"):
        pacbed.window_sums(values, 6)


def _score(u, truth, rigid, lattice, tilt=(0.0, 0.0)):
    fit = pacbed.StackingFit(u=u, tilt_mrad=np.array(tilt), log_likelihood=np.zeros(u.shape[1:]),
                             runner_up_gap=np.zeros(u.shape[1:]), seed=0)
    return pacbed.score(fit, truth, rigid, lattice, np.zeros(2), pacbed.StackingRules())


def _verdict(entry, **scan):
    return pacbed.judge([entry], {"membrane": True, "tilted": False, "approved": True, **scan}, pacbed.StackingRules())


def test_labels_and_scores_on_made_up_maps():
    """Perfect maps pass, and one shift by a lattice vector changes nothing. Swapping the two domain
    labels fails R1, and so does 10.1 % wrong overall, or 20.1 % wrong for one label. A label without
    any clear window gives "not decidable", not a pass. The rigid twist itself gives error/reconstruction
    1, so it is not "better than rigid". A constant shift doesn't change the aligned error."""
    lattice = bi.top_lattice(3.3, 2.0)
    centres = np.array([[0.0, 0.0], [1 / 3, 1 / 3], [2 / 3, 2 / 3]]) @ lattice
    index, distance = pacbed.label_stackings(centres.T + (2 * lattice[0] - lattice[1])[:, None], lattice)
    assert index.tolist() == [0, 1, 2] and distance.max() < 1e-12

    # a relaxed moiré: the rigid twist plus a smooth reconstruction, over one moiré period
    period = 3.3 / (2 * np.sin(np.radians(1.0)))
    x, y = [np.linspace(0, length, n, endpoint=False) for length, n in ((period, 48), (period * np.sqrt(3) / 2, 41))]
    rigid = bi.rigid_twist_displacement(bi.grid_points(x, y), 2.0)
    g = np.linalg.inv(lattice)                                                  # columns: reciprocal vectors
    phases = 2 * np.pi * np.einsum("jp,j...->p...", np.column_stack([g, -g.sum(axis=1)]), rigid)
    directions = np.column_stack([g, -g.sum(axis=1)]) / np.linalg.norm(g[:, 0])
    reconstruction = 0.15 * np.einsum("jp,p...->j...", directions, np.sin(phases))
    truth = rigid + reconstruction

    perfect = _score(truth + (lattice[0] - 2 * lattice[1])[:, None, None], truth, rigid, lattice)
    assert min(perfect["clear_windows"].values()) > 0
    assert perfect["registry_error_median_A"] < 1e-9 and perfect["right"] == 1.0
    assert perfect["aligned_error_A"] < 1e-9 and perfect["correlation"] == pytest.approx(1.0)
    verdict = _verdict(perfect)
    assert (verdict["R1"], verdict["R2"], verdict["R2_measures_relaxation"]) == (True, True, True)

    shifted = _score(truth + np.array([0.2, -0.1])[:, None, None], truth, rigid, lattice)
    assert shifted["registry_error_median_A"] == pytest.approx(np.hypot(0.2, 0.1))
    assert shifted["aligned_error_A"] < 1e-9

    as_rigid = _score(rigid.copy(), truth, rigid, lattice)
    assert as_rigid["error_over_reconstruction"] == pytest.approx(1.0, abs=5e-3)
    assert _verdict(as_rigid)["R2"] is False and _verdict(as_rigid)["R2_measures_relaxation"] is False

    swapped = _score(-truth, truth, rigid, lattice)                             # U → −U swaps the domains
    assert swapped["right_each"]["AA"] == 1.0 and swapped["right_each"]["domain_1"] == 0.0
    assert swapped["confusion"][1][2] > 0 and _verdict(swapped)["R1"] is False

    def labelled(counts, wrong):
        """`counts` clear windows per label, the first `wrong` of each put in the next label."""
        true = np.concatenate([np.full(c, i) for i, c in enumerate(counts)])
        fitted = np.concatenate([np.where(np.arange(c) < w, (i + 1) % 3, i) for i, (c, w) in enumerate(zip(counts, wrong))])
        place = lambda labels: centres[labels].T[:, :, None]                    # noqa: E731
        return _score(place(fitted), place(true), np.zeros((2, len(true), 1)), lattice)

    assert _verdict(labelled([334, 333, 333], [34, 33, 33]))["R1"] is True       # 10.0 % wrong
    assert _verdict(labelled([334, 333, 333], [34, 34, 33]))["R1"] is False      # 10.1 %
    assert _verdict(labelled([1000, 1000, 1000], [0, 200, 0]))["R1"] is True     # 20.0 % of one label
    assert _verdict(labelled([1000, 1000, 1000], [0, 201, 0]))["R1"] is False    # 20.1 %
    assert _verdict(labelled([500, 500, 0], [0, 0, 0]))["R1"] == "not decidable"
    assert _verdict(labelled([500, 500, 0], [0, 300, 0]))["R1"] is False


def test_rules_need_every_seed_and_only_apply_to_their_scan():
    """One bad seed out of five fails a rule. R0 is judged only without SiNx, R1 and R2 only with
    SiNx and no tilt, R3 only with SiNx and a tilt. Anything but the approved settings (noise-free
    runs too) never gives a verdict."""
    good = {"registry_error_median_A": 0.5, "right": 0.9, "right_each": {"AA": 0.8, "domain_1": 0.9, "domain_2": 1.0},
            "error_over_reconstruction": 0.5, "correlation": 0.8, "tilt_error_mrad": 1.0}
    rules = pacbed.StackingRules()

    def judge(bad=None, approved=True, **scan):
        scores = [dict(good) for _ in range(5)]
        scores[3].update(bad or {})
        return pacbed.judge(scores, {"approved": approved, **scan}, rules)

    control, main = {"membrane": False, "tilted": False}, {"membrane": True, "tilted": False}
    tilted = {"membrane": True, "tilted": True}
    nothing = {"R0": None, "R1": None, "R2": None, "R2_measures_relaxation": None, "R3": None}
    assert judge(**control) == {**nothing, "R0": True}                           # exactly on the limits: a pass
    assert judge(**main) == {**nothing, "R1": True, "R2": True, "R2_measures_relaxation": True}
    assert judge(**tilted) == {**nothing, "R3": True}
    assert judge(membrane=False, tilted=True) == nothing
    assert judge({"registry_error_median_A": 0.501}, **control)["R0"] is False
    assert judge({"right": 0.899}, **main)["R1"] is False
    assert judge({"right": 0.899}, **tilted)["R3"] is False
    assert judge({"tilt_error_mrad": 1.01}, **tilted)["R3"] is False
    worse = judge({"error_over_reconstruction": 0.6}, **main)
    assert worse["R2"] is True and worse["R2_measures_relaxation"] is False
    assert judge({"correlation": 0.79}, **main)["R2_measures_relaxation"] is False
    assert judge({"error_over_reconstruction": 1.0}, **main)["R2"] is False
    for scan in (control, main, tilted):
        assert judge(approved=False, **scan) == nothing

    inputs = {"run": "a", "library": "b", "groundtruth": "c"}
    assert pacbed._approved_settings(pacbed.StackingMapConfig(**inputs))
    for other in ({"dose_e": None}, {"dose_e": 1e3}, {"window": 4}, {"seeds": [0, 1]}, {"fit_tilt": False},
                  {"membrane_blur": False}, {"rules": pacbed.StackingRules(min_right=0.5)}):
        assert not pacbed._approved_settings(pacbed.StackingMapConfig(**inputs, **other))


@pytest.mark.slow
@pytest.mark.parametrize("flipped, tilt_mrad", [(False, 0.0), (True, 4.0)])
def test_end_to_end_on_a_really_twisted_stack(flipped, tilt_mrad, tmp_path, monkeypatch):
    """A simulated scan of a rigid 5° 3+3 stack (upright; and turned over like an exit-side run, with
    a 4 mrad tilt), a 6a library for it, and all of 6b, noise-free: pins every frame, mirror and
    sign against abTEM. Limits set before the first run, as R0 and R3: median registry error
    ≤ 0.5 Å and tilt within 1 mrad. The mirrored registry (−U) must be worse than that limit. The
    windows cover whole unit cells (6 × 6 positions in √3a × 2a), so that the averaging is complete.

    Also: the fit doesn't see 2c (identical with and without it), the noise is drawn per position
    and shared by overlapping windows, and a library that doesn't match the scan is refused."""
    from wse2_4dstem.groundtruth.fields import GroundTruthConfig, compute_all, save_maps
    from wse2_4dstem.materials import load_material
    from wse2_4dstem.runs import start_run
    from wse2_4dstem.sim import fourdstem, moire
    from wse2_4dstem.sites import Site
    from wse2_4dstem.storage import load_json, save_json, save_zarr
    from wse2_4dstem.structures.twisted import TwistedStackConfig, build_twisted_stack

    atoms = build_twisted_stack(TwistedStackConfig(theta_deg=5.0, n_bottom=3, n_top=3, interface="parallel"))
    a = float(atoms.info["a_used"])
    source = _source_run(tmp_path / "scan", atoms, membrane=False)
    record, summary = load_json(source / "run.json"), load_json(source / "summary.json")
    cfg = from_dict(MoireFourDSTEMConfig, record["config"])
    cfg.potential.n_frozen_phonons = 1
    cfg.scan.region, cfg.scan.gpts = "custom", [24, 21]
    cfg.scan.start_A, cfg.scan.end_A = [0.0, 0.0], [24 * a * np.sqrt(3) / 6, 21 * a / 3]
    cell = moire.assemble(moire.prepare_cell(atoms),
                          moire.MembraneConfig(thickness_A=0.0, side="exit") if flipped else None)
    cell = moire.apply_specimen_tilt(cell, moire.SpecimenTiltConfig(angle_mrad=tilt_mrad))
    patterns = fourdstem.simulate_scan(cell, load_material("wse2"), cfg, *moire.scan_region(cell, cfg))
    save_zarr(patterns, source / "patterns.zarr")
    from wse2_4dstem.config import to_dict

    save_json(source / "run.json", {"config": to_dict(cfg)})
    save_json(source / "summary.json", {**summary, "frame": {
        key: cell.info[key] for key in ("frame_rotation_deg", "orthogonalisation_shear", "flipped_about_x",
                                        "specimen_tilt_mrad", "tilt_pivot_A") if key in cell.info}})
    groundtruth = tmp_path / "groundtruth.npz"
    save_maps(compute_all(atoms, GroundTruthConfig(grid_spacing_A=1.0)), groundtruth)

    site = Site(name="test", data_root=str(tmp_path))
    library_cfg = pacbed.PacbedLibraryConfig(run=str(source), shifts=6, repeats=[4, 3], tilt_points=4,
                                             tilt_max_mrad=5.0, n_frozen_phonons=1)
    library_cfg.bins.max_angle_mrad = 50.0
    library_cfg.bare_membrane.cell_A, library_cfg.bare_membrane.positions = [15.0, 15.0], [1, 1]
    library_run = start_run("pacbed_library", library_cfg, site=site)
    pacbed.build_library(library_cfg, library_run)

    map_cfg = pacbed.StackingMapConfig(run=str(source), library=str(library_run.run_dir), window=6, dose_e=None,
                                       groundtruth=str(groundtruth))
    run = start_run("stacking_map", map_cfg, site=site, name="with")
    result = pacbed.run_stacking_map(map_cfg, run)
    entry = result["scores"][0]
    with np.load(run.path("stacking_map.npz")) as data:
        u, truth, seeds, xy = data["u"][0], data["u_groundtruth"], data["seeds"], data["xy_structure"]
    lattice = bi.top_lattice(a, float(atoms.info["theta_actual"]))
    mirrored = np.median(_mod_lattice(np.moveaxis(-u - truth, 0, -1).reshape(-1, 2), lattice))
    print(f"flipped {flipped}: median {entry['registry_error_median_A']:.3f} A, -U {mirrored:.3f} A, tilt "
          f"{np.round(entry['tilt_mrad'], 2)} (true 0, {tilt_mrad}), error {entry['tilt_error_mrad']:.2f} mrad, "
          f"labels {entry['confusion']}")
    assert seeds.tolist() == [-1] and xy.shape == (19, 16, 2) and u.shape == truth.shape == (2, 19, 16)
    assert entry["registry_error_median_A"] <= 0.5 < mirrored
    assert entry["tilt_error_mrad"] <= 1.0
    assert set(result["verdict"].values()) == {None}                            # not the approved settings

    # 2c is only used for the score; the noise is per position
    seen = []
    monkeypatch.setattr(pacbed, "fit_map", lambda counts, model, cfg, seed: (seen.append(counts), fake)[1])
    fake = pacbed.StackingFit(u, np.array(entry["tilt_mrad"]), np.zeros((19, 16)), np.zeros((19, 16)), None)
    noisy = pacbed.StackingMapConfig(run=map_cfg.run, library=map_cfg.library, window=6, dose_e=1e3, seeds=[7])
    pacbed.run_stacking_map(noisy, start_run("stacking_map", noisy, site=site, name="noisy"))
    scan = bi.load_scan(source)
    binned = pacbed.bin_scan(scan.patterns, scan.kx, scan.ky, scan.wavelength_A, scan.frame,
                             float(atoms.info["theta_actual"]), pacbed.load_library(map_cfg.library).bins)
    drawn = 1e3 * bi.add_shot_noise([binned], 1e3, 7)[0]
    np.testing.assert_allclose(seen[0][2, 3], drawn[2:8, 3:9].sum((0, 1)))
    np.testing.assert_allclose(seen[0][3, 3] - seen[0][2, 3], (drawn[8, 3:9] - drawn[2, 3:9]).sum(0), atol=1e-9)
    monkeypatch.undo()
    blind = pacbed.StackingMapConfig(run=map_cfg.run, library=map_cfg.library, window=6, dose_e=None)
    blind_run = start_run("stacking_map", blind, site=site, name="without")
    without = pacbed.run_stacking_map(blind, blind_run)
    assert "scores" not in without and "verdict" not in without
    with np.load(blind_run.path("stacking_map.npz")) as data:
        np.testing.assert_array_equal(data["u"][0], u)
        np.testing.assert_array_equal(data["tilt_mrad"][0], entry["tilt_mrad"])
        assert "u_groundtruth" not in data.files

    # a library for another scan is refused
    library, config = pacbed.load_library(map_cfg.library), load_json(source / "run.json")["config"]
    pacbed.check_matches(library, scan, config)
    for change, message in (({"potential": {**config["potential"], "seed": 1}}, "same phonon seed"),
                            ({"membrane": {"seed": 1, "thickness_A": 200.0}}, "same membrane seed")):
        with pytest.raises(ValueError, match=message):
            pacbed.check_matches(library, scan, {**config, **change})
    from dataclasses import replace

    for bad, message in ((replace(scan, semiangle_mrad=9.0), "α"), (replace(scan, kx=scan.kx[20:-20]), "detector reaches"),
                         (replace(scan, frame={**scan.frame, "flipped_about_x": not flipped}), "flipped"),
                         (replace(scan, frame={**scan.frame, "specimen_tilt_mrad": 9.0}), "outside")):
        with pytest.raises(ValueError, match=message):
            pacbed.check_matches(library, bad, config)
