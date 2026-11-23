"""Shared fixtures: a rigid twisted bilayer and simulated 4a-style scans of it (slow; built once
per session and only when a test asks for them)."""
from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def rigid_bilayer():
    """Rigid 5° bilayer (default antiparallel interface; moiré period ≈ 37.6 Å)."""
    from wse2_4dstem.structures.twisted import TwistedStackConfig, build_twisted_stack

    return build_twisted_stack(TwistedStackConfig(theta_deg=5.0, n_bottom=1, n_top=1))


def _scan_run(root: Path, atoms, flipped: bool) -> dict:
    """A 4a-style run directory (patterns.zarr, run.json, summary.json) of a coarse multislice
    4D-STEM scan of `atoms` (no membrane; turned over like an exit-side membrane run if
    `flipped`), plus the 2c maps of `atoms`."""
    from wse2_4dstem.cli import apply_overrides
    from wse2_4dstem.config import from_dict, load_yaml, to_dict
    from wse2_4dstem.groundtruth.fields import GroundTruthConfig, compute_all, save_maps
    from wse2_4dstem.materials import load_material
    from wse2_4dstem.sim import fourdstem, moire
    from wse2_4dstem.storage import save_json, save_zarr

    cfg = from_dict(moire.MoireFourDSTEMConfig, apply_overrides(load_yaml("fourdstem_moire/small_alpha.yaml"), [
        "potential.sampling_A=0.1", "potential.slicing=1.0", "potential.n_frozen_phonons=1",
        "probe.semiangle_mrad=2.5", "scan.step_A=3.0", "detector.max_angle_mrad=40"]))
    membrane = moire.MembraneConfig(thickness_A=0.0, side="exit") if flipped else None
    cell = moire.assemble(moire.prepare_cell(atoms), membrane)
    start, end, gpts = moire.scan_region(cell, cfg)
    patterns = fourdstem.simulate_scan(cell, load_material("wse2"), cfg, start, end, gpts)

    run_dir = root / "fourdstem_moire" / "rigid"
    save_zarr(patterns, run_dir / "patterns.zarr")
    save_json(run_dir / "run.json", {"config": to_dict(cfg)})
    save_json(run_dir / "summary.json", {
        "structure": "",
        "structure_info": {key: atoms.info[key] for key in
                           ("material", "n_bottom", "n_top", "interface", "theta_actual", "a_used",
                            "moire_period_A")},
        "frame": {key: cell.info[key] for key in ("frame_rotation_deg", "orthogonalisation_shear", "flipped_about_x")}})
    groundtruth = root / "groundtruth.npz"
    save_maps(compute_all(atoms, GroundTruthConfig(grid_spacing_A=1.0)), groundtruth)
    return {"root": root, "run_dir": run_dir, "groundtruth": groundtruth, "cell": cell}


@pytest.fixture(scope="session")
def rigid_scan_run(rigid_bilayer, tmp_path_factory):
    return _scan_run(tmp_path_factory.mktemp("rigid_scan"), rigid_bilayer, flipped=False)


@pytest.fixture(scope="session")
def rigid_scan_run_flipped(rigid_bilayer, tmp_path_factory):
    return _scan_run(tmp_path_factory.mktemp("rigid_scan_flipped"), rigid_bilayer, flipped=True)


@pytest.fixture(scope="session")
def depth_scan_run(tmp_path_factory):
    """Scan (as above, upright) of a 5° parallel 2+2 stack whose layers carry a known in-plane
    field f(r) = 0.12 Å·(sin 2πf₁, sin 2πf₂) of the supercell coordinates, scaled by depth:
    +w[j]·f on the top layer at depth j, −w[j]·f on the bottom one, w = (1, 0.3)."""
    import numpy as np

    from wse2_4dstem.structures import LAYER, POSITIONS_RIGID
    from wse2_4dstem.structures.twisted import TwistedStackConfig, build_twisted_stack

    atoms = build_twisted_stack(TwistedStackConfig(theta_deg=5.0, n_bottom=2, n_top=2, interface="parallel"))
    rigid = np.asarray(atoms.arrays[POSITIONS_RIGID])[:, :2]
    field = 0.12 * np.sin(2 * np.pi * rigid @ np.linalg.inv(np.asarray(atoms.cell)[:2, :2]))
    layer = np.asarray(atoms.arrays[LAYER])
    weight = np.array([1.0, 0.3])[np.where(layer >= 2, layer - 2, 1 - layer)] * np.where(layer >= 2, 1.0, -1.0)
    positions = atoms.get_positions()
    positions[:, :2] += weight[:, None] * field
    atoms.set_positions(positions)
    return _scan_run(tmp_path_factory.mktemp("depth_scan"), atoms, flipped=False)
