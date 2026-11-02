"""Run directories and run.json (phase 0)."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from wse2_4dstem.runs import RUN_SCHEMA_VERSION, git_state, package_versions, start_run
from wse2_4dstem.sites import Site
from wse2_4dstem.storage import load_json, save_json
from wse2_4dstem.structures.stacks import StackSpec


@pytest.fixture
def site(tmp_path):
    return Site(name="test", data_root=str(tmp_path), n_threads=1)


def test_run_json_contains_config_git_versions_site_seed(site):
    spec = StackSpec(n_layers=3)
    run = start_run("unit_test", spec, name="demo", site=site, seed=7)

    record = load_json(run.run_dir / "run.json")
    assert record["run_schema_version"] == RUN_SCHEMA_VERSION
    assert record["task"] == "unit_test" and record["name"] == "demo"
    assert record["seed"] == 7 and record["site"] == "test"
    assert record["config"] == dataclasses.asdict(spec)
    assert record["status"] == "running"
    assert set(record["versions"]) >= {"wse2_4dstem", "abtem", "ase"}
    assert run.run_dir.name.startswith("demo_")

    run.finish()
    assert load_json(run.run_dir / "run.json")["status"] == "ok"


def test_dry_run_creates_nothing(site, capsys):
    run = start_run("unit_test", StackSpec(), name="demo", site=site, dry_run=True)
    assert run.dry_run and not run.run_dir.exists()
    assert "n_layers" in capsys.readouterr().out          # resolved config is printed
    assert run.path("x.json").parent.exists() is False
    run.finish()                                          # must be a no-op


def test_resume_reuses_directory_and_appends_history(site):
    first = start_run("unit_test", StackSpec(), name="demo", site=site)
    first.finish()

    second = start_run("unit_test", StackSpec(n_layers=2), name="demo", site=site,
                       resume=first.run_dir)
    assert second.run_dir == first.run_dir
    record = load_json(second.run_dir / "run.json")
    assert len(record["history"]) == 1
    assert record["history"][0]["status"] == "ok"


def test_resume_of_missing_directory_raises(site, tmp_path):
    with pytest.raises(FileNotFoundError):
        start_run("unit_test", StackSpec(), site=site, resume=tmp_path / "nope")


def test_save_json_roundtrips_numpy_and_tuple_keys(tmp_path):
    payload = {(1, -1): np.float32(2.5), "array": np.arange(3), "nested": {(0, 2): np.int64(4)}}
    path = save_json(tmp_path / "data", payload)

    plain = load_json(path)
    assert plain["(1, -1)"] == pytest.approx(2.5) and plain["array"] == [0, 1, 2]

    restored = load_json(path, tuple_keys=True)
    assert restored[(1, -1)] == pytest.approx(2.5)
    assert restored["nested"][(0, 2)] == 4


def test_git_state_and_versions_are_readable():
    state = git_state()
    assert set(state) == {"commit", "branch", "dirty"}
    assert package_versions(("numpy",))["numpy"] is not None
