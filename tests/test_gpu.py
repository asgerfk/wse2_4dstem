"""GPU check (task 00). Most of it needs a CUDA GPU; the config test runs everywhere."""
from __future__ import annotations

import pytest

from wse2_4dstem.cli import apply_overrides
from wse2_4dstem.config import from_dict, load_yaml
from wse2_4dstem.runs import start_run
from wse2_4dstem.sim.fourdstem import FourDSTEMConfig
from wse2_4dstem.sim.gpu_check import GPUCheckConfig, _cuda_version, run_gpu_check
from wse2_4dstem.sites import Site
from wse2_4dstem.storage import load_json


def test_gpu_check_config_and_its_cases_load():
    """Every case named in the default check config is a valid 1b config after the overrides."""
    cfg = from_dict(GPUCheckConfig, load_yaml("gpu_check/default.yaml"))
    assert cfg.cases
    assert cfg == GPUCheckConfig()                # the dataclass defaults are the timed cases
    for case, overrides in cfg.cases.items():
        from_dict(FourDSTEMConfig, apply_overrides(load_yaml(case), overrides))


def test_cuda_version_decoding():
    assert _cuda_version(12040) == "12.4"
    assert _cuda_version(11080) == "11.8"


def test_check_without_cupy_fails_cleanly_and_writes_its_report(tmp_path):
    """On a node without CuPy the job must not crash: report written, passed False."""
    try:
        import cupy  # noqa: F401
        pytest.skip("CuPy is installed")
    except ImportError:
        pass
    run = start_run("gpu_check", GPUCheckConfig(), site=Site(name="t", data_root=str(tmp_path)))
    report = run_gpu_check(GPUCheckConfig(), run)
    assert report["passed"] is False
    assert "cupy" in report["environment"]["error"].lower()
    assert load_json(run.run_dir / "gpu_check.json")["passed"] is False


@pytest.mark.gpu
def test_cupy_fft_matches_numpy():
    from wse2_4dstem.sim.gpu_check import fft_agreement

    result = fft_agreement((256, 256), rtol=1e-5)
    assert result["passed"], result


@pytest.mark.gpu
@pytest.mark.slow
def test_multislice_scan_is_the_same_on_cpu_and_gpu():
    """Two devices, one answer: a coarse monolayer scan agrees to pattern_rtol."""
    from wse2_4dstem.sim.gpu_check import compare_devices

    data = apply_overrides(load_yaml("fourdstem/monolayer_large_alpha.yaml"), ["scan.step_A=1.0"])
    result = compare_devices(from_dict(FourDSTEMConfig, data), rtol=1e-4)
    assert result["passed"], result
