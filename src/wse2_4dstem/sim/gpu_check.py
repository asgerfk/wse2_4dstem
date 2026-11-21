"""GPU check (task 00): does CuPy work on the GPU node, and does abTEM give the same 4D-STEM
patterns on the GPU as on the CPU?

Run once per new GPU queue / CUDA module / CuPy version, before trusting GPU production runs:

    python scripts/submit.py scripts/00_gpu_check.py gpu_check/default.yaml --gpus 1 --walltime 0:30 --submit

Output: ``gpu_check.json`` in the run directory (environment, FFT agreement, per-case CPU-vs-GPU
agreement and wall times). The CPU/GPU timings also give a first speed-up figure for planning
the moiré runs — against the job's few CPU cores, not a full CPU node.
"""
from __future__ import annotations

import os
import subprocess
import time
import traceback
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from wse2_4dstem.runs import Run
    from wse2_4dstem.sim.fourdstem import FourDSTEMConfig


@dataclass
class GPUCheckConfig:
    # fourdstem config (task 1b, relative to configs/) → its KEY=VALUE overrides (as --set), which
    # keep the CPU half short. Each case runs on both devices; together they cover the
    # multislice and the PRISM path with the production potential settings.
    cases: dict[str, list[str]] = field(default_factory=lambda: {
        "fourdstem/monolayer_large_alpha.yaml": ["scan.step_A=0.5"],
        "fourdstem/monolayer_small_alpha.yaml": ["scan.step_A=0.5", "structure.lateral_extent_A=60"],
    })
    fft_shape: list[int] = field(default_factory=lambda: [2048, 2048])
    fft_rtol: float = 1e-5        # max |cupy − numpy| / max |numpy| for a complex64 FFT
    pattern_rtol: float = 1e-4    # max |GPU − CPU| / max(CPU) over each 4D dataset
    seed: int = 0


def _cuda_version(code: int) -> str:
    """CUDA's integer version (1000·major + 10·minor) → "major.minor", e.g. 12040 → "12.4"."""
    return f"{code // 1000}.{(code % 1000) // 10}"


def _error(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def environment_report() -> dict[str, Any]:
    """What the job actually got: CuPy version, CUDA runtime and driver versions, device name,
    total memory, the loaded modules ($LOADEDMODULES) and the ``nvidia-smi`` summary.
    Never raises: missing pieces are reported as None, failures in ``error``."""
    report: dict[str, Any] = {
        "cupy": None, "cuda_runtime": None, "cuda_driver": None, "gpu": None,
        "gpu_memory_GB": None, "nvidia_smi": None, "error": None,
        "loaded_modules": os.environ.get("LOADEDMODULES"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cpu_threads": os.environ.get("LSB_DJOB_NUMPROC") or os.cpu_count(),
    }
    try:
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30)
        report["nvidia_smi"] = (smi.stdout or smi.stderr).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        report["nvidia_smi"] = _error(exc)

    try:
        import cupy

        report["cupy"] = cupy.__version__
        runtime = cupy.cuda.runtime
        report["cuda_runtime"] = _cuda_version(runtime.runtimeGetVersion())
        report["cuda_driver"] = _cuda_version(runtime.driverGetVersion())
        props = runtime.getDeviceProperties(cupy.cuda.Device().id)
        name = props["name"]
        report["gpu"] = name.decode() if isinstance(name, bytes) else str(name)
        report["gpu_memory_GB"] = round(props["totalGlobalMem"] / 1e9, 1)
    except Exception as exc:       # ImportError, CUDARuntimeError (no device / driver too old), ...
        report["error"] = _error(exc)
    return report


def fft_agreement(shape: tuple[int, int], rtol: float, seed: int = 0) -> dict[str, Any]:
    """2D FFT of the same random complex64 array with cupy and with numpy in double precision:
    max relative difference, pass/fail against `rtol`, and the time of each (GPU time after a
    warm-up call that builds the cuFFT plan, synchronised)."""
    import cupy

    rng = np.random.default_rng(seed)
    x = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)

    start = time.perf_counter()
    reference = np.fft.fft2(x.astype(np.complex128))
    cpu_s = time.perf_counter() - start

    x_gpu = cupy.asarray(x)
    cupy.fft.fft2(x_gpu)                               # warm-up: plan creation
    cupy.cuda.Device().synchronize()
    start = time.perf_counter()
    result = cupy.fft.fft2(x_gpu)
    cupy.cuda.Device().synchronize()
    gpu_s = time.perf_counter() - start

    rel = float(np.max(np.abs(cupy.asnumpy(result) - reference)) / np.max(np.abs(reference)))
    return {"shape": list(shape), "max_rel_diff": rel, "rtol": rtol, "passed": rel <= rtol,
            "cpu_s": cpu_s, "gpu_s": gpu_s}


def compare_devices(cfg: "FourDSTEMConfig", rtol: float) -> dict[str, Any]:
    """Run the same 4D-STEM scan (fourdstem.run_scan, no run dir) with abTEM on the CPU and on
    the GPU; return max relative difference, pass/fail against `rtol`, both wall times and the
    dataset shape. abTEM's device setting is restored afterwards.

    Frozen phonons don't add noise to the comparison: abTEM 1.0.9 draws the displacements with
    NumPy's generator from the configured seed (FrozenPhonons.randomize), on both devices.
    """
    import abtem

    from wse2_4dstem.sim.fourdstem import run_scan
    from wse2_4dstem.structures.stacks import build_from_spec

    atoms = build_from_spec(cfg.structure)
    previous = abtem.config.get("device")
    arrays: dict[str, np.ndarray] = {}
    seconds: dict[str, float] = {}
    try:
        for device in ("cpu", "gpu"):
            abtem.config.set({"device": device})
            start = time.perf_counter()
            patterns = run_scan(atoms, cfg)             # returns host (NumPy) data on both devices
            seconds[device] = time.perf_counter() - start
            arrays[device] = np.asarray(patterns.array)
    finally:
        abtem.config.set({"device": previous})

    cpu, gpu = arrays["cpu"], arrays["gpu"]
    if cpu.shape != gpu.shape:
        return {"passed": False, "error": f"shapes differ: cpu {cpu.shape}, gpu {gpu.shape}"}
    rel = float(np.max(np.abs(gpu - cpu)) / np.max(np.abs(cpu)))
    return {"method": cfg.method, "n_atoms": len(atoms), "shape": list(cpu.shape),
            "max_rel_diff": rel, "rtol": rtol, "passed": rel <= rtol,
            "cpu_s": seconds["cpu"], "gpu_s": seconds["gpu"],
            "speedup": seconds["cpu"] / seconds["gpu"]}


def run_gpu_check(cfg: GPUCheckConfig, run: "Run") -> dict[str, Any]:
    """Environment → FFT → every case; write ``gpu_check.json``; return it with an overall
    ``passed`` flag. If CuPy cannot be imported, the report says so and ``passed`` is False
    (the remaining checks are skipped, not crashed); a failing step is recorded with its
    traceback and the remaining steps still run."""
    from wse2_4dstem.cli import apply_overrides
    from wse2_4dstem.config import from_dict, load_yaml
    from wse2_4dstem.sim.fourdstem import FourDSTEMConfig

    env = environment_report()
    report: dict[str, Any] = {"environment": env, "fft": None, "cases": {}, "passed": False}
    print("[gpu] " + ", ".join(f"{key} {env[key]}" for key in
                               ("gpu", "gpu_memory_GB", "cupy", "cuda_runtime", "cuda_driver")))
    run.annotate(device="gpu", gpu=env["gpu"])

    def save() -> dict[str, Any]:
        run.write_json("gpu_check.json", report)
        return report

    if env["error"] is not None:
        print(f"[gpu] CuPy/CUDA unusable: {env['error']}")
        return save()

    steps: list[bool] = []
    try:
        report["fft"] = fft_agreement(tuple(cfg.fft_shape), cfg.fft_rtol, cfg.seed)
    except Exception:
        report["fft"] = {"passed": False, "error": traceback.format_exc()}
    steps.append(report["fft"]["passed"])
    print(f"[fft] {_summary(report['fft'])}")
    save()

    for case, overrides in cfg.cases.items():
        try:
            case_cfg = from_dict(FourDSTEMConfig, apply_overrides(load_yaml(case), overrides))
            result = compare_devices(case_cfg, cfg.pattern_rtol)
        except Exception:
            result = {"passed": False, "error": traceback.format_exc()}
        result["overrides"] = list(overrides)
        report["cases"][case] = result
        steps.append(result["passed"])
        print(f"[case] {case}: {_summary(result)}")
        save()                                   # partial report survives a later crash

    report["passed"] = all(steps)
    print(f"[gpu] {'PASSED' if report['passed'] else 'FAILED'}")
    return save()


def _summary(result: dict[str, Any]) -> str:
    if "error" in result:
        return "ERROR\n" + result["error"]
    text = (f"{'ok' if result['passed'] else 'FAIL'}, max rel diff {result['max_rel_diff']:.2e} "
            f"(rtol {result['rtol']:.0e}), cpu {result['cpu_s']:.1f} s, gpu {result['gpu_s']:.2f} s")
    return text
