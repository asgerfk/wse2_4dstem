"""abTEM simulation wrappers (potentials, 4D-STEM scans, plane-wave diffraction)."""
from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from wse2_4dstem.runs import Run
    from wse2_4dstem.sites import Site


def configure_device(site: "Site | None" = None, run: "Run | None" = None) -> str:
    """Point abTEM at the site's device ("cpu"/"gpu"); returns the device actually used.

    Falls back to the CPU with a warning when a site asks for a GPU but CuPy is missing,
    so a job never dies at the end of a queue wait for a missing import. With `run`, the
    device actually used (and the GPU name, if any) is written to run.json, so a silent
    fallback shows up there and not only in the log.
    """
    # abTEM 1.0.9 needs nothing else for the GPU: with device "gpu" the arrays are CuPy and its
    # FFT dispatch uses cupy.fft (the "fft: fftw" setting only applies to NumPy arrays). GPU
    # chunking uses abTEM's "dask.chunk-size-gpu" (default 512 MB); left at the default.
    import abtem

    from wse2_4dstem.sites import current_site

    site = site or current_site()
    device = (site.device or "cpu").lower()
    if device == "gpu":
        try:
            import cupy  # noqa: F401
        except ImportError:
            warnings.warn(
                f"site '{site.name}' asks for device 'gpu' but CuPy is not installed in this "
                f"environment — falling back to the CPU.",
                stacklevel=2,
            )
            device = "cpu"
    abtem.config.set({"device": device})
    if run is not None:
        run.annotate(device=device, gpu=gpu_name() if device == "gpu" else None)
    return device


def gpu_name() -> str | None:
    """Name of the current CUDA device (e.g. "NVIDIA H100 80GB HBM3"); None without CuPy/GPU."""
    try:
        import cupy
        name = cupy.cuda.runtime.getDeviceProperties(cupy.cuda.Device().id)["name"]
    except Exception:          # no CuPy, no driver, no device: all mean "no GPU here"
        return None
    return name.decode() if isinstance(name, bytes) else str(name)
