"""abTEM simulation wrappers (potentials, 4D-STEM scans, plane-wave diffraction)."""
from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from wse2_4dstem.sites import Site


def configure_device(site: "Site | None" = None) -> str:
    """Point abTEM at the site's device ("cpu"/"gpu"); returns the device actually used.

    Falls back to the CPU with a warning when a site asks for a GPU but CuPy is missing,
    so a job never dies at the end of a queue wait for a missing import.
    """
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
    return device
