"""Material registry: one YAML file per material in ``configs/materials/``.

Adding a material (MoSe₂, hBN for encapsulation, ...) means adding a file, not code.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from wse2_4dstem.config import CONFIG_DIR, from_dict, load_yaml


@dataclass
class Material:
    name: str                          # registry key, e.g. "wse2"
    formula: str                       # "WSe2"
    metal: str                         # "W"
    chalcogen: str                     # "Se"
    a_A: float                         # in-plane lattice constant (experimental bulk value)
    d_interlayer_A: float              # layer spacing in the natural 2H crystal (c/2)
    chalcogen_height_A: float          # chalcogen plane distance above/below the metal plane
    dw_sigmas_A: dict[str, float | None] = field(default_factory=dict)   # 1D RMS displacement per element (frozen phonons)
    sources: dict[str, str] = field(default_factory=dict)                # citation per value

    def sigmas(self) -> dict[str, float]:
        """Frozen-phonon sigmas, raising if a value is still missing from the registry."""
        missing = [element for element, sigma in self.dw_sigmas_A.items() if sigma is None]
        if missing or not self.dw_sigmas_A:
            raise ValueError(
                f"material '{self.name}' has no Debye-Waller sigma for {missing or 'any element'}; "
                f"fill dw_sigmas_A in configs/materials/{self.name}.yaml "
                f"(or run with n_frozen_phonons: 1)"
            )
        return {element: float(sigma) for element, sigma in self.dw_sigmas_A.items()}


def load_material(name: str) -> Material:
    """Load ``configs/materials/<name>.yaml``."""
    return from_dict(Material, load_yaml(CONFIG_DIR / "materials" / f"{name}.yaml"))


def list_materials() -> list[str]:
    """Names of all materials in the registry."""
    return sorted(path.stem for path in (CONFIG_DIR / "materials").glob("*.yaml"))
