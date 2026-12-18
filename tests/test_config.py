"""Config loading: `extends` merging, strict keys, CLI overrides (phase 0)."""
from __future__ import annotations

from dataclasses import dataclass, field

import pytest
import yaml

from wse2_4dstem.analysis.depth_comparison import DepthComparisonConfig
from wse2_4dstem.analysis.pacbed import PacbedLibraryConfig, StackingMapConfig
from wse2_4dstem.cli import apply_overrides
from wse2_4dstem.config import CONFIG_DIR, deep_merge, from_dict, load_yaml
from wse2_4dstem.groundtruth.fields import GroundTruthConfig
from wse2_4dstem.materials import Material, list_materials, load_material
from wse2_4dstem.relax.bending import BendingConfig
from wse2_4dstem.relax.elastic import ElasticConfig
from wse2_4dstem.relax.forcefields import ForceField
from wse2_4dstem.relax.lammps import RelaxConfig
from wse2_4dstem.relax.validation import ForceFieldCheckConfig
from wse2_4dstem.sim.convergence import ConvergenceConfig
from wse2_4dstem.sim.fourdstem import FourDSTEMConfig
from wse2_4dstem.sim.moire import MoireFourDSTEMConfig
from wse2_4dstem.sites import Site, list_sites, load_site
from wse2_4dstem.structures.twisted import TwistedStackConfig
from wse2_4dstem.tilt.series import RotatedCheckConfig, TiltSeriesConfig

GROUP_CLASSES = {
    "convergence": ConvergenceConfig,
    "fourdstem": FourDSTEMConfig,
    "fourdstem_moire": MoireFourDSTEMConfig,
    "twisted": TwistedStackConfig,
    "relax": RelaxConfig,
    "groundtruth": GroundTruthConfig,
    "forcefield_check": ForceFieldCheckConfig,
    "tilt": TiltSeriesConfig,
    "elastic": ElasticConfig,
    "bending": BendingConfig,
    "depth_comparison": DepthComparisonConfig,
    "pacbed_library": PacbedLibraryConfig,
    "stacking_map": StackingMapConfig,
}


@dataclass
class Inner:
    value: int = 1
    label: str = "x"


@dataclass
class Outer:
    number: float = 0.0
    inner: Inner = field(default_factory=Inner)


def _write(tmp_path, name: str, data: dict):
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_deep_merge_merges_dicts_and_replaces_lists():
    merged = deep_merge({"a": {"x": 1, "y": 2}, "list": [1, 2]}, {"a": {"y": 3}, "list": [9]})
    assert merged == {"a": {"x": 1, "y": 3}, "list": [9]}


def test_extends_chain_and_list_order(tmp_path):
    """Later bases override earlier ones; the file itself overrides all bases."""
    base_a = _write(tmp_path, "a.yaml", {"number": 1.0, "inner": {"value": 1, "label": "a"}})
    base_b = _write(tmp_path, "b.yaml", {"inner": {"label": "b"}})
    child = _write(tmp_path, "c.yaml", {"extends": [str(base_a), str(base_b)], "number": 5.0})

    data = load_yaml(child)
    assert data == {"number": 5.0, "inner": {"value": 1, "label": "b"}}


def test_extends_cycle_raises(tmp_path):
    first = tmp_path / "one.yaml"
    second = tmp_path / "two.yaml"
    first.write_text(yaml.safe_dump({"extends": str(second)}), encoding="utf-8")
    second.write_text(yaml.safe_dump({"extends": str(first)}), encoding="utf-8")
    with pytest.raises(ValueError, match="cyclic"):
        load_yaml(first)


def test_unknown_key_raises_with_dotted_path():
    with pytest.raises(KeyError, match=r"inner\.valu"):
        from_dict(Outer, {"inner": {"valu": 3}})


def test_nested_dataclasses_are_built():
    built = from_dict(Outer, {"number": 2.0, "inner": {"value": 7}})
    assert isinstance(built.inner, Inner) and built.inner.value == 7 and built.inner.label == "x"


def test_override_sets_nested_value_parsed_as_yaml():
    """--set probe.semiangle_mrad=2.0 → float; --set scan.gpts=[64,64] → list."""
    data = apply_overrides({"probe": {}}, ["probe.semiangle_mrad=2.0", "scan.gpts=[64,64]"])
    assert data["probe"]["semiangle_mrad"] == pytest.approx(2.0)
    assert data["scan"]["gpts"] == [64, 64]


def test_override_of_invalid_key_is_caught_when_the_dataclass_is_built():
    data = apply_overrides({}, ["inner.nonsense=1"])
    with pytest.raises(KeyError, match="inner.nonsense"):
        from_dict(Outer, data)


@pytest.mark.parametrize("path", sorted(
    p for p in CONFIG_DIR.rglob("*.yaml")
    if p.relative_to(CONFIG_DIR).parts[0] in GROUP_CLASSES
), ids=lambda p: p.name)
def test_every_run_config_loads(path):
    """Every run config under configs/ builds its driver dataclass (keeps configs valid)."""
    group = path.relative_to(CONFIG_DIR).parts[0]
    cls = RotatedCheckConfig if path.name == "rotated_check.yaml" else GROUP_CLASSES[group]
    from_dict(cls, load_yaml(path))


def test_production_fragments_only_hold_shared_keys():
    for path in (CONFIG_DIR / "production").glob("*.yaml"):
        assert set(load_yaml(path)) <= {"energy_eV", "potential"}


def test_registries_load():
    """All materials, sites and force fields parse into their dataclasses."""
    assert "wse2" in list_materials()
    for name in list_materials():
        assert isinstance(load_material(name), Material)
    for name in list_sites():
        assert isinstance(load_site(name), Site)
    for path in (CONFIG_DIR / "forcefields").glob("*.yaml"):
        assert isinstance(from_dict(ForceField, load_yaml(path)), ForceField)


def test_material_sigmas_error_mentions_the_file():
    material = load_material("wse2")
    material.dw_sigmas_A = {"W": None, "Se": 0.075}
    with pytest.raises(ValueError, match="configs/materials/wse2.yaml"):
        material.sigmas()
