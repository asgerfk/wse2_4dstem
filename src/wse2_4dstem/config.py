"""YAML configs → typed dataclasses.

Rules (see README "Configs"):
- A config may contain ``extends: <path>`` or ``extends: [<path>, ...]``. Bases are loaded
  first (left to right) and this file is deep-merged on top. Paths are relative to
  ``configs/`` unless absolute.
- Every config maps onto a dataclass owned by the module that uses it. Unknown keys raise,
  so a typo in a YAML file fails loudly instead of silently falling back to a default.
"""
from __future__ import annotations

import dataclasses
import difflib
import types
import typing
from pathlib import Path
from typing import Any, TypeVar

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]   # requires the editable install
CONFIG_DIR = REPO_ROOT / "configs"

T = TypeVar("T")


def resolve_config_path(path: str | Path) -> Path:
    """Return an existing config path: absolute, relative to the CWD, or relative to CONFIG_DIR.

    Raises FileNotFoundError listing the locations tried.
    """
    candidate = Path(path)
    tried = [candidate] if candidate.is_absolute() else [Path.cwd() / candidate, CONFIG_DIR / candidate]
    for option in tried:
        if option.is_file():
            return option.resolve()
    locations = "\n  ".join(str(option) for option in tried)
    raise FileNotFoundError(f"config '{path}' not found; tried:\n  {locations}")


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `override` into a copy of `base`.

    Dicts merge key by key; every other value (lists included) is replaced wholesale.
    """
    merged = dict(base)
    for key, value in override.items():
        current = merged.get(key)
        if isinstance(value, dict) and isinstance(current, dict):
            merged[key] = deep_merge(current, value)
        else:
            merged[key] = value
    return merged


def load_yaml(path: str | Path, _seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Load a YAML config and resolve its `extends` chain.

    Raises ValueError on cyclic `extends`. The returned dict has no `extends` key.
    """
    resolved = resolve_config_path(path)
    if resolved in _seen:
        chain = " -> ".join(p.name for p in (*_seen, resolved))
        raise ValueError(f"cyclic 'extends' in configs: {chain}")

    raw = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{resolved} must contain a YAML mapping, got {type(raw).__name__}")
    raw = dict(raw)

    extends = raw.pop("extends", None)
    bases = [] if extends is None else ([extends] if isinstance(extends, str) else list(extends))

    data: dict[str, Any] = {}
    for base in bases:
        data = deep_merge(data, load_yaml(base, _seen + (resolved,)))
    return deep_merge(data, raw)


def _dataclass_type(annotation: Any) -> type | None:
    """The dataclass in an annotation, looking inside ``X | None``; None if there is none."""
    if dataclasses.is_dataclass(annotation):
        return annotation
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        for arg in typing.get_args(annotation):
            if dataclasses.is_dataclass(arg):
                return arg
    return None


def from_dict(cls: type[T], data: dict[str, Any], *, where: str = "") -> T:
    """Build dataclass `cls` from `data`, recursing into nested dataclass fields.

    Unknown keys raise KeyError naming the full dotted key path (`where`), e.g.
    ``unknown key 'probe.semiangle' (did you mean 'probe.semiangle_mrad'?)``.
    Missing keys fall back to the dataclass defaults.
    """
    if not dataclasses.is_dataclass(cls):
        raise TypeError(f"{cls!r} is not a dataclass")

    hints = typing.get_type_hints(cls)
    field_names = {field.name for field in dataclasses.fields(cls)}

    kwargs: dict[str, Any] = {}
    for key, value in data.items():
        if key not in field_names:
            close = difflib.get_close_matches(key, sorted(field_names), n=1)
            suggestion = f" (did you mean '{where}{close[0]}'?)" if close else ""
            raise KeyError(f"unknown config key '{where}{key}' for {cls.__name__}{suggestion}")
        nested = _dataclass_type(hints[key])
        if nested is not None and isinstance(value, dict):
            kwargs[key] = from_dict(nested, value, where=f"{where}{key}.")
        else:
            kwargs[key] = value

    try:
        return cls(**kwargs)
    except TypeError as exc:                      # missing required field
        raise TypeError(f"{cls.__name__} at '{where or 'top level'}': {exc}") from exc


def load_config(path: str | Path, cls: type[T]) -> T:
    """`load_yaml` followed by `from_dict`."""
    return from_dict(cls, load_yaml(path))


def to_dict(obj: Any) -> dict[str, Any]:
    """Dataclass → plain, JSON/YAML-serialisable dict (Paths → str, tuples → lists)."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _plain(dataclasses.asdict(obj))
    return _plain(obj)


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item") and hasattr(value, "dtype"):     # numpy scalar
        return value.item()
    return value
