"""Generic file I/O: JSON (numpy-safe) and abTEM zarr stores.

Ported from the BSc ``common.save_bragg_summary`` / ``save_diffraction``.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import numpy as np


def _coerce(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _coerce(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_coerce(item) for item in value]
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return value


def save_json(path: str | Path, obj: Any) -> Path:
    """Write `obj` as indented JSON, coercing numpy scalars/arrays and tuple dict keys.

    Tuple keys such as Miller indices ``(1, -1)`` become the string ``"(1, -1)"``;
    `load_json(..., tuple_keys=True)` converts them back.
    """
    path = Path(path).with_suffix(".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_coerce(obj), indent=2), encoding="utf-8")
    return path


def _restore_keys(value: Any) -> Any:
    if isinstance(value, list):
        return [_restore_keys(item) for item in value]
    if not isinstance(value, dict):
        return value
    restored = {}
    for key, item in value.items():
        if isinstance(key, str) and key.startswith("(") and key.endswith(")"):
            try:
                key = tuple(ast.literal_eval(key))
            except (ValueError, SyntaxError):
                pass
        restored[key] = _restore_keys(item)
    return restored


def load_json(path: str | Path, *, tuple_keys: bool = False) -> Any:
    """Read JSON written by `save_json`."""
    data = json.loads(Path(path).with_suffix(".json").read_text(encoding="utf-8"))
    return _restore_keys(data) if tuple_keys else data


def save_zarr(measurement: Any, path: str | Path) -> Path:
    """``measurement.to_zarr(path, overwrite=True)``; appends ``.zarr`` if missing."""
    path = Path(path)
    if path.suffix != ".zarr":
        path = path.with_suffix(".zarr")
    path.parent.mkdir(parents=True, exist_ok=True)
    measurement.to_zarr(str(path), overwrite=True)
    return path


def load_zarr(path: str | Path) -> Any:
    """``abtem.from_zarr(path)`` (lazy; call ``.compute()`` when needed)."""
    import abtem

    return abtem.from_zarr(str(Path(path)))
