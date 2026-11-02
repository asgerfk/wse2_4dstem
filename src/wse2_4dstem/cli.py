"""Command-line handling shared by every driver in ``scripts/``.

Every driver accepts::

    <config.yaml>            run config (path absolute, relative to CWD, or to configs/)
    --set KEY=VALUE          override a config value by dotted path; repeatable.
                             VALUE is parsed as YAML, so numbers/lists/bools work:
                             --set probe.semiangle_mrad=2.0 --set scan.gpts=[64,64]
    --site NAME              compute site (configs/sites/NAME.yaml); default $WSE2_4DSTEM_SITE or laptop
    --name NAME              run name (default: the config file stem)
    --dry-run                print the resolved config and run directory; compute and write nothing
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Callable, TypeVar

import yaml

from wse2_4dstem.config import from_dict, load_yaml

T = TypeVar("T")


def parse_driver_args(
    description: str | None,
    argv: list[str] | None = None,
    extra: Callable[[argparse.ArgumentParser], None] | None = None,
) -> argparse.Namespace:
    """Parse the common driver arguments; `extra` may add driver-specific ones (e.g. --refit)."""
    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("config", help="run config (YAML)")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="override a config value by dotted path (repeatable)")
    parser.add_argument("--site", default=None, help="compute site (default: $WSE2_4DSTEM_SITE or laptop)")
    parser.add_argument("--name", default=None, help="run name (default: config file stem)")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the resolved config and run directory, then stop")
    if extra is not None:
        extra(parser)
    return parser.parse_args(argv)


def apply_overrides(data: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply ``KEY=VALUE`` overrides (dotted keys, YAML-parsed values) to a config dict.

    Keys missing from the YAML are created — many valid keys only exist as dataclass
    defaults. Invalid keys are caught by `config.from_dict` when the dataclass is built.
    """
    for override in overrides:
        key, separator, raw = override.partition("=")
        if not separator:
            raise ValueError(f"--set expects KEY=VALUE, got '{override}'")
        parts = [part for part in key.strip().split(".") if part]
        if not parts:
            raise ValueError(f"--set expects a non-empty key, got '{override}'")

        node = data
        for part in parts[:-1]:
            child = node.get(part)
            if not isinstance(child, dict):
                child = {}
                node[part] = child
            node = child
        node[parts[-1]] = yaml.safe_load(raw)
    return data


def load_driver_config(args: argparse.Namespace, cls: type[T]) -> T:
    """Load ``args.config``, apply ``args.set`` overrides, build dataclass `cls`."""
    data = apply_overrides(load_yaml(args.config), getattr(args, "overrides", []))
    return from_dict(cls, data)


def default_run_name(args: argparse.Namespace) -> str:
    """Run name from --name, else the config file stem."""
    return args.name or Path(args.config).stem
