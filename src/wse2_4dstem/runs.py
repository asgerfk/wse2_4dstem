"""Run bookkeeping: one directory + one ``run.json`` per driver invocation.

Layout: ``<site data_root>/<task>/<name>_<YYYYmmdd-HHMMSS>/``. ``run.json`` records everything
needed to trace a result back to the code that produced it — important because the code keeps
changing as the project grows.
"""
from __future__ import annotations

import datetime as _dt
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from wse2_4dstem.config import REPO_ROOT, to_dict
from wse2_4dstem.sites import Site, current_site
from wse2_4dstem.storage import load_json, save_json

RUN_SCHEMA_VERSION = 1


@dataclass
class Run:
    task: str
    name: str
    run_dir: Path
    dry_run: bool = False
    site: Site | None = None            # resolved site, so drivers can configure the device

    def path(self, *parts: str) -> Path:
        """Path inside the run directory; creates parent directories (unless dry run)."""
        target = self.run_dir.joinpath(*parts)
        if not self.dry_run:
            target.parent.mkdir(parents=True, exist_ok=True)
        return target

    def write_json(self, relpath: str, obj: Any) -> Path:
        """Numpy-safe JSON dump inside the run directory (see `storage.save_json`)."""
        return save_json(self.path(relpath), obj)

    def annotate(self, **fields: Any) -> None:
        """Add top-level fields to run.json after the start (e.g. ``device="gpu"``)."""
        if self.dry_run:
            return
        record = load_json(self.run_dir / "run.json")
        record.update(fields)
        save_json(self.run_dir / "run.json", record)

    def finish(self, status: str = "ok") -> None:
        """Record end time and status in run.json."""
        if self.dry_run:
            return
        record = load_json(self.run_dir / "run.json")
        record["finished"] = _dt.datetime.now().isoformat(timespec="seconds")
        record["status"] = status
        save_json(self.run_dir / "run.json", record)
        print(f"[run] {status}: {self.run_dir}")


def start_run(
    task: str,
    config: Any,
    *,
    name: str | None = None,
    site: Site | str | None = None,
    seed: int | None = None,
    resume: str | Path | None = None,
    dry_run: bool = False,
) -> Run:
    """Create the run directory and write ``run.json``.

    run.json contents: task, name, resolved config (`config.to_dict`), git commit + dirty flag,
    package versions, site name, seed, start time, host, `run_schema_version`.

    `resume` reuses an existing run directory (e.g. ``--refit`` re-analysis of cached
    simulations) and appends to its history instead of creating a new one.
    With `dry_run`, prints the resolved config and the would-be directory and creates nothing.
    """
    site = current_site(site)
    config_dict = to_dict(config)
    name = name or task
    started = _dt.datetime.now()

    if resume is not None:
        run_dir = Path(resume).resolve()
        if not run_dir.is_dir():
            raise FileNotFoundError(f"cannot resume: {run_dir} does not exist")
    else:
        stamp = started.strftime("%Y%m%d-%H%M%S")
        run_dir = site.data_path() / task / f"{name}_{stamp}"

    if dry_run:
        print(yaml.safe_dump({"task": task, "name": name, "site": site.name,
                              "run_dir": str(run_dir), "config": config_dict},
                             sort_keys=False, default_flow_style=False))
        return Run(task=task, name=name, run_dir=run_dir, dry_run=True, site=site)

    run_dir.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "run_schema_version": RUN_SCHEMA_VERSION,
        "task": task,
        "name": name,
        "started": started.isoformat(timespec="seconds"),
        "status": "running",
        "site": site.name,
        "seed": seed,
        "host": platform.node(),
        "python": platform.python_version(),
        "git": git_state(),
        "versions": package_versions(),
        "config": config_dict,
    }
    if resume is not None:
        previous = load_json(run_dir / "run.json") if (run_dir / "run.json").exists() else {}
        history = previous.pop("history", [])
        history.append(previous)
        record["history"] = history
    save_json(run_dir / "run.json", record)
    print(f"[run] {task}/{run_dir.name}")
    return Run(task=task, name=name, run_dir=run_dir, site=site)


def git_state(repo: Path = REPO_ROOT) -> dict[str, Any]:
    """``{"commit": str | None, "dirty": bool | None, "branch": str | None}``; None if not a repo."""
    def _git(*args: str) -> str | None:
        try:
            result = subprocess.run(("git", *args), cwd=repo, capture_output=True, text=True, timeout=15)
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain")
    return {
        "commit": commit,
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": None if status is None else bool(status),
    }


def package_versions(
    names: tuple[str, ...] = ("wse2_4dstem", "abtem", "ase", "numpy", "scipy", "zarr", "cupy"),
) -> dict[str, str | None]:
    """Installed versions of the given packages (None if missing).

    Names are import names; when the distribution is called something else (``cupy`` is
    installed as ``cupy-cuda12x``, ``yaml`` as ``PyYAML``) it is looked up from the import name.
    """
    from importlib import metadata

    distributions: dict[str, list[str]] | None = None
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
            continue
        except metadata.PackageNotFoundError:
            pass
        if distributions is None:
            distributions = metadata.packages_distributions()
        found = distributions.get(name, [])
        if found:
            versions[name] = metadata.version(found[0])
        elif name == "wse2_4dstem":                        # running from src/ without an install
            from wse2_4dstem import __version__
            versions[name] = f"{__version__} (not installed)"
        else:
            versions[name] = None
    return versions
