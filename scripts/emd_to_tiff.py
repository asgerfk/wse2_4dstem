"""Convert Velox .emd files to .tif so DigitalMicrograph can open them.

DM does not read the calibration from these TIFFs, so the pixel size of every
image is printed and written to ``calibration.txt`` in the output folder; enter
it in DM once per image.

Usage
-----
    python scripts/emd_to_tiff.py FILE_OR_FOLDER [...] [--out FOLDER]

A folder is searched for *.emd (not recursively). Without ``--out`` each .tif
goes next to its .emd. Images (2D) become one .tif; frame stacks (3D) become a
multi-page .tif. Spectra and other signals are skipped.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def _emd_files(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for p in paths:
        if p.is_dir():
            files.extend(sorted(p.glob("*.emd")))
        elif p.suffix.lower() == ".emd":
            files.append(p)
        else:
            raise SystemExit(f"not an .emd file or folder: {p}")
    if not files:
        raise SystemExit("no .emd files found")
    return files


def _read(emd: Path) -> list[dict]:
    """Read ``emd`` with rsciio, also when Velox Lite re-saved it.

    rsciio 0.15 only recognises a Velox file if its "Version" says
    ``"format": "Velox"``; files saved again in Velox Lite (e.g. after adding
    annotations) say ``"VeloxLite"`` but have the same layout, so they are
    passed to the Velox reader directly.
    """
    import h5py
    from rsciio.emd import file_reader
    from rsciio.emd._emd_velox import FeiEMDReader

    try:
        return file_reader(str(emd))
    except OSError:
        with h5py.File(emd, "r") as f:
            if "Version" not in f or b"VeloxLite" not in f["Version"][()][0]:
                raise
            reader = FeiEMDReader(lazy=False)
            reader.read_file(f)
            return reader.dictionaries


def convert(emd: Path, out_dir: Path | None) -> list[str]:
    """Write the images in ``emd`` as .tif; return one calibration line per image."""
    import tifffile

    signals = [s for s in _read(emd) if s["data"].ndim in (2, 3)]
    if not signals:
        print(f"  {emd.name}: no images, skipped")
        return []

    lines = []
    for i, sig in enumerate(signals):
        data = sig["data"]
        # The last two axes are the image (y, x); a leading third axis is frames.
        ay, ax = sig["axes"][-2], sig["axes"][-1]
        title = sig["metadata"].get("General", {}).get("title", "") or f"signal{i}"
        stem = emd.stem if len(signals) == 1 else f"{emd.stem}_{title}"
        target = (out_dir or emd.parent) / f"{stem}.tif"

        tifffile.imwrite(target, data)

        unit = ax["units"]
        # Pixel where the axis value is 0 (the beam centre for diffraction).
        origin_x = -ax["offset"] / ax["scale"]
        origin_y = -ay["offset"] / ay["scale"]
        frames = f", {data.shape[0]} frames" if data.ndim == 3 else ""
        line = (
            f"{target.name}: {data.shape[-1]}x{data.shape[-2]} px{frames}, "
            f"pixel size x {ax['scale']:.6g} {unit}, y {ay['scale']:.6g} {ay['units']}, "
            f"origin (x, y) = ({origin_x:.1f}, {origin_y:.1f}) px"
        )
        print("  " + line)
        lines.append(line)
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("paths", nargs="+", type=Path, help=".emd files or folders")
    parser.add_argument("--out", type=Path, help="output folder (default: next to each .emd)")
    args = parser.parse_args()

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)

    lines_by_folder: dict[Path, list[str]] = {}
    failed: list[str] = []
    for emd in _emd_files(args.paths):
        print(emd.name)
        try:
            lines = convert(emd, args.out)
        except Exception as exc:  # one unreadable file should not stop the rest
            print(f"  FAILED, skipped: {type(exc).__name__}: {exc}")
            failed.append(emd.name)
            continue
        lines_by_folder.setdefault(args.out or emd.parent, []).extend(lines)

    for folder, lines in lines_by_folder.items():
        if lines:
            (folder / "calibration.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            print(f"calibration written to {folder / 'calibration.txt'}")
    if failed:
        raise SystemExit(f"{len(failed)} file(s) not converted: {', '.join(failed)}")


if __name__ == "__main__":
    main()
