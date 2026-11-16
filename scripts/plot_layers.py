"""Plot how the atoms of chosen layers moved during relaxation (one panel per layer).

    python scripts/plot_layers.py <relaxed.extxyz> --layers 5 6 8 11 --kind inplane --out layers.png
    python scripts/plot_layers.py <relaxed.extxyz> --kind vertical

Without --layers: the two layers at the twisted interface and the outermost layers. Arrows and
colours share one scale across panels, so layers compare directly.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from wse2_4dstem.plotting.figures import layer_displacements
from wse2_4dstem.structures.io import read_structure


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("structure", help="relaxed .extxyz from 02b")
    parser.add_argument("--layers", type=int, nargs="+", default=None)
    parser.add_argument("--kind", choices=["inplane", "vertical"], default="inplane")
    parser.add_argument("--sublayer", type=int, default=1, help="0 bottom chalcogen, 1 metal, 2 top chalcogen")
    parser.add_argument("--stride", type=float, default=0, help="arrow spacing in Å (0: 24 arrows across)")
    parser.add_argument("--keep-mean", action="store_true", help="keep each layer's average shift")
    parser.add_argument("--out", default=None, help="output image (default: next to the structure)")
    args = parser.parse_args(argv)

    atoms = read_structure(args.structure)
    n_layers = int(atoms.info["n_bottom"]) + int(atoms.info["n_top"])
    twisted = int(atoms.info["n_bottom"]) - 1
    layers = args.layers or sorted({0, twisted, twisted + 1, n_layers - 1})
    out = args.out or str(Path(args.structure).with_name(f"layers_{args.kind}.png"))
    layer_displacements(atoms, layers, out, kind=args.kind, sublayer=args.sublayer,
                        stride=args.stride, remove_mean=not args.keep_mean)


if __name__ == "__main__":
    main()
