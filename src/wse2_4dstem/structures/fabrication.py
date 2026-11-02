"""Which interface a fabrication route produces, for stacks made from a 2H source crystal.

Kept as code (not just a comment) so configs can say ``method: lateral_tear`` and the physics
behind the choice is written down in one place.
"""
from __future__ import annotations

from typing import Literal

from wse2_4dstem.structures.twisted import Interface

Method = Literal["vertical_split", "lateral_tear"]


def interface_for(method: Method, n_layers_per_half: int | None = None) -> Interface:
    """Interface type produced by `method`.

    vertical_split
        Lift the top part of one crystal off, twist it, put it back. The two layers that
        meet were neighbours in the 2H crystal (rotated 180° relative to each other)
        → always ``antiparallel``. `n_layers_per_half` is ignored.
    lateral_tear
        Tear an n-layer flake into two side-by-side halves and stack one on the other
        (tear-and-stack). The top half's bottom layer (layer 1) meets the bottom half's top
        layer (layer n). In 2H, layers 1 and n have the same orientation when n is odd
        → ``parallel``; opposite orientation when n is even → ``antiparallel``.
        Assumes both halves come from the same uniform 2H flake; needs `n_layers_per_half`.
    """
    if method == "vertical_split":
        return "antiparallel"
    if method == "lateral_tear":
        if n_layers_per_half is None or n_layers_per_half < 1:
            raise ValueError("lateral_tear needs n_layers_per_half ≥ 1")
        return "parallel" if n_layers_per_half % 2 else "antiparallel"
    raise ValueError(f"unknown fabrication method {method!r}")
