"""Classical relaxation of twisted stacks with LAMMPS.

LAMMPS is the standard open-source molecular-dynamics program. Here it plays the role GPAW
played in the BSc relaxations, but with a force field (a fitted energy formula) instead of
DFT — cheap enough for moiré cells with 10⁴–10⁵ atoms. Force fields are swappable YAML
files in ``configs/forcefields/``.
"""
