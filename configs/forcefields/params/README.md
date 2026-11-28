# Force-field parameter files

LAMMPS parameter files referenced by `configs/forcefields/*.yaml` go here. **You do not write
these by hand** — they are published parameterisations, and the two used by the default force
field ship with LAMMPS itself.

## For `swmod_ilp_wse2` (the default)

Copy two files out of the LAMMPS `potentials/` directory:

| File | Style | Notes |
|---|---|---|
| `tmd.sw.mod` | `sw/mod`, intralayer | Stillinger–Weber for TMD monolayers |
| `TMD.ILP` | `ilp/tmd`, interlayer | Parameterised in metal units (energies in meV) |

```bash
cp $LAMMPS_ROOT/potentials/tmd.sw.mod configs/forcefields/params/
cp $LAMMPS_ROOT/potentials/TMD.ILP     configs/forcefields/params/
```

On a module-based HPC the directory is usually printed by `lmp -h`, or lives next to the
executable (`$(dirname $(which lmp))/../share/lammps/potentials`). Check that both files
contain `W` and `Se` entries — `TMD.ILP` covers several TMDs in one file.

LAMMPS must be built with the **INTERLAYER** package (for `ilp/tmd`) and **MANYBODY**
(for `sw/mod`). `lmp -h` lists the styles that were compiled in.

## For `sw_kc_wse2` (alternative, not set up)

Kolmogorov–Crespi parameters for TMDs are not distributed with LAMMPS; they come from the
paper that fitted them (Naik et al., J. Phys. Chem. C 2019) and would need to be transcribed
into `WSe2.KC` in LAMMPS' KC format. Only worth doing if you want to compare interlayer
potentials — `ilp/tmd` is the supported path.

## When adding a file

Record where it came from (paper, table, URL, date) in this README, and check that the element
labels match `sublayer_elements` in the force-field YAML.

## For `rebo_ilp_graphite` and `rebo_diamond` (task 5)

Both ship with LAMMPS; copy them from `potentials/` like the files above:

| File | Style | Notes |
|---|---|---|
| `CH.rebo` | `rebo` | 2nd-generation REBO for C and H (Brenner et al. 2002) |
| `BNCH.ILP` | `ilp/graphene/hbn`, interlayer | ILP for graphene/hBN/C–H; check it has a `C C` entry |

```bash
cp $LAMMPS_ROOT/potentials/CH.rebo   configs/forcefields/params/
cp $LAMMPS_ROOT/potentials/BNCH.ILP  configs/forcefields/params/
```

`rebo` is in **MANYBODY** and `ilp/graphene/hbn` in **INTERLAYER**, which the private build
on the cluster already has (it runs `sw/mod` + `ilp/tmd`); `lmp -h` confirms.
