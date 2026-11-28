#!/bin/bash
# Task 5 (side project): depth of the twist relaxation in few-layer graphite vs a diamond (111)
# twist boundary. build (02a) → relax (02b, LSF job) → ground truth (02c), like
# reconstruction_series.sh, which this follows step for step.
#
#   bash submission/carbon_depth_series.sh build     # build every structure and submit its relaxation
#   bash submission/carbon_depth_series.sh analyse   # 02c on every finished relaxation
#   bash submission/carbon_depth_series.sh status    # which cases are built / relaxed / analysed
#
# Before the first build: copy CH.rebo and BNCH.ILP into configs/forcefields/params/ and run
# scripts/05b_elastic_constants.py for graphite and diamond, so both force fields have their
# lattice_constant_A (02a refuses to build for relaxation without it).
#
# Series (names: gr_<N>p<N>_<theta>deg, dia_par_<N>p<N>_<theta>deg; theta "." → "p"):
#   graphite depth:     N+N at 1° for N = 1, 2, 4, 6           (as the WSe2 depth series)
#   graphite angle:     6+6 at 0.5°, 1°, 2°, 3°, 5°             (0.5° ≈ 318k atoms)
#   diamond angle:      24+24 bilayers at 1°, 2°, 3°, 5°, parallel only (the Σ3-twin family,
#                       antiparallel, is left out by choice; the builder still makes it)
#   diamond thickness:  N+N at 2°, parallel, N = 6, 12, 48      (24 is in the angle series)
# The commensurate cells with r = 1 put "3°" at 2.88° and "5°" at 5.09°.
set -euo pipefail

SITE=${SITE:-dtu_hpc}
DRY=${DRY:-0}

cases() {   # one line per case: name material n_per_block theta interface
    local n theta
    for n in 1 2 4; do echo "gr_${n}p${n}_1deg graphite $n 1 parallel"; done
    for theta in 0.5 1 2 3 5; do echo "gr_6p6_${theta/./p}deg graphite 6 $theta parallel"; done
    for theta in 1 2 3 5; do echo "dia_par_24p24_${theta}deg diamond 24 $theta parallel"; done
    for n in 6 12 48; do echo "dia_par_${n}p${n}_2deg diamond $n 2 parallel"; done
}

# TODO(5c): build / analyse / status as in reconstruction_series.sh, with per material
#   BASE   = twisted/graphite_6p6_1deg.yaml | twisted/diamond_24p24_2deg.yaml
#   RELAX  = relax/graphite.yaml            | relax/diamond.yaml
#   GROUNDTRUTH = groundtruth/default.yaml with --set sublattice=lattice
# and job sizes from the first two runs (WSe2 reference: 121k atoms took 55 min on 8 cores;
# ILP on 318k graphite atoms will take several times longer, REBO-only diamond less per atom).
case "${1:-}" in
    cases) cases ;;
    build|analyse|status) echo "TODO(5c): '$1' is not written yet — see the comment above" >&2; exit 1 ;;
    *) echo "usage: bash $0 cases|build|analyse|status" >&2; exit 1 ;;
esac
