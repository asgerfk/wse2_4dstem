#!/bin/bash
# Task 5 (side project): depth of the twist relaxation in few-layer graphite vs a diamond (111)
# twist boundary. build (02a) → relax (02b, LSF job) → ground truth (02c), like
# reconstruction_series.sh, which this follows step for step.
#
#   bash submission/carbon_depth_series.sh build     # build every structure and submit its relaxation
#   bash submission/carbon_depth_series.sh analyse   # 02c on every finished relaxation
#   bash submission/carbon_depth_series.sh status    # which cases are built / relaxed / analysed
#
# Both steps skip cases that are already done, so they can be re-run after a failure.
# DRY=1 prints the submit commands instead of running them. SITE picks the site (default dtu_hpc).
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

# Jobs, from the laptop smoke test (2026-11-28, 5.09°, one core): ILP graphite costs about
# 300 µs per atom per force evaluation (1016 atoms, 1800 FIRE+CG steps: 10 min), REBO diamond
# about 9 µs (1778 atoms: 15 s). Graphite therefore dominates: 0.5° 6+6 (318k atoms) is ~50 core-h
# at 1800 steps and more if it needs more steps, 1° 6+6 (81k) ~12 core-h; diamond at 1° (330k)
# ~1.5 core-h. Sizes below leave a factor ~3 of headroom; adjust after the first runs.
# 2c runs in the calling shell (as in reconstruction_series.sh), with sublattice=lattice.
DATA=${DATA:-$(python -c "from wse2_4dstem.sites import load_site; print(load_site('$SITE').data_path().as_posix())")}

base_of()  { case "$1" in graphite) echo twisted/graphite_6p6_1deg.yaml ;; diamond) echo twisted/diamond_24p24_2deg.yaml ;; esac; }
relax_of() { case "$1" in graphite) echo relax/graphite.yaml ;; diamond) echo relax/diamond.yaml ;; esac; }
job_size() {  # cores walltime
    case "$1" in
        gr_6p6_0p5deg) echo "16 24:00" ;;  # 32 on one host waited >1 h for a free node
        gr_6p6_1deg|gr_4p4_1deg) echo "16 12:00" ;;
        dia_par_24p24_1deg|dia_par_48p48_2deg) echo "16 04:00" ;;
        *) echo "8 04:00" ;;
    esac
}

latest() {  # newest run directory of a task/name, or nothing
    ls -d "$DATA/$1/$2_"[0-9]* 2>/dev/null | tail -1 || true
}

queued() {  # is an LSF job with this name pending or running?
    command -v bjobs >/dev/null && bjobs -w -J "$1" 2>/dev/null | grep -q -- "$1"  # -w: bjobs cuts names to 10 chars otherwise
}

build() {
    local name material n theta interface relaxed structure cores wall
    while read -r name material n theta interface; do
        relaxed=$(latest relax "$name")
        if [ -n "$relaxed" ] && [ -f "$relaxed/relaxed.extxyz" ]; then echo "[skip] $name: already relaxed"; continue; fi
        if queued "relax_$name"; then echo "[skip] $name: job queued or running"; continue; fi
        structure=$(latest twisted "$name")
        if [ -z "$structure" ]; then
            python scripts/02a_build_twisted.py "$(base_of "$material")" --site "$SITE" --name "$name" \
                --set n_bottom="$n" --set n_top="$n" --set theta_deg="$theta" --set interface="$interface" \
                | grep -E "atoms|ok:"
            structure=$(latest twisted "$name")
        fi
        read -r cores wall < <(job_size "$name")
        submit=(python scripts/submit.py scripts/02b_relax.py "$(relax_of "$material")"
                --template cpu_mpi_lammps --cores "$cores" --mem 2 --walltime "$wall" --site "$SITE"
                --name "relax_$name" --driver-args "--set structure=$structure/structure.extxyz --name $name")
        if [ "$DRY" = 1 ]; then echo "${submit[*]} --submit"; else "${submit[@]}" --submit; fi
    done < <(cases)
}

analyse() {
    local name relaxed
    while read -r name _; do
        relaxed=$(latest relax "$name")
        if [ -z "$relaxed" ] || [ ! -f "$relaxed/relaxed.extxyz" ]; then echo "[wait] $name: not relaxed yet"; continue; fi
        if [ -n "$(latest groundtruth "$name")" ]; then echo "[skip] $name: already analysed"; continue; fi
        python scripts/02c_groundtruth.py groundtruth/default.yaml --site "$SITE" --name "$name" \
            --set structure="$relaxed/relaxed.extxyz" --set sublattice=lattice
    done < <(cases)
}

status() {
    local name built relaxed analysed
    while read -r name _; do
        built=$([ -n "$(latest twisted "$name")" ] && echo yes || echo -)
        relaxed=$(r=$(latest relax "$name"); [ -n "$r" ] && [ -f "$r/relaxed.extxyz" ] && echo yes || echo -)
        analysed=$([ -n "$(latest groundtruth "$name")" ] && echo yes || echo -)
        printf "%-20s built %-4s relaxed %-4s analysed %s\n" "$name" "$built" "$relaxed" "$analysed"
    done < <(cases)
}

case "${1:-}" in
    cases) cases ;;
    build) build ;;
    analyse) analyse ;;
    status) status ;;
    *) echo "usage: bash $0 cases|build|analyse|status" >&2; exit 1 ;;
esac
