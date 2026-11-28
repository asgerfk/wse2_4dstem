#!/bin/bash
# Reconstruction series: build (02a) → relax (02b, LSF job) → ground truth (02c).
# Run from the repository root with the venv active, on a compute node.
#
#   bash submission/reconstruction_series.sh build     # build every structure and submit its relaxation
#   bash submission/reconstruction_series.sh analyse   # 02c on every finished relaxation
#   bash submission/reconstruction_series.sh status    # which cases are built / relaxed / analysed
#
# Both steps skip cases that are already done, so they can be re-run after a failure.
# DRY=1 prints the submit commands instead of running them. SITE picks the site (default dtu_hpc).
#
# Series (names: <par|anti>_<N>p<N>_<theta>deg, theta with "." → "p"):
#   onset: 1+1 layers at 0.5°, 1°, 2°, 3° — the angle where stacking domains appear
#   depth: N+N layers at 1° for N = 1, 2, 4, 6 — how far the reconstruction reaches into the stack
set -euo pipefail

SITE=${SITE:-dtu_hpc}
DRY=${DRY:-0}
DATA=$(python -c "from wse2_4dstem.sites import load_site; print(load_site('$SITE').data_path().as_posix())")
BASE=twisted/example_2p2_antiparallel_2deg.yaml

cases() {   # one line per case: name n_per_block theta interface
    local interface short n theta
    for interface in parallel antiparallel; do
        short=${interface:0:3}; [ "$short" = "ant" ] && short=anti
        for theta in 0.5 1 2 3; do echo "${short}_1p1_${theta/./p}deg 1 $theta $interface"; done
        for n in 2 4 6; do echo "${short}_${n}p${n}_1deg $n 1 $interface"; done
    done
}

latest() {  # newest run directory of a task/name, or nothing
    ls -d "$DATA/$1/$2_"[0-9]* 2>/dev/null | tail -1 || true   # [0-9]: the timestamp, so <name>_sub0p2_* is not matched
}

queued() {  # is an LSF job with this name pending or running?
    command -v bjobs >/dev/null && bjobs -w -J "$1" 2>/dev/null | grep -q -- "$1"  # -w: bjobs cuts names to 10 chars otherwise
}

build() {
    while read -r name n theta interface; do
        relaxed=$(latest relax "$name")
        if [ -n "$relaxed" ] && [ -f "$relaxed/relaxed.extxyz" ]; then echo "[skip] $name: already relaxed"; continue; fi
        if queued "relax_$name"; then echo "[skip] $name: job queued or running"; continue; fi
        structure=$(latest twisted "$name")
        if [ -z "$structure" ]; then
            python scripts/02a_build_twisted.py "$BASE" --site "$SITE" --name "$name" \
                --set n_bottom="$n" --set n_top="$n" --set theta_deg="$theta" --set interface="$interface" \
                | grep -E "atoms|ok:"
            structure=$(latest twisted "$name")
        fi
        submit=(python scripts/submit.py scripts/02b_relax.py relax/default.yaml
                --template cpu_mpi_lammps --cores 8 --mem 2 --walltime 04:00 --site "$SITE"
                --name "relax_$name" --driver-args "--set structure=$structure/structure.extxyz --name $name")
        if [ "$DRY" = 1 ]; then echo "${submit[*]} --submit"; else "${submit[@]}" --submit; fi
    done < <(cases)
}

analyse() {
    while read -r name _; do
        relaxed=$(latest relax "$name")
        if [ -z "$relaxed" ] || [ ! -f "$relaxed/relaxed.extxyz" ]; then echo "[wait] $name: not relaxed yet"; continue; fi
        if [ -n "$(latest groundtruth "$name")" ]; then echo "[skip] $name: already analysed"; continue; fi
        python scripts/02c_groundtruth.py groundtruth/default.yaml --site "$SITE" --name "$name" \
            --set structure="$relaxed/relaxed.extxyz"
    done < <(cases)
}

status() {
    while read -r name _; do
        built=$([ -n "$(latest twisted "$name")" ] && echo yes || echo -)
        relaxed=$(r=$(latest relax "$name"); [ -n "$r" ] && [ -f "$r/relaxed.extxyz" ] && echo yes || echo -)
        analysed=$([ -n "$(latest groundtruth "$name")" ] && echo yes || echo -)
        printf "%-20s built %-4s relaxed %-4s analysed %s\n" "$name" "$built" "$relaxed" "$analysed"
    done < <(cases)
}

case "${1:-}" in
    build) build ;;
    analyse) analyse ;;
    status) status ;;
    *) echo "usage: bash $0 build|analyse|status" >&2; exit 1 ;;
esac
