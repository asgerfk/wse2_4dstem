#!/bin/bash
# Written 2026-11-28; untested on the cluster (dry-run on the laptop only).
#
# Experiment design at 200 kV: which α, dose and specimen tilt to ask for in the real 4D-STEM
# session. Same relaxed 2° cells (parallel 1+1 and 6+6 on the substrate wall), membrane, 2c
# references and fit settings as the 80 kV series; only voltage, step (3 Å), α, tilt and
# noise change.
#
#   A  α series      4a at α = 1, 2, 3, 4 mrad, with and without SiNx, untilted
#   B  dose series   4b of the A scans with shot noise at DOSES electrons per position
#   C  tilt series   4a at TILTS mrad (α = TILT_ALPHA), fitted twice: with the untilted
#                    library (sensitivity to an unknown tilt) and with a library at the scan's
#                    tilt (does a matched model recover? groundwork for depth from tilt)
#
# Names:  scans    d200_<case>_a<α>[_t<tilt>][_nomem]
#         libraries lib200_<case>[_t<tilt>]           (6+6: depth profile + relaxed heights)
#         fits     <scan>_lib | <scan>_lib_t0 (tilted scan, untilted library) | <scan>_lib_dose<D>
#
# Run from the repository root with the venv active, on a compute node.
#
#   bash submission/design_200kV_series.sh convergence  # 01a at 200 kV → production/wse2_200kV.yaml
#   bash submission/design_200kV_series.sh scan         # GPU 04a jobs: A and C
#   bash submission/design_200kV_series.sh library      # GPU 04c jobs: one untilted per case, one per tilt
#   bash submission/design_200kV_series.sh fit          # 4b of every finished scan (A, B, C)
#   bash submission/design_200kV_series.sh status
#
# Steps skip what is done or queued, so they can be re-run. Environment:
#   DRY=1          print the commands instead of running them
#   SITE=...       site (default dtu_hpc; GPU jobs switch to its gpu_site)
#   CASES="..."    relax names (default "par_1p1_2deg_sub0p2 par_6p6_2deg_sub0p2")
#   ALPHAS="..."   α series, mrad (default "1 2 3 4"; disks of different orders touch at 4.4)
#   TILTS="..."    tilt series, mrad (default "2 5 10")
#   TILT_ALPHA=..  α of the tilt series (default 2)
#   DOSES="..."    electrons per probe position (default "1e3 1e4 1e5 1e6")
#                  ALPHAS, TILTS and DOSES may be set empty to skip that part, e.g. a pilot:
#                  CASES=par_6p6_2deg_sub0p2 ALPHAS=4 TILTS= bash submission/design_200kV_series.sh scan
#   APERTURE=n     4c aperture_samples (default 1 = normal incidence). TODO(design200): decide
#                  from the A series whether α = 3–4 mrad needs n > 1 (at 200 kV a 4 mrad
#                  aperture changes s_z of {1,1} by 0.0024 1/Å, ×78 Å for 6+6 ≈ 0.19 — not small)
#   WALL=hh:mm     walltime of the 04a jobs (default 01:00)
#   LIB_WALL=hh:mm walltime of the 04c jobs (default 02:00; a depth library has 7056 entries)
#   QUEUE=...      GPU queue (default: the site's queue_gpu)
#   DATA=...       data root to read (default: the site's data_root)
set -euo pipefail

SITE=${SITE:-dtu_hpc}
DRY=${DRY:-0}
CASES=${CASES:-par_1p1_2deg_sub0p2 par_6p6_2deg_sub0p2}
ALPHAS=${ALPHAS-1 2 3 4}
TILTS=${TILTS-2 5 10}
TILT_ALPHA=${TILT_ALPHA:-2}
DOSES=${DOSES-1e3 1e4 1e5 1e6}
APERTURE=${APERTURE:-1}
WALL=${WALL:-01:00}
LIB_WALL=${LIB_WALL:-02:00}
QUEUE=${QUEUE:-}
DATA=${DATA:-$(python -c "from wse2_4dstem.sites import load_site; print(load_site('$SITE').data_path().as_posix())")}
SCAN_CONFIG=fourdstem_moire/design_200kV.yaml

latest() {  # newest run directory <task>/<name>_<YYYYmmdd-HHMMSS>, or nothing
    ls -d "$DATA/$1/$2_"[0-9]* 2>/dev/null | tail -1 || true
}

queued() {  # is an LSF job with this name pending or running?
    command -v bjobs >/dev/null && bjobs -w -J "$1" 2>/dev/null | grep -q -- "$1"  # -w: bjobs cuts names to 10 chars otherwise
}

run_or_print() {
    if [ "$DRY" = 1 ]; then printf '%q ' "$@"; echo; else "$@"; fi
}

queue_args() { [ -n "$QUEUE" ] && echo "--queue $QUEUE" || true; }

scans() {  # one line per scan: case run alpha tilt membrane(1/0)
    local case alpha tilt membrane suffix
    for case in $CASES; do
        for membrane in 1 0; do
            suffix=; [ "$membrane" = 0 ] && suffix=_nomem
            for alpha in $ALPHAS; do
                echo "$case d200_${case}_a${alpha/./p}${suffix} $alpha 0 $membrane"
            done
            for tilt in $TILTS; do
                echo "$case d200_${case}_a${TILT_ALPHA/./p}_t${tilt/./p}${suffix} $TILT_ALPHA $tilt $membrane"
            done
        done
    done
}

scanned() {  # finished 4a run of this name, or nothing
    local dir; dir=$(latest fourdstem_moire "$1")
    if [ -n "$dir" ] && [ -f "$dir/images.npz" ]; then echo "$dir"; fi
}

library_of() {  # finished 4c library of this name, or nothing
    local dir; dir=$(latest bragg_library "$1")
    if [ -n "$dir" ] && [ -f "$dir/library.npz" ]; then echo "$dir"; fi
}

convergence() {
    # in this shell, as the 300 kV run was (dtu_hpc, 36 s on 2026-11-16)
    run_or_print python scripts/01a_convergence.py convergence/wse2_200kV.yaml --site "$SITE" --name wse2_200kV
    echo "then copy the converged sampling into configs/production/wse2_200kV.yaml (PROVISIONAL until then)"
}

scan() {
    local case run alpha tilt membrane relaxed extra
    while read -r case run alpha tilt membrane; do
        relaxed=$(latest relax "$case")
        if [ -z "$relaxed" ] || [ ! -f "$relaxed/relaxed.extxyz" ]; then echo "[wait] $case: no relaxation"; continue; fi
        if [ -n "$(scanned "$run")" ]; then echo "[skip] $run: done"; continue; fi
        if queued "4a_$run"; then echo "[skip] $run: queued or running"; continue; fi
        # thickness 0 keeps the flake turned over, so both scans share one frame (as the 80 kV series)
        extra=; [ "$membrane" = 0 ] && extra="--set membrane.thickness_A=0"
        [ "$tilt" != 0 ] && extra="$extra --set tilt.angle_mrad=$tilt"
        run_or_print python scripts/submit.py scripts/04a_fourdstem_moire.py "$SCAN_CONFIG" \
            --gpus 1 --cores 4 --mem 8 --walltime "$WALL" --site "$SITE" $(queue_args) \
            --name "4a_$run" \
            --driver-args "--set structure=$relaxed/relaxed.extxyz --set probe.semiangle_mrad=$alpha --set 'detector.virtual.bf=[0.0,$alpha]' $extra --name $run" \
            --submit
    done < <(scans)
}

library_config() {  # 1+1: rigid library; 6+6: depth profile from 2c + relaxed plane heights
    if [[ "$1" == par_6p6_* ]]; then echo bragg_library/depth_relaxed_heights.yaml; else echo bragg_library/default.yaml; fi
}

library_sets() {  # the extra --set of a case's library (none for 1+1)
    if [[ "$1" == par_6p6_* ]]; then
        echo "--set depth.groundtruth=$(latest groundtruth "$1") --set vertical.structure=$(latest relax "$1")/relaxed.extxyz"
    fi
}

library() {
    local case tilt name source
    for case in $CASES; do
        for tilt in 0 $TILTS; do
            if [ "$tilt" = 0 ]; then name=lib200_$case; source=$(scanned "d200_${case}_a${TILT_ALPHA/./p}_nomem")
            else name=lib200_${case}_t${tilt/./p}; source=$(scanned "d200_${case}_a${TILT_ALPHA/./p}_t${tilt/./p}_nomem"); fi
            if [ -n "$(library_of "$name")" ]; then echo "[skip] $name: built"; continue; fi
            if [ -z "$source" ]; then echo "[wait] $name: its source scan is not done"; continue; fi
            if queued "4c_$name"; then echo "[skip] $name: queued or running"; continue; fi
            # a tilted library takes its tilt from the tilted source scan
            run_or_print python scripts/submit.py scripts/04c_bragg_library.py "$(library_config "$case")" \
                --gpus 1 --cores 4 --mem 1 --walltime "$LIB_WALL" --site "$SITE" $(queue_args) \
                --name "4c_$name" \
                --driver-args "--set run=$source $(library_sets "$case") --set aperture_samples=$APERTURE --name $name" \
                --submit
        done
    done
}

fit_one() {  # case name scan_dir library_dir [extra --set ...]
    local case=$1 name=$2 scan_dir=$3 lib_dir=$4; shift 4
    local groundtruth
    if [ -n "$(latest bragg "$name")" ]; then echo "[skip] $name: fitted"; return; fi
    groundtruth=$(latest groundtruth "$case")
    run_or_print python scripts/04b_bragg_interferometry.py bragg/default.yaml --site "$SITE" --name "$name" \
        --set run="$scan_dir" --set groundtruth="$groundtruth/groundtruth.npz" \
        --set model=library --set library="$lib_dir/library.npz" "$@"
}

fit() {
    # TODO(design200): JOB=1 as one CPU job, like the 80 kV series, once the fit count is known
    #   (A: 16, B: 16 × doses, C: 12 × 2 — each under a minute on a node)
    local case run alpha tilt membrane scan_dir lib0 lib_t dose
    while read -r case run alpha tilt membrane; do
        scan_dir=$(scanned "$run")
        if [ -z "$scan_dir" ]; then echo "[wait] $run: not scanned"; continue; fi
        lib0=$(library_of "lib200_$case")
        if [ -z "$lib0" ]; then echo "[wait] $run: no untilted library"; continue; fi
        if [ "$tilt" = 0 ]; then
            fit_one "$case" "${run}_lib" "$scan_dir" "$lib0"
            for dose in $DOSES; do
                fit_one "$case" "${run}_lib_dose${dose}" "$scan_dir" "$lib0" --set noise.dose_e="$dose"
            done
        else
            fit_one "$case" "${run}_lib_t0" "$scan_dir" "$lib0"  # warns: library at 0, scan tilted
            lib_t=$(library_of "lib200_${case}_t${tilt/./p}")
            if [ -n "$lib_t" ]; then fit_one "$case" "${run}_lib" "$scan_dir" "$lib_t"; else echo "[wait] ${run}_lib: no tilted library"; fi
        fi
    done < <(scans)
}

status() {
    local case run alpha tilt membrane state
    while read -r case run alpha tilt membrane; do
        state=-
        [ -n "$(scanned "$run")" ] && state=scanned
        [ -n "$(latest bragg "${run}_lib")" ] && state=fitted
        printf "%-48s %s\n" "$run" "$state"
    done < <(scans)
    for case in $CASES; do
        for tilt in 0 $TILTS; do
            local name=lib200_$case; [ "$tilt" != 0 ] && name=${name}_t${tilt/./p}
            printf "%-48s %s\n" "$name" "$([ -n "$(library_of "$name")" ] && echo built || echo -)"
        done
    done
}

case "${1:-}" in
    convergence) convergence ;;
    scan) scan ;;
    library) library ;;
    fit) fit ;;
    status) status ;;
    *) echo "usage: bash $0 convergence|scan|library|fit|status" >&2; exit 1 ;;
esac
