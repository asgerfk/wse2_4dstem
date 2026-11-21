#!/bin/bash
# Exploratory moiré 4D-STEM (open item 2): does the Bragg-interferometry signal — the intensity
# inside the overlapping Bragg disks of the two twisted layers — survive 6 layers per side plus
# a 20 nm SiNx membrane?
#
# Cases: parallel (tear-and-stack) N+N for N = 1, 6 at 2° and 3° (moiré cells 94 and 65 Å),
# relaxed on the substrate wall (relax/substrate.yaml, adhesion 0.2 J/m²), then 04a with the
# membrane (fourdstem_moire/small_alpha_membrane.yaml) at α = 1, 1.5, 2 mrad on a GPU, 80 kV.
# Patterns are kept at full resolution (~0.1–0.45 GB per run); bin them to a detector later.
#
# Run from the repository root with the venv active, on a compute node.
#
#   bash submission/moire_4dstem_series.sh relax    # build (02a) where needed, submit the relaxations (02b)
#   bash submission/moire_4dstem_series.sh scan     # submit a GPU 04a job per relaxed case and α
#   bash submission/moire_4dstem_series.sh analyse  # 2c per relaxed case, 4b per finished scan
#   bash submission/moire_4dstem_series.sh status   # relaxed? which α are scanned / analysed?
#
# Steps skip what is done or queued, so they can be re-run. Environment:
#   DRY=1         print the submit commands instead of running them
#   SITE=...      site (default dtu_hpc; GPU jobs switch to its gpu_site)
#   CASES="..."   only these relax names (any 02b run name, e.g. a free-standing par_1p1_3deg)
#   ALPHAS="..."  only these convergence semi-angles in mrad (default "1 1.5 2")
#   WALL=hh:mm    walltime of the 04a jobs (default 01:00; the runs took 0.5–4 min on an A100)
#   MEMBRANE=0    reference scans without the SiNx: the membrane config with thickness 0, so the
#                 flake is still turned over for side 'exit' and keeps its atom order (same
#                 frame, scan and pattern grid, same phonon draws); named <case>_a<α>_nomem.
#                 A plain small_alpha.yaml run would not be turned over (maps mirrored in y).
#   SIDE=entrance membrane on the beam-entrance side (the sample mounted the other way up: beam
#                 → SiNx → bottom block → top block; default 'exit': top → bottom → SiNx). The
#                 flake is then not turned over, so compare with MEMBRANE=0 SIDE=entrance runs,
#                 not with the exit references. Runs are named <case>_a<α>_entr[_nomem].
#   QUEUE=...     GPU queue for the 04a jobs (default: the site's queue_gpu)
#   DATA=...      data root to read (default: the site's data_root)
#   VARIANTS=all  analyse/status: all four of SIDE × MEMBRANE instead of the one set above
#   JOB=1         analyse: submit the step as one LSF CPU job (4 cores, ANALYSE_WALL, default
#                 02:00) instead of running it in this shell; 2c + 4b of all 48 runs ≈ 20 min on
#                 the laptop, a few minutes on a node
#
# All analyses in one job:  VARIANTS=all JOB=1 bash submission/moire_4dstem_series.sh analyse
#
# Pilot before the full scan step (timing and memory on the free-standing 3° cell, no wait for
# the relaxations):  CASES=par_1p1_3deg ALPHAS=1.5 bash submission/moire_4dstem_series.sh scan
set -euo pipefail

SITE=${SITE:-dtu_hpc}
DRY=${DRY:-0}
ALPHAS=${ALPHAS:-1 1.5 2}
WALL=${WALL:-01:00}
MEMBRANE=${MEMBRANE:-1}
SIDE=${SIDE:-exit}
QUEUE=${QUEUE:-}
DATA=${DATA:-$(python -c "from wse2_4dstem.sites import load_site; print(load_site('$SITE').data_path().as_posix())")}
BASE=twisted/example_2p2_antiparallel_2deg.yaml
ADHESION=0.2
SCAN_CONFIG=fourdstem_moire/small_alpha_membrane.yaml

set_variant() {  # side membrane → SUFFIX (run-name suffix) and EXTRA_SET (04a overrides)
    if [ "$2" = 0 ]; then SUFFIX=_nomem; EXTRA_SET="--set membrane.thickness_A=0"
    else SUFFIX=; EXTRA_SET=; fi
    case "$1" in
        exit) ;;
        entrance) SUFFIX="_entr$SUFFIX"; EXTRA_SET="--set membrane.side=entrance $EXTRA_SET" ;;
        *) echo "SIDE must be exit or entrance, got '$1'" >&2; exit 1 ;;
    esac
}
set_variant "$SIDE" "$MEMBRANE"

variants() {  # "side membrane" per line: the one selected, or all four with VARIANTS=all
    if [ "${VARIANTS:-}" = all ]; then printf '%s
' "exit 1" "exit 0" "entrance 1" "entrance 0"
    else echo "$SIDE $MEMBRANE"; fi
}

cases() {   # one line per case: relax_name structure_name n_per_block theta
    local n theta structure
    for n in 1 6; do
        for theta in 2 3; do
            structure="par_${n}p${n}_${theta}deg"
            echo "${structure}_sub${ADHESION/./p} $structure $n $theta"
        done
    done
}

selected() {  # the cases, or only those named in $CASES (structure = relax name if not a series case)
    if [ -z "${CASES:-}" ]; then cases; return; fi
    local name line
    for name in $CASES; do
        line=$(cases | awk -v n="$name" '$1 == n')
        echo "${line:-$name $name - -}"
    done
}

latest() {  # newest run directory <task>/<name>_<YYYYmmdd-HHMMSS>, or nothing.
    # The timestamp starts with a digit, so par_1p1_3deg does not match par_1p1_3deg_sub0p2_*.
    ls -d "$DATA/$1/$2_"[0-9]* 2>/dev/null | tail -1 || true
}

queued() {  # is an LSF job with this name pending or running?
    command -v bjobs >/dev/null && bjobs -J "$1" 2>/dev/null | grep -q "$1"
}

run_or_print() {
    if [ "$DRY" = 1 ]; then printf '%q ' "$@"; echo; else "$@"; fi
}

relax() {
    while read -r name structure_name n theta; do
        if [ "$n" = - ]; then echo "[skip] $name: not a series case, nothing to relax"; continue; fi
        relaxed=$(latest relax "$name")
        if [ -n "$relaxed" ] && [ -f "$relaxed/relaxed.extxyz" ]; then echo "[skip] $name: already relaxed"; continue; fi
        if queued "relax_$name"; then echo "[skip] $name: job queued or running"; continue; fi
        structure=$(latest twisted "$structure_name")
        if [ -z "$structure" ]; then
            if [ "$DRY" = 1 ]; then echo "[dry] would build $structure_name"; structure="$DATA/twisted/${structure_name}_NEW"
            else
                python scripts/02a_build_twisted.py "$BASE" --site "$SITE" --name "$structure_name" \
                    --set n_bottom="$n" --set n_top="$n" --set theta_deg="$theta" --set interface=parallel \
                    | grep -E "atoms|ok:"
                structure=$(latest twisted "$structure_name")
            fi
        fi
        run_or_print python scripts/submit.py scripts/02b_relax.py relax/substrate.yaml \
            --template cpu_mpi_lammps --cores 8 --mem 2 --walltime 04:00 --site "$SITE" \
            --name "relax_$name" \
            --driver-args "--set structure=$structure/structure.extxyz --name $name" --submit
    done < <(selected)
}

scan() {
    local queue_args=()
    [ -n "$QUEUE" ] && queue_args=(--queue "$QUEUE")
    while read -r name _; do
        relaxed=$(latest relax "$name")
        if [ -z "$relaxed" ] || [ ! -f "$relaxed/relaxed.extxyz" ]; then echo "[wait] $name: not relaxed yet"; continue; fi
        for alpha in $ALPHAS; do
            run="${name}_a${alpha/./p}${SUFFIX}"
            done_dir=$(latest fourdstem_moire "$run")
            if [ -n "$done_dir" ] && [ -f "$done_dir/images.npz" ]; then echo "[skip] $run: done"; continue; fi
            if queued "4a_$run"; then echo "[skip] $run: job queued or running"; continue; fi
            run_or_print python scripts/submit.py scripts/04a_fourdstem_moire.py "$SCAN_CONFIG" \
                --gpus 1 --cores 4 --mem 8 --walltime "$WALL" --site "$SITE" "${queue_args[@]}" \
                --name "4a_$run" \
                --driver-args "--set structure=$relaxed/relaxed.extxyz --set probe.semiangle_mrad=$alpha --set 'detector.virtual.bf=[0.0,$alpha]' $EXTRA_SET --name $run" \
                --submit
        done
    done < <(selected)
}

analyse() {
    if [ "${JOB:-0}" = 1 ]; then submit_analyse; return; fi
    while read -r name _; do
        relaxed=$(latest relax "$name")
        if [ -z "$relaxed" ] || [ ! -f "$relaxed/relaxed.extxyz" ]; then echo "[wait] $name: not relaxed yet"; continue; fi
        groundtruth=$(latest groundtruth "$name")
        if [ -z "$groundtruth" ] || [ ! -f "$groundtruth/groundtruth.npz" ]; then
            if [ "$DRY" = 1 ]; then echo "[dry] would run 2c for $name"; groundtruth="$DATA/groundtruth/${name}_NEW"
            else
                python scripts/02c_groundtruth.py groundtruth/default.yaml --site "$SITE" --name "$name"                     --set structure="$relaxed/relaxed.extxyz"
                groundtruth=$(latest groundtruth "$name")
            fi
        fi
        while read -r side membrane; do
            set_variant "$side" "$membrane"
            for alpha in $ALPHAS; do
                run="${name}_a${alpha/./p}${SUFFIX}"
                scan_dir=$(latest fourdstem_moire "$run")
                if [ -z "$scan_dir" ] || [ ! -f "$scan_dir/images.npz" ]; then echo "[wait] $run: not scanned yet"; continue; fi
                fit=$(latest bragg "$run")
                if [ -n "$fit" ] && [ -f "$fit/bragg_fit.npz" ]; then echo "[skip] $run: analysed"; continue; fi
                run_or_print python scripts/04b_bragg_interferometry.py bragg/default.yaml --site "$SITE"                     --name "$run" --set run="$scan_dir" --set groundtruth="$groundtruth/groundtruth.npz"
            done
        done < <(variants)
    done < <(selected)
}

submit_analyse() {  # this step as one CPU job; JOB=0 inside, since LSF copies the environment
    python - <<'PY'
import os
from wse2_4dstem.hpc.lsf import JobSpec, render_job, submit
from wse2_4dstem.sites import load_site

keys = ("SITE", "SIDE", "MEMBRANE", "VARIANTS", "CASES", "ALPHAS", "DATA")
env = {key: "'" + os.environ[key] + "'" for key in keys if os.environ.get(key)}
spec = JobSpec(name="analyse_moire", template="cpu_python", n_cores=4,
               command="JOB=0 bash submission/moire_4dstem_series.sh analyse",
               walltime=os.environ.get("ANALYSE_WALL", "02:00"), env=env)
submit(render_job(spec, load_site(os.environ.get("SITE", "dtu_hpc"))), dry_run=os.environ.get("DRY") == "1")
PY
}

status() {
    while read -r side membrane; do
        set_variant "$side" "$membrane"
        [ "${VARIANTS:-}" = all ] && echo "== $side, membrane $membrane (runs <case>_a<α>$SUFFIX)"
        while read -r name _; do
            relaxed=$(r=$(latest relax "$name"); [ -n "$r" ] && [ -f "$r/relaxed.extxyz" ] && echo yes || echo -)
            line=$(printf "%-22s relaxed %-4s" "$name" "$relaxed")
            for alpha in $ALPHAS; do
                run="${name}_a${alpha/./p}${SUFFIX}"
                d=$(latest fourdstem_moire "$run")
                state=-; [ -n "$d" ] && state=started; [ -n "$d" ] && [ -f "$d/images.npz" ] && state=done
                f=$(latest bragg "$run"); [ -n "$f" ] && [ -f "$f/bragg_fit.npz" ] && state=analysed
                line+=$(printf "  α=%-4s %-8s" "$alpha" "$state")
            done
            echo "$line"
        done < <(selected)
    done < <(variants)
}

case "${1:-}" in
    relax) relax ;;
    scan) scan ;;
    analyse) analyse ;;
    status) status ;;
    *) echo "usage: bash $0 relax|scan|analyse|status" >&2; exit 1 ;;
esac
