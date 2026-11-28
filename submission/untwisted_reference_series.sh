#!/bin/bash
# Untwisted references for the moiré series.
#
# Cases: N+N for N = 1, 6 and stacking 2H, MX, XM at θ = 0 in the supercell of the 2° runs, relaxed
# on the substrate wall as those were (relax/substrate.yaml, adhesion 0.2 J/m², fixed in-plane cell),
# scanned with the same settings at α = 1, 1.5, 2 mrad, exit side, with and without the 20 nm SiNx.
# That is 6 relaxations and 36 scans of about 0.39 GB each (about 14 GB). The 2° 6+6 relaxation took
# 10 min on 8 cores; the 2° scans took 0.5–4 min each on an A100.
#
# Names: relax   untw_<stacking>_<N>p<N>_cell2deg_sub0p2
#        scans   <relax name>_a<α>[_nomem]
#        maps    <scan name> (the twisted scans need none: 4b stores the same intensities)
#
# Run from the repository root with the venv active, on a compute node.
#
#   bash submission/untwisted_reference_series.sh relax    # 02a where needed, submit 02b
#   bash submission/untwisted_reference_series.sh scan     # submit a GPU 04a per case, α, membrane
#   bash submission/untwisted_reference_series.sh maps     # 04d of every finished scan (JOB=1: one CPU job)
#   bash submission/untwisted_reference_series.sh status
#
# Steps skip what is done or queued, so they can be re-run. Environment:
#   DRY=1             print the submit commands instead of running them
#   SITE=...          site (default dtu_hpc; GPU jobs switch to its gpu_site)
#   STACKINGS="..."   only these stackings (default "2H MX XM")
#   LAYERS="..."      only these N (default "1 6")
#   ALPHAS="..."      only these semi-angles in mrad (default "1 1.5 2")
#   WALL=hh:mm        walltime of the 04a jobs (default 01:00)
#   QUEUE=...         GPU queue for the 04a jobs (default: the site's queue_gpu)
#   DATA=...          data root to read (default: the site's data_root)
#   JOB=1             maps: submit the step as one LSF CPU job (4 cores, MAPS_WALL, default 01:00)
set -euo pipefail

SITE=${SITE:-dtu_hpc}
DRY=${DRY:-0}
STACKINGS=${STACKINGS:-2H MX XM}
LAYERS=${LAYERS:-1 6}
ALPHAS=${ALPHAS:-1 1.5 2}
WALL=${WALL:-01:00}
QUEUE=${QUEUE:-}
DATA=${DATA:-$(python -c "from wse2_4dstem.sites import load_site; print(load_site('$SITE').data_path().as_posix())")}
CELL_THETA=2
SCAN_CONFIG=fourdstem_moire/small_alpha_membrane.yaml

cases() {  # one line per case: relax_name structure_name stacking n
    local stacking n
    for stacking in $STACKINGS; do
        for n in $LAYERS; do
            echo "untw_${stacking}_${n}p${n}_cell${CELL_THETA}deg_sub0p2 untw_${stacking}_${n}p${n}_cell${CELL_THETA}deg $stacking $n"
        done
    done
}

latest() {  # newest run directory <task>/<name>_<YYYYmmdd-HHMMSS>, or nothing
    ls -d "$DATA/$1/$2_"[0-9]* 2>/dev/null | tail -1 || true
}

queued() {  # is an LSF job with this name pending or running?
    command -v bjobs >/dev/null && bjobs -w -J "$1" 2>/dev/null | grep -q -- "$1"  # -w: bjobs cuts names to 10 chars otherwise
}

run_or_print() {
    if [ "$DRY" = 1 ]; then printf '%q ' "$@"; echo; else "$@"; fi
}

relaxed_of() {  # the finished relaxation of this name, or nothing
    local dir
    dir=$(latest relax "$1")
    if [ -n "$dir" ] && [ -f "$dir/relaxed.extxyz" ]; then echo "$dir"; fi
}

relax() {
    local name structure_name stacking n structure
    while read -r name structure_name stacking n; do
        if [ -n "$(relaxed_of "$name")" ]; then echo "[skip] $name: already relaxed"; continue; fi
        if queued "relax_$name"; then echo "[skip] $name: job queued or running"; continue; fi
        structure=$(latest twisted "$structure_name")
        if [ -z "$structure" ]; then
            if [ "$DRY" = 1 ]; then echo "[dry] would build $structure_name"; structure="$DATA/twisted/${structure_name}_NEW"
            else
                python scripts/02a_build_untwisted.py untwisted/default.yaml --site "$SITE" --name "$structure_name" \
                    --set n_bottom="$n" --set n_top="$n" --set stacking="$stacking" \
                    --set cell_theta_deg="$CELL_THETA" | grep -E "ok:"
                structure=$(latest twisted "$structure_name")
            fi
        fi
        run_or_print python scripts/submit.py scripts/02b_relax.py relax/substrate.yaml \
            --template cpu_mpi_lammps --cores 8 --mem 2 --walltime 04:00 --site "$SITE" \
            --name "relax_$name" \
            --driver-args "--set structure=$structure/structure.extxyz --name $name" --submit
    done < <(cases)
}

scan() {
    local queue_args=() name relaxed alpha membrane suffix extra run done_dir
    [ -n "$QUEUE" ] && queue_args=(--queue "$QUEUE")
    while read -r name _; do
        relaxed=$(relaxed_of "$name")
        if [ -z "$relaxed" ]; then echo "[wait] $name: not relaxed yet"; continue; fi
        for alpha in $ALPHAS; do
            for membrane in 1 0; do
                # thickness 0 keeps the flake turned over, so both scans share one frame
                if [ "$membrane" = 0 ]; then suffix=_nomem; extra="--set membrane.thickness_A=0"; else suffix=; extra=; fi
                run="${name}_a${alpha/./p}${suffix}"
                done_dir=$(latest fourdstem_moire "$run")
                if [ -n "$done_dir" ] && [ -f "$done_dir/images.npz" ]; then echo "[skip] $run: done"; continue; fi
                if queued "4a_$run"; then echo "[skip] $run: job queued or running"; continue; fi
                run_or_print python scripts/submit.py scripts/04a_fourdstem_moire.py "$SCAN_CONFIG" \
                    --gpus 1 --cores 4 --mem 8 --walltime "$WALL" --site "$SITE" ${queue_args[@]+"${queue_args[@]}"} \
                    --name "4a_$run" \
                    --driver-args "--set structure=$relaxed/relaxed.extxyz --set probe.semiangle_mrad=$alpha --set 'detector.virtual.bf=[0.0,$alpha]' $extra --name $run" \
                    --submit
            done
        done
    done < <(cases)
}

maps() {
    if [ "${JOB:-0}" = 1 ]; then submit_maps; return; fi
    local name alpha suffix run scan_dir done_dir
    while read -r name _; do
        for alpha in $ALPHAS; do
            for suffix in "" _nomem; do
                run="${name}_a${alpha/./p}${suffix}"
                scan_dir=$(latest fourdstem_moire "$run")
                if [ -z "$scan_dir" ] || [ ! -f "$scan_dir/images.npz" ]; then echo "[wait] $run: not scanned yet"; continue; fi
                done_dir=$(latest disk_maps "$run")
                if [ -n "$done_dir" ] && [ -f "$done_dir/disk_maps.npz" ]; then echo "[skip] $run: mapped"; continue; fi
                run_or_print python scripts/04d_disk_maps.py disk_maps/default.yaml --site "$SITE" \
                    --name "$run" --set run="$scan_dir"
            done
        done
    done < <(cases)
}

submit_maps() {  # this step as one CPU job; JOB=0 inside, since LSF copies the environment
    python - <<'PY'
import os
from wse2_4dstem.hpc.lsf import JobSpec, render_job, submit
from wse2_4dstem.sites import load_site

keys = ("SITE", "STACKINGS", "LAYERS", "ALPHAS", "DATA")
env = {key: "'" + os.environ[key] + "'" for key in keys if os.environ.get(key)}
spec = JobSpec(name="untwisted_maps", template="cpu_python", n_cores=4,
               command="JOB=0 bash submission/untwisted_reference_series.sh maps",
               walltime=os.environ.get("MAPS_WALL", "01:00"), env=env)
submit(render_job(spec, load_site(os.environ.get("SITE", "dtu_hpc"))), dry_run=os.environ.get("DRY") == "1")
PY
}

status() {
    local name state line alpha suffix run dir
    while read -r name _; do
        state=-; [ -n "$(relaxed_of "$name")" ] && state=yes
        line=$(printf "%-32s relaxed %-4s" "$name" "$state")
        for alpha in $ALPHAS; do
            for suffix in "" _nomem; do
                run="${name}_a${alpha/./p}${suffix}"
                dir=$(latest fourdstem_moire "$run")
                state=-; [ -n "$dir" ] && state=started; [ -n "$dir" ] && [ -f "$dir/images.npz" ] && state=scanned
                dir=$(latest disk_maps "$run"); [ -n "$dir" ] && [ -f "$dir/disk_maps.npz" ] && state=mapped
                line+=$(printf "  a%s%s=%s" "${alpha/./p}" "${suffix:+-nomem}" "$state")
            done
        done
        echo "$line"
    done < <(cases)
}

case "${1:-}" in
    relax) relax ;;
    scan) scan ;;
    maps) maps ;;
    status) status ;;
    *) echo "usage: bash $0 relax|scan|maps|status" >&2; exit 1 ;;
esac
