#!/usr/bin/env bash
# Run under omnirun from a pinned checkout. Recorded audio never leaves scratch.
# pilot RIG: stage immutable data, meter all three arms on the same GPU, publish pilot receipts.
# unified RIG ARM: meter the new arm, then train with the published split and FLOP ceiling.
# polar RIG [WORKERS]: replay a budget-eligible unified fit, fit AM/PM, seal then test.
# fit RIG ARM: recheck receipts, fit & early stop, restore best, open the test flight once.
set -euo pipefail
mode=${1:?pilot, fit, unified or polar}; rig=${2:?md2, november, or d3set}
case "$rig" in md2|november|d3set) ;; *) exit 2 ;; esac
export PYTHONPATH="$PWD/src:$PWD/scripts" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export CROSSFLIGHT_REVISION=${CROSSFLIGHT_REVISION:-$(git rev-parse HEAD)}
group=${CROSSFLIGHT_GROUP:-crossflight-adam-64s}
if [[ $mode == unified ]]; then group=crossflight-unified-128; fi
if [[ $mode == polar ]]; then group=crossflight-polar-128; fi
scratch=${CROSSFLIGHT_SCRATCH:-${SCRATCH:-$HOME/.cache}/hns-crossflight}
key=$(sha256sum scripts/crossflight_data.py | cut -c1-16)
data=$scratch/inputs-$key
if [[ -d /gpfs/scratch/acw592 ]]; then
    export DLOAD_CACHE_DIR=/gpfs/scratch/acw592/dload-cache DLOAD_CACHE_BUDGET=unlimited
fi
mkdir -p "$data"
(
    flock -x 9
    if [[ ! -f $data/$rig/manifest.json ]]; then
        python scripts/crossflight_data.py --rig "$rig" --out "$data"
    fi
) 9>"$data/$rig.lock"
# Separate per-job work directories, even when the backend shares a checkout between jobs.
work=$(mktemp -d "$scratch/$rig-$mode.XXXXXXXX"); root=$work/results
folder=$root/$group; mkdir -p "$folder"
sync_results() { python scripts/r2sync.py --results-root "$root" "$@"; }
case "$mode" in
    polar)
        workers=${3:-${SLURM_CPUS_PER_TASK:-1}}
        export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
        base=crossflight-unified-128/$rig/proposed
        receipts=crossflight-adam-64s/splits/gracehopper/$rig
        sync_results pull "$base/config.json" "$base/history.jsonl" "$base/best.ckpt.fit.json" \
            "crossflight-unified-128/pilots/$rig/proposed/pilot.json" \
            "$receipts/manifest.json" "$receipts/arrays.json"
        out=$folder/$rig/proposed
        opts=(--rig "$rig" --workers "$workers" --data "$data" --results-root "$root" --revision "$CROSSFLIGHT_REVISION")
        python -u scripts/crossflight_polar_fit.py fit "${opts[@]}"
        sync_results push "$out"
        python -u scripts/crossflight_polar_fit.py test "${opts[@]}"
        sync_results push "$out/result.json"
        ;;
    unified)
        arm=${3:?proposed or gp}; case "$arm" in proposed|gp) ;; *) exit 2 ;; esac
        old=crossflight-adam-64s/$rig/$arm/config.json
        sync_results pull "$old"
        pilot=$folder/pilots/$rig/$arm
        python -u scripts/crossflight_fit.py --rig "$rig" --arm "$arm" --data "$data" --out "$pilot" --pilot
        sync_results push "$pilot/pilot.json"
        out=$folder/$rig/$arm
        python -u scripts/crossflight_fit.py --rig "$rig" --arm "$arm" --data "$data" --out "$out" \
            --group "$group" --pilots "$folder/pilots" --budget-reference "$root/$old"
        sync_results push "$out"
        ;;
    pilot)
        dest=$folder/splits/${SLURM_CLUSTER_NAME:-worker}/$rig
        mkdir -p "$dest"; cp "$data/$rig/manifest.json" "$data/$rig/arrays.json" "$dest/"
        sync_results push "$dest"
        arms=(proposed gp eone)
        if [[ $# == 3 ]]; then arms=("$3"); fi
        for arm in "${arms[@]}"; do
            out=$folder/pilots/$rig/$arm
            python -u scripts/crossflight_fit.py --rig "$rig" --arm "$arm" --data "$data" --out "$out" --pilot
            sync_results push "$out/pilot.json"
        done
        ;;
    fit)
        arm=${3:?proposed, gp, or eone}
        sync_results pull "$group/pilots/$rig"
        out=$folder/$rig/$arm
        python -u scripts/crossflight_fit.py --rig "$rig" --arm "$arm" --data "$data" --out "$out" \
            --group "$group" --pilots "$folder/pilots"
        sync_results push "$out"
        ;;
    *) echo 'expected pilot, fit, unified or polar' >&2; exit 2 ;;
esac
