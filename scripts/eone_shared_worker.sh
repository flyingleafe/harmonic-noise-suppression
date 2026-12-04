#!/usr/bin/env bash
# Job-side entry point. Staged audio stays on cluster scratch; only reports and model weights leave it.
set -euo pipefail
mode=${1:?smoke or fit}; case "$mode" in smoke|fit) ;; *) exit 2 ;; esac
variant=${2:-response}
case "$variant" in response|no-response) ;; *) exit 2 ;; esac
export PYTHONPATH="$PWD/src:$PWD/scripts" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
scratch=${CROSSFLIGHT_SCRATCH:-${SCRATCH:-$HOME/.cache}/hns-crossflight}
# Reuse the exact stage implementation/splits shipped in the 64 s comparison snapshot.
key=$(sha256sum scripts/crossflight_data.py | cut -c1-16)
data=$scratch/inputs-$key
mkdir -p "$data"
for rig in md2 november d3set; do
    (
        flock -x 9
        if [[ ! -f $data/$rig/manifest.json ]]; then
            python scripts/crossflight_data.py --out "$data" --rig "$rig"
        fi
    ) 9>"$data/$rig.lock"
done
group=crossflight-eone-shared-z32
args=()
if [[ $variant == no-response ]]; then
    group+=-no-response
    args+=(--no-response --joint-epochs 228 --refine-epochs 0)
fi
out=results/$group/$mode
if [[ $mode == smoke ]]; then args+=(--smoke); fi
python -u scripts/eone_shared_fit.py --data "$data" --out "$out" "${args[@]}"
python scripts/r2sync.py push "$out"
