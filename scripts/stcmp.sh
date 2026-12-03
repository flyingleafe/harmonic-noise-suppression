#!/usr/bin/env bash
# Generator-comparison campaign dispatcher: stationary bank fits, stationary/free-flight
# baseline comparisons, the 2026-11-28 deck's survey and MD2 jobs (uni GPFS via omnirun).
# Run from the project root: bash scripts/stcmp.sh SUBCOMMAND [ARG...]
#
# Dispatch subcommands pack a deterministic overlay of their sources (uploaded once to R2
# under results/<campaign>/<prefix>-<sha16>/overlay.tgz) and submit omnirun jobs whose
# payload is $PRELUDE (pinned snapshot + overlay unpacking helpers) plus a job body.
# The released checkout ($OMNIRUN_CHECKOUT) is used only for omnirun submission and R2
# transport. Only portable fit states, receipts and derived evidence leave GPFS.
#
#   stationary-fit RIG...             stationary v4 long-arm bank fits
#   classic {quick|lee|all} RIG...    pooled classical fits on the bank's exact stationary
#                                     supports (not the historical FLY125 flight split);
#                                     rig dregon needs STCMP_DREGON_MANIFEST_SHA
#   classic-verify {quick|lee|atlas} [RIG...]
#                                     verify final GPFS/portable receipt identity (atlas:
#                                     Lee atlas probes for completed RIGs); never audio
#   engine [eone|hpn|ptr]...          native engine fits in lanes (ENGINE_GPU_BACKEND=uni,
#                                     ENGINE_LANES=a,b,mono,iris,dregon)
#   engine-bind METHOD/RIG...         cold replay + geometry binding of completed engine fits
#   engine-audit {ptr|hpn} [family|storage]
#                                     compact family-wide provenance/restore join, no audio
#   piano {setup|smoke|fit} [RIG...]  one-seed native DDSP-Piano matrix; no dataset leaves
#                                     GPFS (PIANO_AFTER=<smoke-group> chains fit after smoke)
#   score NAME SELECTION...           audit native checkpoints, then score them (waits, pulls)
#   spectrograms                      reviewed spectrogram projection (waits, pulls)
#   survey-census                     metadata-only SQLite survey census
#   survey-scene FAMILY...            scene PCM audits (detail-<family>, sonar[-calibrated])
#   survey-speed MODE SET...          speed-major survey (extract|complete|mast-band|revised|
#                                     revised-mast|chamber-audit|abstention-review|
#                                     final-mast-review)
#   flight RIG...                     refit native baselines on each proposed flight fit's
#                                     disjoint 32 s supports (FLIGHT_ARMS, FLIGHT_AFTER,
#                                     FLIGHT_DEP_FAILURE target already-staged rigs)
#   md2-common [archived-neural] [ARM...]
#                                     re-score the original MD2 paired flight fits; no training
#   analysis-bundle                   local: package the released stationary analysis only
# Job-node subcommands (run inside a job from the overlay copy):
#   engine-worker WT B J SHA METHOD RIG...   one engine lane, one rig process per worker
#   piano-job WT J MODE SHA                  one cell of the DDSP-Piano matrix ($PIANO_RIG)
set -euo pipefail
: "${OMNIRUN_CHECKOUT:=/tmp/releaseops/wt}"

GPFS=/gpfs/scratch/acw592
CMP=$GPFS/hns-stationary-comparison
ALL=$GPFS/hns-stationary-all
BASE=05d7b55e0ff8dc0bbded45aa4dbef011c003a84dc142a53fdf6dfacb6bd00133
SNAP=$GPFS/hns-conditions-20261126/snap/$BASE.tgz
SGC=stationary_generator_comparison
BANK_RIGS="f450 f330 agh agh_motor4 kuleuven maverick salford 3dr_iris nss"
PTR_RUNTIME=$CMP/engine-runtime/pinned-9eed6b0d
PIANO_RUNTIME=$CMP/runtime/piano-tf214-x86
PIANO_REV=e868b7ccd3fe31b39132048a72561d7fcf1b465f
PIANO_UPSTREAM=$PIANO_RUNTIME/ddsp-piano-$PIANO_REV
DREGON_MANIFEST_SHA=4c164fd03a863cf99d596bf3126d41cd11a4d739f6e661635b2519e42daadb83
DECK=writing/slides/2026-11-28_generator-week

# ---- job-side helpers (also shipped to every payload through $PRELUDE) ----

# snapshot DIR: verify and unpack the pinned project snapshot into DIR.
snapshot() {
    printf "%s  %s\n" "$BASE" "$SNAP" | sha256sum -c -
    tar -xzf "$SNAP" -C "$1"
}

# overlay DIR KEY SHA: pull R2 KEY/overlay.tgz below DIR/download, verify, unpack into DIR.
overlay() {
    python "$WT/scripts/r2sync.py" --results-root "$1/download" pull "$2/overlay.tgz"
    printf "%s  %s\n" "$3" "$1/download/$2/overlay.tgz" | sha256sum -c -
    tar -xzf "$1/download/$2/overlay.tgz" -C "$1"
}

# threads N: cap the BLAS/OpenMP pools.
threads() {
    export OPENBLAS_NUM_THREADS="$1" MKL_NUM_THREADS="$1" OMP_NUM_THREADS="$1"
}

# rig_manifest RIG: GPFS stationary manifest of a bank or comparison rig.
rig_manifest() {
    case "$1" in
        avq) printf '%s\n' "$GPFS/hns-stationary-rig-20261128/data/manifest.json" ;;
        dregon) printf '%s\n' "$CMP/data/dregon/manifest.json" ;;
        *)
            if [[ " $BANK_RIGS " != *" $1 "* ]]; then
                printf 'unknown stationary rig %s\n' "$1" >&2
                return 2
            fi
            printf '%s\n' "$ALL/data/$1/manifest.json"
            ;;
    esac
}

# cuda12: Apocrita does not default to its toolkit modules in non-login shells;
# load the newest site CUDA 12 toolkit and export CUDA_HOME for Numba.
cuda12() {
    local init candidate
    if ! type module >/dev/null 2>&1; then
        for init in /etc/profile.d/modules.sh /etc/profile.d/lmod.sh /usr/share/Modules/init/bash; do
            # shellcheck source=/dev/null
            if [[ -r $init ]]; then set +u; source "$init"; set -u; break; fi
        done
    fi
    if type module >/dev/null 2>&1; then
        for candidate in $(module -t avail cuda 2>&1 | grep -E '^cuda/12\.' | sort -Vr); do
            if module load "${candidate%%(*}"; then break; fi
        done
    fi
    if [[ -z ${CUDA_HOME:-} ]] && command -v nvcc >/dev/null 2>&1; then
        CUDA_HOME=$(dirname "$(dirname "$(realpath "$(command -v nvcc)")")")
        export CUDA_HOME
    fi
}

# piano_cuda: the archived, verified Piano runtime was the ARM TensorFlow 2.14 / cuDNN 8
# image; its x86_64 TF/Keras pairing on Apocrita needs CUDA 11.8 + cuDNN 8.9 and XLA's libdevice.
piano_cuda() {
    local cuda_root
    if ! type module >/dev/null 2>&1; then . /etc/profile.d/modules.sh; fi
    module load cuda/11.8.0-gcc-12.2.0 cudnn/8.9.7.29-11-cuda-11.8.0-gcc-12.2.0
    cuda_root=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
    test -r "$cuda_root/nvvm/libdevice/libdevice.10.bc"
    export XLA_FLAGS="--xla_gpu_cuda_data_dir=$cuda_root" PYTHONNOUSERSITE=1 TF_CPP_MIN_LOG_LEVEL=1
    export TF_FORCE_GPU_ALLOW_GROWTH=true TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=2
}

PRELUDE="set -euo pipefail
WT=\$PWD
$(declare -p GPFS CMP ALL BASE SNAP SGC BANK_RIGS PTR_RUNTIME PIANO_RUNTIME PIANO_UPSTREAM)
$(declare -f snapshot overlay threads rig_manifest cuda12 piano_cuda)
"

# ---- dispatcher-side helpers ----

die() { printf '%s\n' "$*" >&2; exit 2; }

# check_rigs "ALLOWED..." RIG...
check_rigs() {
    local allowed=" $1 " rig
    shift
    for rig in "$@"; do
        [[ $allowed == *" $rig "* ]] || die "unknown stationary rig: $rig"
    done
}

# r2 ARGS...: scripts/r2sync.py with this checkout's credentials.
r2() { (set -a; . ./.env; set +a; .venv/bin/python scripts/r2sync.py "$@"); }

# omni ARGS...: omnirun from the released checkout.
omni() { (cd "$OMNIRUN_CHECKOUT" && omnirun "$@"); }

# pack CAMPAIGN PREFIX PATH...: deterministic overlay -> results/CAMPAIGN/PREFIX-<sha16>/overlay.tgz,
# pushed to R2 once per digest. Sets slice, sha and bundle.
pack() {
    local campaign=$1 prefix=$2
    shift 2
    mkdir -p "results/$campaign"
    packing=$(mktemp "results/$campaign/.overlay.XXXXXX")
    trap 'rm -f "$packing"' EXIT
    tar --sort=name --exclude=__pycache__ --mtime=@0 --owner=0 --group=0 --numeric-owner \
        -cf - "$@" | gzip -n > "$packing"
    sha=$(sha256sum "$packing" | cut -d ' ' -f 1)
    slice=$prefix-${sha:0:16}
    bundle=results/$campaign/$slice
    mkdir -p "$bundle"
    mv -T "$packing" "$bundle/overlay.tgz"
    if [[ ! -f $bundle/uploaded-$sha ]]; then
        r2 push "$bundle/overlay.tgz"
        touch "$bundle/uploaded-$sha"
    fi
    printf 'source %s sha256 %s\n' "$slice" "$sha"
}

# Background submissions: spawn CMD...; reap waits for all, failing if any failed.
pids=()
spawn() { "$@" & pids+=("$!"); }
reap() {
    local pid status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    return "$status"
}

# receipt FILE OMNIRUN-ARGS...: submit and keep the omnirun receipt.
receipt() {
    local out=$1
    shift
    omni "$@" | tee "$out"
}

# ---- subcommands ----

stationary_fit() {
    (( $# )) || die 'usage: bash scripts/stcmp.sh stationary-fit <rig-id> [<rig-id> ...]'
    check_rigs "$BANK_RIGS" "$@"
    pack stationary_all source-fit scripts/stationary_rig.py scripts/stcmp.sh \
        src/experiments/noise_model/stationary_v4.py
    local body='RIG=$1; SOURCE=$2; SHA=$3
J=$ALL/jobs/fit-$RIG-$SLURM_JOB_ID
printf "stationary v4 long rig=%s source=%s sha256=%s slurm=%s\n" "$RIG" "$SOURCE" "$SHA" "$SLURM_JOB_ID"
mkdir -p "$J"
snapshot "$J"
overlay "$J" "stationary_all/$SOURCE" "$SHA"
export PYTHONPATH="$J/src:$J/scripts"
threads 1
M=$(rig_manifest "$RIG")
OUT=$J/results/stationary_all/$RIG
python "$J/scripts/stationary_rig.py" fit --manifest "$M" --rig "$RIG" --arm long --out "$OUT" --source-sha "$SHA"
# Publish all companion artifacts before the native JSON readiness marker.
cd "$J"
python "$WT/scripts/r2sync.py" push "$OUT/fit_metrics.json" "$OUT/fit_manifest.json" "$OUT/fit_rate_inputs.npz" "$OUT/responses.npz"
python "$WT/scripts/r2sync.py" push "$OUT/rig.json"
mkdir -p "$ALL/fit"
STAGED=$(mktemp -d "$ALL/fit/.$RIG.$SLURM_JOB_ID.XXXXX")
cp "$OUT/"* "$STAGED/"
mv -T "$STAGED" "$ALL/fit/$RIG"
printf "published %s/fit/%s/rig.json and stationary_all/%s/rig.json\n" "$ALL" "$RIG" "$RIG"
'
    local rig
    for rig in "$@"; do
        spawn receipt "$bundle/enqueue-$rig.txt" enqueue --backend uni-cpu --gpus 0 --cpus 2 --mem 12 --time 30m \
            --name "stationary-v4-$rig" -- bash -c "$PRELUDE$body" _ "$rig" "$slice" "$sha"
    done
    reap
}

classic() {
    (( $# >= 2 )) || die 'usage: bash scripts/stcmp.sh classic {quick|lee|all} <rig> ...'
    local arm=$1
    shift
    case "$arm" in quick|lee|all) ;; *) die "unknown classic arm: $arm" ;; esac
    check_rigs "$BANK_RIGS avq dregon" "$@"
    pack "$SGC" source-classic scripts/stcmp_classic.py scripts/stcmp.sh \
        src/experiments/generator_paper/{baselines,gp_baseline,regime_baselines}.py
    local body='RIG=$1; ARM=$2; SOURCE=$3; SHA=$4; EXPECTED_MANIFEST=${5:-}
M=$(rig_manifest "$RIG")
if [[ -n "$EXPECTED_MANIFEST" ]]; then
    printf "%s  %s\n" "$EXPECTED_MANIFEST" "$M" | sha256sum -c -
fi
J=$CMP/jobs/classic-$ARM-$RIG-$SLURM_JOB_ID
O=$J/results/$SGC
printf "stationary classical rig=%s arm=%s source=%s sha256=%s slurm=%s\n" "$RIG" "$ARM" "$SOURCE" "$SHA" "$SLURM_JOB_ID"
mkdir -p "$J"
snapshot "$J"
overlay "$J" "$SGC/$SOURCE" "$SHA"
export PYTHONPATH="$J/src:$J/scripts"
threads "${SLURM_CPUS_PER_TASK:-1}"
export OMP_PROC_BIND=close OMP_PLACES=cores OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE
cd "$J"
case "$ARM" in
    quick) families=(yang) ;;
    lee) families=(lee) ;;
    all) families=(yang lee) ;;
esac
for family in "${families[@]}"; do
    python "$J/scripts/stcmp_classic.py" fit --family "$family" --manifest "$M" --rig "$RIG" \
        --gpfs "$CMP" --publish-root "$O" --source-sha "$SHA"
    case "$family" in
        yang) methods=(yang2025 yang2025_phase) ;;
        lee) methods=(lee2026_gp lee2026_gp_colored) ;;
    esac
    for method in "${methods[@]}"; do
        python "$WT/scripts/r2sync.py" push "$O/fits/$method/$RIG" "$O/pred_receipts/$method/$RIG"
    done
done
'
    local rig time cpus submit manifest_sha
    for rig in "$@"; do
        time=30m
        if [[ $arm != quick ]]; then time=70m; fi
        cpus=2
        submit=enqueue
        # The full 64-frame, eight-microphone exact GP has 512 training points.
        if [[ $arm == lee && $rig == avq ]]; then
            time=2h30m
            cpus=8
            submit=submit
        fi
        manifest_sha=
        if [[ $rig == dregon ]]; then
            : "${STCMP_DREGON_MANIFEST_SHA:?Set corrected DREGON manifest digest}"
            manifest_sha=$STCMP_DREGON_MANIFEST_SHA
        fi
        spawn receipt "$bundle/enqueue-$arm-$rig.txt" "$submit" --backend uni-cpu --gpus 0 --cpus "$cpus" --mem 16 \
            --time "$time" --name "stcmp-classic-$arm-$rig" -- \
            bash -c "$PRELUDE$body" _ "$rig" "$arm" "$slice" "$sha" "$manifest_sha"
    done
    reap
}

classic_verify() {
    local arm
    case "${1:-}" in
        quick|lee|atlas) arm=$1; shift ;;
        *) die 'usage: bash scripts/stcmp.sh classic-verify {quick|lee|atlas} [atlas-rig ...]' ;;
    esac
    if [[ $arm == atlas && $# == 0 ]]; then die 'atlas expects one or more completed rig IDs'; fi
    pack "$SGC" source-classic-verify scripts/stcmp_classic.py scripts/stcmp.sh
    # The atlas probe reads the Lee fits with the exact fitting code (classic source
    # b06c4b91); this verify overlay is unpacked last so its stcmp_classic.py wins.
    local body='ARM=$1; SOURCE=$2; SHA=$3; shift 3
J=$CMP/jobs/classic-verify-$ARM-$SLURM_JOB_ID
mkdir -p "$J"
if [[ $ARM == atlas ]]; then
    snapshot "$J"
    PINNED=source-classic-b06c4b915fe9dca3
    overlay "$J" "$SGC/$PINNED" 75c448c87c7bb48335e3e61b121e7d9321e414be4051243cb6849080e0212c41
fi
overlay "$J" "$SGC/$SOURCE" "$SHA"
cd "$J"
threads 1
if [[ $ARM == atlas ]]; then
    O=results/$SGC
    PYTHONPATH="$J/src" python scripts/stcmp_classic.py atlas-probe --gpfs "$CMP" --publish-root "$O" "$@"
    for rig in "$@"; do
        for method in lee2026_gp lee2026_gp_colored; do
            d=$O/fits/$method/$rig
            if [[ -f $d/atlas_probe.npz ]]; then python "$WT/scripts/r2sync.py" push "$d/atlas_probe.npz"; fi
            python "$WT/scripts/r2sync.py" push "$d/atlas_probe.json"
        done
    done
    exit 0
fi
case "$ARM" in
    quick) methods=(yang2025 yang2025_phase); label=yang ;;
    lee) methods=(lee2026_gp lee2026_gp_colored); label=lee ;;
esac
selection=()
if (( $# )); then
    label=$ARM-$1
    selection=(--rigs "$@")
fi
# The earlier verification receipts remain immutable.
O=results/$SGC/classic_verification_active/$SLURM_JOB_ID/$label.json
python scripts/stcmp_classic.py verify --gpfs "$CMP" --out "$O" --methods "${methods[@]}" "${selection[@]}"
python "$WT/scripts/r2sync.py" push "$O"
'
    receipt "$bundle/enqueue-verify-$arm${1:+-$1}.txt" enqueue --backend uni-cpu --gpus 0 --cpus 1 --mem 4 --time 10m \
        --name "stcmp-classic-verify-$arm" -- bash -c "$PRELUDE$body" _ "$arm" "$slice" "$sha" "$@"
}

engine() {
    : "${ENGINE_GPU_BACKEND:=uni}"
    : "${ENGINE_LANES:=a,b,mono,iris,dregon}"
    local methods=("$@") method
    (( $# )) || methods=(eone hpn ptr)
    for method in "${methods[@]}"; do
        case "$method" in eone|hpn|ptr) ;; *) die "unknown method $method" ;; esac
    done
    pack "$SGC" source-engine scripts/stcmp_engine.py scripts/stcmp.sh \
        src/experiments/generator_paper/{engine_neural,eone_baseline}.py
    local body='SOURCE=$1; SHA=$2; METHOD=$3; shift 3
J=$CMP/jobs/$METHOD-$SLURM_JOB_ID
mkdir -p "$J"
snapshot "$J"
overlay "$J" "$SGC/$SOURCE" "$SHA"
exec bash "$J/scripts/stcmp.sh" engine-worker "$WT" "$CMP" "$J" "$SHA" "$METHOD" "$@"
'
    for method in "${methods[@]}"; do
        if [[ $method == eone ]]; then
            # Keep high-channel KU on GPU; run the one-channel source fits concurrently on CPU.
            spawn engine_lane "$method" a uni-gpushort cuda 55m kuleuven f450 avq
            spawn engine_lane "$method" b "$ENGINE_GPU_BACKEND" cuda 8h maverick salford f330 agh
            spawn engine_lane "$method" mono uni-cpu cpu 8h 3dr_iris nss agh_motor4
            spawn engine_lane "$method" dregon uni-cpu cpu 2h dregon
        else
            spawn engine_lane "$method" a "$ENGINE_GPU_BACKEND" cuda 12h kuleuven f450 avq
            spawn engine_lane "$method" b "$ENGINE_GPU_BACKEND" cuda 12h nss agh_motor4 maverick salford f330 agh
            spawn engine_lane "$method" iris uni-gpushort cuda 55m 3dr_iris
            spawn engine_lane "$method" dregon "$ENGINE_GPU_BACKEND" cuda 6h dregon
        fi
    done
    reap
}

# engine_lane METHOD LANE BACKEND DEVICE TIME RIG...: one lane, skipped unless in ENGINE_LANES.
engine_lane() {
    local method=$1 lane=$2 backend=$3 device=$4 time=$5 gpu=1 constraint=()
    shift 5
    [[ ,$ENGINE_LANES, == *,"$lane",* ]] || return 0
    [[ $device != cpu ]] || gpu=0
    if [[ $lane == iris ]]; then constraint=(--vram 32); fi
    receipt "$bundle/enqueue-$method-$lane.txt" enqueue --backend "$backend" --gpus "$gpu" --cpus 4 --mem 40 \
        --time "$time" "${constraint[@]}" --max-cost 0 --name "stcmp-$method-$lane" \
        --env "STCMP_ENGINE_DEVICE=$device" --env "ENGINE_DREGON_MANIFEST_SHA=$DREGON_MANIFEST_SHA" -- \
        bash -c "$PRELUDE$body" _ "$slice" "$sha" "$method" "$@"
}

engine_worker() {
    local WT=$1 B=$2 J=$3 SHA=$4 METHOD=$5
    shift 5
    local DEVICE=${STCMP_ENGINE_DEVICE:-cuda} PYTHON
    PYTHON=$(command -v python)
    threads 2
    export NUMBA_NUM_THREADS=2 PYTHONPATH="$J/src:$J/scripts"
    mkdir -p "$J/results"
    ln -s "$B" "$J/results/$SGC"

    if [[ $METHOD != eone ]]; then
        # The prior native jobs used the project Torch/Numba runtime with public,
        # pinned torchlpc 0.6 and the exact official engine source revision.
        mkdir -p "${PTR_RUNTIME%/*}"
        {
            flock -x 9
            if [[ ! -d $PTR_RUNTIME ]]; then
                TMP=$(mktemp -d "${PTR_RUNTIME%/*}/.bootstrap.XXXXXX")
                trap 'rm -rf "$TMP"' EXIT
                git init -q "$TMP/ptr-model"
                git -C "$TMP/ptr-model" fetch -q --depth 1 https://github.com/rdoerfler/ptr-model.git 9eed6b0d26e1d65cb6b892a125215dca32c97a37
                git -C "$TMP/ptr-model" checkout -q --detach FETCH_HEAD
                uv pip install --python "$PYTHON" --no-deps --target "$TMP/deps" torchlpc==0.6
                mv -T "$TMP" "$PTR_RUNTIME"
                trap - EXIT
            fi
        } 9>"${PTR_RUNTIME%/*}/.lock"
        export HNS_PTR_UPSTREAM="$PTR_RUNTIME/ptr-model" PYTHONPATH="$PYTHONPATH:$PTR_RUNTIME/deps"
        if [[ $DEVICE == cuda ]]; then
            cuda12
            nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
            "$PYTHON" - <<'PY'
import numpy as np
import torch
import torchlpc
from numba import cuda
from numba.cuda.cuda_paths import get_cuda_paths
print("Torch", torch.__version__, "Numba CUDA", cuda.is_available(), get_cuda_paths(), flush=True)
assert torch.cuda.is_available() and cuda.is_available()
@cuda.jit
def increment(x):
    i = cuda.grid(1)
    if i < x.size:
        x[i] += 1
x = cuda.to_device(np.arange(4, dtype=np.float32))
increment[1, 32](x)
np.testing.assert_array_equal(x.copy_to_host(), np.arange(1, 5, dtype=np.float32))
PY
        fi
    fi

    cd "$J"
    mkdir -p "$B/engine-runtime/locks"
    local failed=0 rig M method_id FIT RECEIPTS metadata mode_args artifact_files artifacts rig_fd
    for rig in "$@"; do
        M=$(rig_manifest "$rig")
        if [[ $rig == dregon ]]; then
            printf '%s  %s\n' "${ENGINE_DREGON_MANIFEST_SHA:?DREGON fit requires the revised SHA}" "$M" | sha256sum -c -
        fi
        method_id=doerfler2026_$METHOD
        FIT=results/$SGC/fits/$method_id/$rig
        RECEIPTS=results/$SGC/pred_receipts/$method_id/$rig
        exec {rig_fd}>"$B/engine-runtime/locks/$method_id-$rig.lock"
        if ! flock -n "$rig_fd"; then
            echo "Another worker owns $method_id/$rig" >&2
            exec {rig_fd}>&-
            failed=1
            continue
        fi
        printf 'Running %s/%s in %s (job %s)\n' "$METHOD" "$rig" "$DEVICE" "$SLURM_JOB_ID"
        metadata=$J/targets-$rig.json
        mode_args=()
        if [[ ${STCMP_ENGINE_REQUIRE_INAPPLICABLE:-0} == 1 ]]; then mode_args+=(--require-inapplicable); fi
        if ! "$PYTHON" -c 'import sys; from pathlib import Path; from stcmp_engine import staged_test_metadata; staged_test_metadata(*map(Path, sys.argv[1:]))' "$M" "$metadata" ||
           ! "$PYTHON" -u "$J/scripts/stcmp_engine.py" fit "$METHOD" "$rig" "$M" --root "$B" --device "$DEVICE" --source-sha "$SHA" --targets "$metadata" "${mode_args[@]}"; then
            printf 'FAILED native %s/%s\n' "$METHOD" "$rig" >&2
            failed=1
            exec {rig_fd}>&-
            continue
        fi
        # Upload only portable fit states/summaries and receipts, never the PCM tree.
        # The fit receipt acts as the last readiness object locally and on R2.
        artifact_files=$("$PYTHON" -c 'import sys; from pathlib import Path; from stcmp_engine import publication_artifacts; print("\n".join(map(str, publication_artifacts(*map(Path, sys.argv[1:])))))' "$FIT" "$RECEIPTS" "$metadata")
        mapfile -t artifacts <<< "$artifact_files"
        "$PYTHON" "$WT/scripts/r2sync.py" push "${artifacts[@]}"
        "$PYTHON" "$WT/scripts/r2sync.py" push "$FIT/fit_receipt.json"
        exec {rig_fd}>&-
    done
    return "$failed"
}

engine_bind() {
    (( $# )) || die 'Provide completed METHOD/RIG fits to cold replay and bind'
    local key
    for key in "$@"; do
        [[ $key =~ ^(eone|ptr|hpn)/[a-z0-9_]+$ ]] || die "Invalid fit key: $key"
    done
    pack "$SGC" source-engine-cold scripts/stcmp_engine.py scripts/stcmp.sh \
        src/experiments/generator_paper/{engine_neural,eone_baseline}.py
    local body='SOURCE=$1; SHA=$2; shift 2
J=$CMP/jobs/engine-bind-$SLURM_JOB_ID
mkdir -p "$J"
snapshot "$J"
overlay "$J" "$SGC/$SOURCE" "$SHA"
LOCKS=$CMP/engine-runtime/locks
export HNS_PTR_UPSTREAM=$PTR_RUNTIME/ptr-model
export PYTHONPATH=$J/src:$J/scripts:$PTR_RUNTIME/deps
threads 2
cd "$J"
mkdir -p results "$CMP/verification" "$LOCKS"
ln -s "$CMP" "results/$SGC"
for KEY in "$@"; do
    exec {fit_fd}>"$LOCKS/doerfler2026_${KEY/\//-}.lock"
    flock -n "$fit_fd"
done
OUT=results/$SGC/verification/engine-geometry-binding-$SLURM_JOB_ID.json
python -u "$J/scripts/stcmp_engine.py" verify "$CMP" "$OUT" --bind-geometry --replay "$@"
for KEY in "$@"; do
    FIT=results/$SGC/fits/doerfler2026_$KEY
    python "$WT/scripts/r2sync.py" push "$FIT/geometry.json" "$FIT/geometry.npz"
    python "$WT/scripts/r2sync.py" push "$FIT/fit_receipt.json"
done
python "$WT/scripts/r2sync.py" push "$OUT"
'
    omni enqueue --backend uni-cpu --gpus 0 --cpus 4 --mem 20 --time 45m --name stcmp-engine-bind -- \
        bash -c "$PRELUDE$body" _ "$slice" "$sha" "$@"
}

engine_audit() {
    local method=${1:-} scope=${2:-family}
    case "$method" in ptr|hpn) ;; *) die 'usage: bash scripts/stcmp.sh engine-audit {ptr|hpn} [family|storage]' ;; esac
    case "$scope" in family|storage) ;; *) die "unknown engine audit scope: $scope" ;; esac
    pack "$SGC" source-engine-family scripts/stcmp_score.py scripts/stcmp_engine.py scripts/stcmp.sh \
        src/data_processing/noise_model/{__init__,render,v4,line_phase}.py
    local body='J=$CMP/jobs/engine-family-audit-$SLURM_JOB_ID
mkdir -p "$J"
snapshot "$J"
overlay "$J" "$SGC/$1" "$2"
cd "$J"
export PYTHONPATH="$J/src:$J/scripts"
threads 1
OUT=results/$SGC/verification/engine-$4-$3.json
python -u "$J/scripts/stcmp_score.py" "engine-$4-audit" "$3" "$OUT"
python "$WT/scripts/r2sync.py" push "$OUT"
cp "$OUT" "$CMP/verification/"
'
    omni enqueue --backend uni-cpu --gpus 0 --cpus 2 --mem 12 --time 20m \
        --name "stcmp-engine-$scope-$method" -- bash -c "$PRELUDE$body" _ "$slice" "$sha" "$method" "$scope"
}

piano() {
    local MODE=${1:?usage: stcmp.sh piano setup|smoke|fit [rig ...]} backend gpus wall
    shift
    case "$MODE" in
        setup) backend=uni-cpu; gpus=0; wall=45m; set -- agh ;;
        smoke) backend=uni-gpushort; gpus=1; wall=30m; if (( !$# )); then set -- kuleuven agh_motor4; fi ;;
        fit)
            backend=uni; gpus=1; wall=6h
            if (( !$# )); then set -- f450 f330 agh kuleuven maverick salford 3dr_iris nss avq dregon agh_motor4; fi ;;
        *) die "unknown mode: $MODE" ;;
    esac
    check_rigs "$BANK_RIGS avq dregon" "$@"
    pack "$SGC" source-piano scripts/stcmp_piano.py scripts/stcmp.sh \
        src/experiments/generator_paper/{piano_baseline,neural_run}.py \
        results/noise_generator_paper/neural_extension/piano_runtime_requirements.txt
    local body='umask 077
MODE=$1; SOURCE=$2; SHA=$3
RIG=${PIANO_RIG:?}
J=$CMP/jobs/piano-$MODE-$RIG-$SLURM_JOB_ID
printf "Piano %s rig=%s source=%s sha256=%s slurm=%s\n" "$MODE" "$RIG" "$SOURCE" "$SHA" "$SLURM_JOB_ID"
mkdir -p "$J"
snapshot "$J"
overlay "$J" "$SGC/$SOURCE" "$SHA"
exec bash "$J/scripts/stcmp.sh" piano-job "$WT" "$J" "$MODE" "$SHA"
'
    local rigs group args=()
    rigs=$(IFS=,; echo "$*")
    group=stcmp-piano-$MODE-${sha:0:8}-$(date +%s)
    if [[ -n ${PIANO_AFTER:-} ]]; then args+=(--after "$PIANO_AFTER"); fi
    receipt "$bundle/$group.txt" submit --backend "$backend" --gpus "$gpus" --cpus 4 --mem 24 --time "$wall" \
        --name "stcmp-piano-$MODE" --matrix "PIANO_RIG=$rigs" --group "$group" "${args[@]}" -- \
        bash -lc "$PRELUDE$body" _ "$MODE" "$slice" "$sha"
}

piano_job() {
    umask 077
    local WT=$1 J=$2 MODE=$3 SHA=$4
    local RIG=${PIANO_RIG:?} R=$PIANO_RUNTIME METHOD=renault2023_piano M PY NATIVE_PY
    M=$(rig_manifest "$RIG")
    PY=$(command -v python)
    NATIVE_PY=$R/venv/bin/python
    export PYTHONPATH="$J/src" PYTHONNOUSERSITE=1
    if [[ $MODE == setup ]]; then
        # Use the x86_64 TF/Keras package pairing of the archived ARM TF 2.14 image.
        mkdir -p "$R"
        exec 9>"$R/.setup.lock"
        flock 9
        if [[ -f "$R/READY" ]]; then return 0; fi
        cd "$R"
        export UV_CACHE_DIR="$R/uv-cache" UV_PYTHON_INSTALL_DIR="$R/pythons"
        uv venv -p 3.10 "$R/venv"
        local requirements=$J/results/noise_generator_paper/neural_extension/piano_runtime_requirements.txt
        uv pip install --python "$NATIVE_PY" -r <(grep -v '^crepe==' "$requirements") \
            tensorflow==2.14.1 setuptools==80.9.0 wheel==0.45.1
        uv pip install --python "$NATIVE_PY" --no-build-isolation crepe==0.0.12
        uv pip install --python "$NATIVE_PY" --no-deps ddsp==3.7.0
        curl -fLsS --retry 3 "https://codeload.github.com/lrenault/ddsp-piano/tar.gz/$PIANO_REV" -o upstream.tgz
        tar -xzf upstream.tgz
        PYTHONPATH="$J/src:$PIANO_UPSTREAM" "$NATIVE_PY" -c 'import tensorflow, ddsp, ddsp_piano; assert ddsp.__version__ == "3.7.0"'
        uv pip freeze --python "$NATIVE_PY" > packages.txt
        touch READY
        return 0
    fi
    [[ -f "$R/READY" && -f "$M" ]]
    if [[ $RIG == dregon ]]; then
        printf '%s  %s\n' "$DREGON_MANIFEST_SHA" "$M" | sha256sum -c -
    fi
    piano_cuda
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
    threads 4
    local CLI=$J/scripts/stcmp_piano.py
    local NATIVE=("$NATIVE_PY" "$CLI") D=(--upstream "$PIANO_UPSTREAM" --device cuda) COMMON=(--rig "$RIG")
    local FIT=$CMP/fits/$METHOD/$RIG PRED=$CMP/pred/$METHOD/$RIG RCPT=$CMP/pred_receipts/$METHOD/$RIG
    if [[ $MODE == smoke ]]; then
        COMMON+=(--smoke)
        FIT=$J/loaded-fit
        PRED=$J/smoke-pred
        RCPT=$J/smoke-receipts
    fi
    mkdir -p "${FIT%/*}" "${PRED%/*}" "${RCPT%/*}"
    exec 9>"${FIT%/*}/.$RIG.lock"
    flock 9
    if [[ ! -f "$FIT/fit.json" ]]; then
        "$NATIVE_PY" - <<'PYTHON'
import tensorflow as tf
assert tf.config.list_physical_devices("GPU"), "TensorFlow cannot see the requested GPU"
print(tf.__version__, tf.keras.layers.GRU(64, return_sequences=True)(tf.zeros([1, 1, 32])).shape)
PYTHON
        "${NATIVE[@]}" fit "${COMMON[@]}" "${D[@]}" --manifest "$M" --out "$J/new-fit" --source-sha "$SHA"
        cp "$R/packages.txt" "$J/new-fit/runtime-packages.txt"
        mv -T "$J/new-fit" "$FIT"
    fi
    "$PY" "$CLI" requests "${COMMON[@]}" --manifest "$M" --fit "$FIT" --out "$J/requests" --source-sha "$SHA"
    "${NATIVE[@]}" render "${COMMON[@]}" "${D[@]}" --fit "$FIT" --requests "$J/requests" --out "$PRED" --receipts "$RCPT" --source-sha "$SHA"
    # Publish every expected artifact individually. The fit index is the last
    # readiness marker; the private GPFS prediction data is never staged to R2.
    local PUB=$J/results/$SGC
    local F=$PUB/fits/$METHOD/$RIG P=$PUB/pred_receipts/$METHOD/$RIG
    "$PY" "$CLI" package "${COMMON[@]}" --manifest "$M" --fit "$FIT" --pred "$PRED" --receipts "$RCPT" --out "$PUB" --source-sha "$SHA"
    if [[ $MODE == smoke ]]; then return 0; fi
    local published=("$F/runtime-packages.txt" "$P/"*.json) archive
    for archive in "$F"/state-*.tgz; do
        if [[ -f "$archive" ]]; then published+=("$archive"); fi
    done
    cd "$J"
    "$PY" "$WT/scripts/r2sync.py" push "${published[@]}"
    "$PY" "$WT/scripts/r2sync.py" push "$F/fit.json"
    printf 'Published %s/%s fit=%s pred=%s receipts=%s\n' "$METHOD" "$RIG" "$FIT" "$PRED" "$RCPT"
}

score() {
    # The job always audits native checkpoints before scoring them. Reject invalid
    # selections before uploading overlays or touching existing experiment outputs.
    local name=${1:?usage: stcmp.sh score NAME --methods ...}
    shift
    [[ $name =~ ^[a-z0-9-]+$ ]] || die "invalid score batch name: $name"
    PYTHONPATH="$PWD/src:$PWD/scripts" OPENBLAS_NUM_THREADS=1 .venv/bin/python - "$@" <<'PY'
import argparse
from stcmp_score import NATIVE_METHODS, add_selection_arguments

parser = argparse.ArgumentParser(prog="stcmp.sh score BATCH")
add_selection_arguments(parser, NATIVE_METHODS, required=True)
parser.parse_args()
PY
    # The scored references are exact tested source files, not an arbitrary prior score CSV.
    local inputs
    mapfile -t inputs < <(.venv/bin/python - <<'PY'
import json
from pathlib import Path
bank=Path('results/stationary_all/bank'); c=json.loads((bank/'catalog.json').read_text()); files={str(bank/'catalog.json')}
for r in (c['rigs']|c['additional_configurations']).values():
 files.update((str(bank/r['payload']),'results/'+r['validation_receipt']))
print('\n'.join(sorted(files)))
PY
)
    pack "$SGC" score-code scripts/stcmp_score.py scripts/stcmp.sh \
        src/data_processing/noise_model/{__init__,render,v4,line_phase}.py "${inputs[@]}"
    local body='batch=$1; slice=$2; hash=$3; shift 3
J=$CMP/jobs/reviewed-score-$SLURM_JOB_ID
mkdir -p "$J"
snapshot "$J"
overlay "$J" "$SGC/$slice" "$hash"
cd "$J"
threads 1
export NUMBA_NUM_THREADS=1 PYTHONPATH="$J/src:$J/scripts"
top=results/$SGC
python scripts/stcmp_score.py audit "$top/audits/$batch" "$@"
python scripts/stcmp_score.py score results "$top/scores/$batch" --allow-missing "$@"
python "$WT/scripts/r2sync.py" push "$top/audits/$batch" "$top/scores/$batch"
'
    local q job
    q=$(omni enqueue --backend uni-cpu --gpus 0 --cpus 2 --mem 12 --time 60m --name "stc-final-$name" -- \
        bash -c "$PRELUDE$body" _ "$name" "$slice" "$sha" "$@")
    echo "$q"
    job=${q##* }
    omnirun wait "$job" || { omnirun logs "$job" | tail -24; exit 1; }
    omnirun logs "$job" | tail -13
    r2 pull "$SGC/audits/$name" "$SGC/scores/$name"
}

spectrograms() {
    local root=results/$SGC
    pack "$SGC" source-spectrograms scripts/stcmp_score.py scripts/stcmp.sh \
        src/data_processing/noise_model/{__init__,render,v4,line_phase}.py \
        "$root/analysis/by_clip.tsv" results/stationary_all/bank/catalog.json
    local body='source_slice=$1; source_digest=$2
J=$CMP/jobs/spectrograms-$SLURM_JOB_ID
mkdir -p "$J"
snapshot "$J"
overlay "$J" "$SGC/$source_slice" "$source_digest"
cd "$J"
threads 1
export PYTHONPATH="$J/src:$J/scripts"
root=results/$SGC
out=$root/spectrograms/spectrograms.json
python scripts/stcmp_score.py spectrograms "$root/analysis/by_clip.tsv" results/stationary_all/bank/catalog.json "$out"
python "$WT/scripts/r2sync.py" push "$out"
'
    local q job
    q=$(omni enqueue --backend uni-cpu --gpus 0 --cpus 2 --mem 8 --time 20m \
        --max-cost 0 --name stcmp-spectrograms -- bash -c "$PRELUDE$body" _ "$slice" "$sha")
    printf '%s\n' "$q" | tee "$bundle/enqueue.txt"
    job=${q##* }
    omnirun wait "$job" || { omnirun logs "$job"; exit 1; }
    omnirun logs "$job"
    r2 pull "$SGC/spectrograms"
    sha256sum "$root/spectrograms/spectrograms.json"
}

survey_census() {
    # Metadata-only SQLite scans.
    local out=results/$SGC/survey
    pack "$SGC" source-survey scripts/stcmp_survey.py scripts/stcmp.sh \
        src/data_processing/recording_annotations/{*.py,parents.json} \
        dload.lock results/static_rig/constant_recording_annotations_497ea2c5828a.tsv
    mkdir -p "$out"
    local body='SOURCE=$1; SHA=$2
J=$CMP/survey/$SLURM_JOB_ID
mkdir -p "$J"
snapshot "$J"
overlay "$J" "$SGC/$SOURCE" "$SHA"
cd "$J"
export PYTHONPATH="$J/src" DLOAD_CACHE_DIR="$J/cache"
threads 1
OUT=results/$SGC/survey
python scripts/stcmp_survey.py census --groups results/static_rig/constant_recording_annotations_497ea2c5828a.tsv --pins src/data_processing/recording_annotations/parents.json --lock dload.lock --out "$OUT/census.json"
python "$WT/scripts/r2sync.py" push "$OUT/census.json"
'
    receipt "$out/census-job.txt" enqueue --backend uni-cpu --gpus 0 --cpus 2 --mem 8 --time 25m \
        --name stcmp-survey-census -- bash -c "$PRELUDE$body" _ "$slice" "$sha"
}

survey_scene() {
    local R=survey-scene-20261130 family
    pack "$R" source scripts/stcmp_survey_pcm.py scripts/stcmp_survey.py scripts/stcmp.sh
    local body='umask 077
R=survey-scene-20261130; F=$1; SRC=$2; DIGEST=$3
J=$GPFS/hns-survey-scene-20261130/$SLURM_JOB_ID
mkdir -p "$J/results/$R/$F"
snapshot "$J"
overlay "$J" "$R/$SRC" "$DIGEST"
export PYTHONPATH="$J/src:$J/scripts" DLOAD_CACHE_DIR=$GPFS/dload-cache DLOAD_CACHE_BUDGET=unlimited
threads 1
if [[ -f "$WT/.env" ]]; then set -a; source "$WT/.env"; set +a; fi
cd "$J"
if [[ $F == detail-* ]]; then
    FAMILY=${F#detail-}
    python "$WT/scripts/r2sync.py" --results-root "$J/download" pull "$R/$FAMILY/scan.tgz"
    mkdir -p scans
    tar -xzf "$J/download/$R/$FAMILY/scan.tgz" -C scans
    python -u scripts/stcmp_survey_pcm.py scene-detail "$FAMILY" scans plots
elif [[ $F == sonar || $F == sonar-calibrated ]]; then
    mkdir -p plots
    python -u scripts/stcmp_survey_pcm.py scene-sonar plots/sonar.json
else
    python -u scripts/stcmp_survey_pcm.py scene-pcm "$F" plots
fi
tar -czf "$J/results/$R/$F/scan.tgz" -C plots .
python "$WT/scripts/r2sync.py" --results-root "$J/results" push "$J/results/$R/$F/scan.tgz"
'
    for family in "$@"; do
        spawn omni enqueue --backend uni-cpu --gpus 0 --cpus 4 --mem 8 --time 45m --max-cost 0 --name "scene-$family" -- \
            bash -c "$PRELUDE$body" _ "$family" "$slice" "$sha"
    done
    reap
}

survey_speed() {
    local mode=${1:?usage: stcmp.sh survey-speed MODE SET...} dataset
    shift
    local files=(scripts/stcmp_survey_pcm.py scripts/stcmp_survey.py scripts/stcmp.sh
                 src/data_processing/{__init__.py,recording_annotations,streams.py,frames.py} dload.toml dload.lock)
    case "$mode" in
        final-mast-review) files+=("$DECK/assets/survey-evidence/speed-major-metrics.json"); set -- "$mode" ;;
        abstention-review) files+=("$DECK/assets/survey-evidence/speed-major-abstentions.json"); set -- "$mode" ;;
    esac
    pack survey-speed-major source "${files[@]}"
    local body='R=survey-speed-major; W=writing/slides/2026-11-28_generator-week
SOURCE=$1; DIGEST=$2; MODE=$3; SET=$4
B=$GPFS/hns-uni-publish-20261126/survey-speed-major
J=$B/jobs/${SLURM_JOB_ID:?}; mkdir -p "$J" "$B/spectra"
overlay "$J" "$R/$SOURCE" "$DIGEST"
if [[ -f $WT/.env ]]; then ln -s "$WT/.env" "$J/.env"; fi
export PYTHONPATH="$J/src:$WT/src" PYTHONUNBUFFERED=1
threads 1
export MPLCONFIGDIR="$J/mpl" DLOAD_CACHE_DIR=$GPFS/hns-uni-publish-20261126/dload-cache
CLI=$J/scripts/stcmp_survey_pcm.py
if [[ $MODE == complete || $MODE == extract ]]; then
    python "$CLI" speed-extract "$SET" "$B/spectra" --workers "${SLURM_CPUS_PER_TASK:-4}"
fi
if [[ $MODE == abstention-review || $MODE == final-mast-review ]]; then
    O=$J/results/$R/$MODE; mkdir -p "$O"
    if [[ $MODE == final-mast-review ]]; then
        input=$J/$W/assets/survey-evidence/speed-major-metrics.json
        opts=(--new-mast-only)
    else
        input=$J/$W/assets/survey-evidence/speed-major-abstentions.json
        opts=()
    fi
    python "$CLI" speed-inspect "$B/spectra" "$O" "$input" "${opts[@]}"
    python "$WT/scripts/r2sync.py" --results-root "$J/results" push "$O"
    exit
fi
if [[ $MODE != extract ]]; then
    sub=$SET; opts=()
    if [[ $MODE == mast-band ]]; then sub=$SET-mast-band; opts=(--mast-band); fi
    if [[ $MODE == revised ]]; then sub=$SET-v2; opts=(--no-plots); fi
    if [[ $MODE == revised-mast ]]; then sub=$SET-v2-mast-band; opts=(--mast-band --no-plots); fi
    if [[ $MODE == chamber-audit ]]; then
        sub=$SET-extra; opts=(--takes 48-FF 57-FF 48-H1 58-H1 58-HF 58-FB 04-HF 03-36-S-30m)
    fi
    O=$J/results/$R/$sub; mkdir -p "$O"
    python "$CLI" speed-infer "$B/spectra" "$O" "$SET" "${opts[@]}"
    python "$WT/scripts/r2sync.py" --results-root "$J/results" push "$O"
fi
'
    for dataset in "$@"; do
        omni submit --backend uni-cpu --gpus 0 --cpus 6 --mem 24 --time 45m --max-cost 0 \
            --name "speed-major-$mode-$dataset" -- bash -c "$PRELUDE$body" _ "$slice" "$sha" "$mode" "$dataset"
    done
}

flight() {
    local R=freeflight_generator_comparison
    pack "$R" source scripts/stcmp_flight.py scripts/stcmp.sh \
        scripts/{november_cruise_inputs,november_cruise_fit,stcmp_classic,stcmp_score,stcmp_engine,stcmp_piano}.py \
        src/experiments/{__init__.py,generator_paper,noise_model,stochastic_fit} src/data_processing/noise_model \
        src/data_processing/sources/d3set_files.tsv
    local body='umask 077
R=freeflight_generator_comparison
B=$GPFS/hns-freeflight-generator-20261129
SOURCE=$1; DIGEST=$2; RIG=$3; ARM=$4
J=$B/jobs/$SLURM_JOB_ID; O=$J/results/$R/$RIG/$ARM
mkdir -p "$O"
snapshot "$J"
overlay "$J" "$R/$SOURCE" "$DIGEST"
nthreads=${SLURM_CPUS_PER_TASK:-2}
export PYTHONPATH="$J/src:$J/scripts"
threads "$nthreads"
export DLOAD_CACHE_DIR=$GPFS/dload-cache DLOAD_CACHE_BUDGET=unlimited
cd "$J"
M=$B/data/$RIG/manifest.json
METHODS=()
case "$ARM" in
    stage)
        if [[ $RIG == november_* ]]; then
            REC=${RIG##*_}
            python scripts/november_cruise_inputs.py --recording "${REC^^}" --out "$B/november"
        fi
        python scripts/stcmp_flight.py stage --rig "$RIG" --work "$B" --november "$B/november"
        cp "$M" "$O/manifest.json"
        [[ ! -f ${M%/*}/source.json ]] || cp "${M%/*}/source.json" "$O/"
        ;;
    proposed)
        python scripts/stcmp_flight.py proposed --rig "$RIG" --work "$B" --threads "$nthreads" --deadline 43
        METHODS=(ours_matched)
        ;;
    render-proposed)
        O=$J/results/$R/$RIG/proposed
        mkdir -p "$O"
        python scripts/stcmp_flight.py render --rig "$RIG" --work "$B"
        METHODS=(ours_matched)
        ;;
    yang|lee)
        python scripts/stcmp_classic.py fit --family "$ARM" --manifest "$M" --rig "$RIG" --gpfs "$B" --publish-root "$B/portable" --source-sha "$DIGEST"
        case "$ARM" in
            yang) METHODS=(yang2025 yang2025_phase) ;;
            lee) METHODS=(lee2026_gp lee2026_gp_colored) ;;
        esac
        ;;
    eone|ptr|hpn)
        DEVICE=cpu
        if [[ $ARM != eone ]]; then
            DEVICE=cuda
            export HNS_PTR_UPSTREAM="$PTR_RUNTIME/ptr-model" PYTHONPATH="$PYTHONPATH:$PTR_RUNTIME/deps"
            cuda12
        fi
        python -c "from pathlib import Path; import sys; from stcmp_engine import staged_test_metadata; staged_test_metadata(*map(Path,sys.argv[1:]))" "$M" "$J/targets.json"
        python -u scripts/stcmp_engine.py fit "$ARM" "$RIG" "$M" --root "$B" --device "$DEVICE" --source-sha "$DIGEST" --targets "$J/targets.json"
        METHODS=("doerfler2026_$ARM")
        ;;
    piano)
        test -f "$PIANO_RUNTIME/READY"
        piano_cuda
        CLI=scripts/stcmp_piano.py; F=$B/fits/renault2023_piano/$RIG
        P=$B/pred/renault2023_piano/$RIG; C=$B/pred_receipts/renault2023_piano/$RIG
        "$PIANO_RUNTIME/venv/bin/python" "$CLI" fit --rig "$RIG" --manifest "$M" --out "$F" --upstream "$PIANO_UPSTREAM" --device cuda --source-sha "$DIGEST"
        python "$CLI" requests --rig "$RIG" --manifest "$M" --fit "$F" --out "$J/requests" --source-sha "$DIGEST"
        "$PIANO_RUNTIME/venv/bin/python" "$CLI" render --rig "$RIG" --fit "$F" --requests "$J/requests" --out "$P" --receipts "$C" --upstream "$PIANO_UPSTREAM" --device cuda --source-sha "$DIGEST"
        METHODS=(renault2023_piano)
        ;;
    reexport)
        base=$J/results/$R/$RIG
        families=(yang lee eone ptr hpn piano)
        if [[ $RIG == d3set_25_oct ]]; then
            families+=(proposed)
            python "$WT/scripts/r2sync.py" --results-root "$J/original" pull "$R/$RIG/proposed/metrics.json"
        fi
        for family in "${families[@]}"; do
            proof_args=()
            case "$family" in
                yang) methods=(yang2025 yang2025_phase) ;;
                lee) methods=(lee2026_gp lee2026_gp_colored) ;;
                eone|ptr|hpn) methods=("doerfler2026_$family") ;;
                piano) methods=(renault2023_piano) ;;
                proposed)
                    methods=(ours_matched)
                    proof_args=(--prior-v4 "$J/original/$R/$RIG/proposed/metrics.json")
                    ;;
            esac
            mkdir -p "$base/$family"
            python scripts/stcmp_flight.py export-remote --rig "$RIG" --work "$B" \
                --out "$base/$family" "${proof_args[@]}" "${methods[@]}"
        done
        for family in "${families[@]}"; do
            python "$WT/scripts/r2sync.py" push "$base/$family"
        done
        exit 0
        ;;
    *) exit 2 ;;
esac
if (( ${#METHODS[@]} )); then
    python scripts/stcmp_flight.py export-remote --rig "$RIG" --work "$B" --out "$O" "${METHODS[@]}"
fi
python "$WT/scripts/r2sync.py" push "$O"
'
    local rig prefix deps methods arm backend gpus duration placement queued stage
    for rig in "$@"; do
        case "$rig" in
            d3set_25_oct) prefix=ff-d3set ;;
            november_m100_fly018|november_m100_fly022) prefix=ff-m100-${rig##*fly} ;;
            *) die "unknown flight rig: $rig" ;;
        esac
        deps=()
        # FLIGHT_ARMS and FLIGHT_AFTER may target a single rig with an already-staged manifest.
        # The default submits a complete staging + fit campaign for each specified rig.
        if [[ -n ${FLIGHT_ARMS:-} ]]; then
            read -ra methods <<< "$FLIGHT_ARMS"
            if [[ -n ${FLIGHT_AFTER:-} ]]; then
                local after dep
                read -ra after <<< "$FLIGHT_AFTER"
                deps=(--dep-failure "${FLIGHT_DEP_FAILURE:-fail}")
                for dep in "${after[@]}"; do deps+=(--after "$dep"); done
            fi
        else
            stage=$(omni enqueue --backend uni-cpu --gpus 0 --cpus 2 --mem 12 --time 15m \
                --max-cost 0 --name "$prefix-stage" -- bash -c "$PRELUDE$body" _ "$slice" "$sha" "$rig" stage)
            printf '%s\t%s\t%s\n' "$rig" stage "$stage" | tee -a "$bundle/jobs.tsv"
            deps=(--after "${stage##* }")
            if [[ $rig == d3set_25_oct ]]; then methods=(proposed yang lee eone ptr hpn piano);
            else methods=(yang lee eone ptr hpn piano); fi
        fi
        for arm in "${methods[@]}"; do
            placement=()
            case "$arm" in
                proposed|piano) backend=uni-gpushort; gpus=1; duration=58m ;;
                ptr|hpn) backend=uni; gpus=1; duration=2h; placement=(--vram 64) ;;
                lee) backend=uni-cpu; gpus=0; duration=2h ;;
                stage|render-proposed|yang|eone|reexport) backend=uni-cpu; gpus=0; duration=25m ;;
                *) die "Unknown flight arm: $arm" ;;
            esac
            if (( ${#deps[@]} )); then
                if ! queued=$(omni submit --backend "$backend" --gpus "$gpus" --cpus 4 --mem 24 --time "$duration" \
                    "${placement[@]}" "${deps[@]}" --max-cost 0 --name "$prefix-$arm" -- \
                    bash -c "$PRELUDE$body" _ "$slice" "$sha" "$rig" "$arm"); then
                    printf '%s/%s submission failed: %s\n' "$rig" "$arm" "$queued" >&2
                    exit 1
                fi
            else
                queued=$(omni enqueue --backend "$backend" --gpus "$gpus" --cpus 4 --mem 24 --time "$duration" \
                    "${placement[@]}" --max-cost 0 --name "$prefix-$arm" -- \
                    bash -c "$PRELUDE$body" _ "$slice" "$sha" "$rig" "$arm")
            fi
            printf '%s\t%s\t%s\n' "$rig" "$arm" "${queued%%$'\n'*}" | tee -a "$bundle/jobs.tsv"
        done
    done
}

md2_common() {
    local base=1fa4290112aa212c204cff4ffb36aef26397c79ac7fb82ba1ea58cef8d681e07
    local arc=results/noise_generator_paper/code/$base.tar.gz
    local allowed=(stochastic stochastic_coherent yang2025_regimes yang2025_phase_regimes lee2026_gp_regimes
                   lee2026_gp_colored_regimes doerfler2026_eone_regimes)
    local backend=uni-cpu gpus=0 tree="" duration=90m methods m
    if [[ ${1:-} == archived-neural ]]; then
        shift
        allowed=(doerfler2026_ptr_regimes doerfler2026_hpn_regimes renault2023_piano_regimes)
        backend=isambard; gpus=1; duration=15m
        tree=$(.venv/bin/python -c 'import json,pathlib;print(next(p for p in pathlib.Path(json.load(open("results/noise_generator_paper/neural_extension/ptr_verified.json"))["result"]["manifest"]).parents if p.parent.name==".trees"))')
    fi
    methods=("${allowed[@]}")
    if (( $# )); then
        methods=("$@")
        for m in "${methods[@]}"; do
            if ! printf '%s\n' "${allowed[@]}" | grep -Fxq -- "$m"; then
                die "Unknown MD2 replay arm for this backend: $m"
            fi
        done
    fi
    pack supervisor_md2_common source scripts/stcmp_flight.py scripts/stcmp.sh "$arc" scripts/stcmp_score.py \
        results/noise_generator_paper/{regime_round7_analysis,neural_extension_evidence}.json
    local body='SOURCE=$1; hash=$2; base=$3; export MD2_ARCHIVED_TREE=$4; shift 4
J=${TMPDIR:-/tmp}/md2-common-$SLURM_JOB_ID
mkdir -p "$J"
overlay "$J" "supervisor_md2_common/$SOURCE" "$hash"
cd "$J"
arc=results/noise_generator_paper/code/$base.tar.gz
printf "%s  %s\n" "$base" "$arc" | sha256sum -c -; tar xzf "$arc"
export PYTHONPATH="$J/src:$J/scripts"
threads 1
do_one(){ set -e; python scripts/stcmp_flight.py md2-common "$1"; python "$WT/scripts/r2sync.py" push "results/supervisor_md2_common/$1.tsv"; }
export WT; export -f do_one
printf "%s\n" "$@" | xargs -P4 -n1 bash -ec '\''do_one "$1"'\'' _
'
    local q job
    q=$(omni enqueue --backend "$backend" --gpus "$gpus" --cpus 4 --mem 20 --time "$duration" --max-cost 0 \
        --name md2-common -- bash -c "$PRELUDE$body" _ "$slice" "$sha" "$base" "$tree" "${methods[@]}")
    echo "$q"
    job=${q##* }
    omnirun wait "$job" || { omnirun logs "$job"; exit 1; }
    for m in "${methods[@]}"; do r2 pull "supervisor_md2_common/$m.tsv"; done
}

analysis_bundle() {
    # Package only the released stationary analysis, not raw score/audit collections,
    # acoustic inputs, predictions, auxiliary atlas inputs, or checkpoint archives.
    cd "$(dirname "$0")/.."
    local C=results/$SGC
    local archive=$C/reproduction/stationary-comparison-analysis.tgz
    # Rebuild these views from the frozen inputs (the mixed input archives stay separate):
    # B=results/stationary_all/bank/catalog.json
    # H=$C/reproduction/archive-20261129
    # python scripts/stcmp_reduce.py reduce "$C" "$B" "$C/analysis" \
    #   --fit-index "$H/fit-index.tsv" "$C/reproduction/fit-index.tsv"
    # python scripts/stcmp_reduce.py figure "$C/analysis/analysis.json" "$C/analysis"
    # python scripts/stcmp_atlas.py baselines --campaign "$C" --fits "$C/atlas/fit-inputs" --require-complete
    # PYTHONPATH=src python scripts/stcmp_score.py spectrograms "$C/analysis/by_clip.tsv" "$B" \
    #   "$C/spectrograms/spectrograms.json" --reuse "$H/spectrograms.json" "$H/by_clip.tsv"
    # analysis.json records SHA-256 hashes of original score and audit inputs;
    # the atlas JSON records receipt and portable parameter-evidence hashes.
    # --reuse requires the reviewed parent raster digest and records it in the projection.
    local files=(
        scripts/stcmp.sh scripts/stcmp_{reduce,atlas,score}.py
        "$C"/analysis/{analysis.json,by_clip.tsv,by_drone.tsv,coverage.tsv,missing.tsv,paired.tsv,common_complete.tsv,heldout-fidelity-matrix.{pdf,png,svg}}
        "$C"/reproduction/fit-index.tsv
        "$C"/spectrograms/spectrograms.json
        "$C"/atlas/SHA256SUMS
    )
    (cd "$C/atlas" && sha256sum --check --quiet SHA256SUMS)
    local path
    while read -r _ path; do
        files+=("$C/atlas/$path")
    done < "$C/atlas/SHA256SUMS"
    stage=$(mktemp -d)
    trap 'rm -rf "$stage"' EXIT
    sha256sum "${files[@]}" > "$stage/SHA256SUMS"
    tar --mtime=@0 --owner=0 --group=0 --numeric-owner -cf - \
        "${files[@]}" -C "$stage" SHA256SUMS | gzip -n > "$stage/analysis.tgz"
    mv "$stage/analysis.tgz" "$archive"
    sha256sum "$archive"
}

usage() { sed -n '2,/^set -euo/{/^#/s/^# \{0,1\}//p}' "$0" >&2; exit 2; }

sub=${1:-}
(( $# )) && shift
case "$sub" in
    stationary-fit) stationary_fit "$@" ;;
    classic) classic "$@" ;;
    classic-verify) classic_verify "$@" ;;
    engine) engine "$@" ;;
    engine-worker) engine_worker "$@" ;;
    engine-bind) engine_bind "$@" ;;
    engine-audit) engine_audit "$@" ;;
    piano) piano "$@" ;;
    piano-job) piano_job "$@" ;;
    score) score "$@" ;;
    spectrograms) spectrograms "$@" ;;
    survey-census) survey_census "$@" ;;
    survey-scene) survey_scene "$@" ;;
    survey-speed) survey_speed "$@" ;;
    flight) flight "$@" ;;
    md2-common) md2_common "$@" ;;
    analysis-bundle) analysis_bundle "$@" ;;
    *) usage ;;
esac
