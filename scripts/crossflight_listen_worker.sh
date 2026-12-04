#!/usr/bin/env bash
# Run under omnirun. Only generated audio and non-PCM receipts leave scratch.
set -euo pipefail
runner=$(realpath "$(dirname "$0")/crossflight_listen_media.py")
method=${1:?method}; tag=${2:?output tag}; project_py=$(command -v python)
base=$(pwd -P); job=$(mktemp -d); inputs=$job/inputs; root=$job/source
mkdir -p "$root"
trap 'rm -rf -- "$job"' EXIT
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
out=$job/results/$tag/$method
u=crossflight-unified-128; joint=crossflight-joint-code-no-response; enc=crossflight-eone-shared-z32; yang=crossflight-yang-64s
rigs=(md2 november d3set); device=cuda; extra=()
case $method in
  proposed) hash=dc990e597746bf1466e4d77e58a2233be63e739b1347f631c9584b9b23e87641; group=$u; bundle=source.tgz ;;
  gp|yang) hash=d455bfd0c8756fc856b0383bcc68e23ad4c9114446c6771e3ab8a54ea4b1f2a2; group=$u; bundle=source.tgz ;;
  eone_joint) hash=78dc47f5c982341ce7ce50fea1e30a776456180d1638ffe7bba29ae18d512fcf; group=$joint; bundle=bundle.tgz ;;
  piano_joint) hash=7e730de641072da9936a72fa1ceacb37b93fcdebaf9691896aea709cd82654f4; group=$joint; bundle=bundle.tgz ;;
  eone_encoder_response) hash=dda3ac59bec3e875b18a0b4b3a5fe70b8f62443109f374c1b2818fbd84cbea54; group=$enc; bundle=source.tgz ;;
  eone_encoder_no_response)
    hash=${3:?SHA of the no-response source archive}; group=crossflight-eone-shared-z32-no-response
    bundle=${4:?filename of the no-response source archive}; extra+=(--encoder-run "$group/fit") ;;
  *) echo "Unknown method: $method" >&2; exit 2 ;;
esac
transfer() { "$project_py" "$base/scripts/r2sync.py" "$@"; }
pull() { transfer --results-root "$inputs" pull "$@"; }
extract() {
  pull "$1"
  printf '%s  %s\n' "$2" "$inputs/$1" | sha256sum -c -
  tar -xzf "$inputs/$1" -C "$root"
}
extract "$group/source-$hash/$bundle" "$hash"
case $method in
  proposed|gp)
    for rig in "${rigs[@]}"; do
      run=$u/$rig/$method
      pull --weights "$run/config.json" "$run/result.json" "$run/checkpoints/best.ckpt"
    done ;;
  yang)
    overlay=759c5a6933470573658c2831a3eb9b966a9a7bb580f4255d925aa45aa79c2f6a
    extract "$yang/source-$overlay/runner.tgz" "$overlay"
    for rig in "${rigs[@]}"; do pull "$yang/$rig/fit.json" "$yang/$rig/result.json"; done
    extra+=(--overlay-sha "$overlay"); device=cpu ;;
  eone_joint|piano_joint)
    arm=${method%_joint}; run=$group/fit/$arm
    pull --weights "$run/config.json" "$run/history.jsonl" "$run/result.json" "$group/$arm/checkpoints/best.ckpt" ;;
  eone_encoder_*) pull --weights "$group/fit/config.json" "$group/fit/result.json" "$group/checkpoints/shared.ckpt" ;;
esac
cd "$root"
export PYTHONPATH="$root/src:$root/scripts" CROSSFLIGHT_REVISION=$hash
scratch=${CROSSFLIGHT_SCRATCH:-${SCRATCH:-$HOME/.cache}/hns-crossflight}
data=$scratch/inputs-$(sha256sum scripts/crossflight_data.py | cut -c1-16)
# Use training's existing local dataset archive. Never restage or open test.
for rig in "${rigs[@]}"; do test -f "$data/$rig/arrays.json"; done
data=$(realpath "$data"); native=("$project_py")
if [[ $method == piano_joint ]]; then
  # Match scripts/joint_code_worker.sh on the original aarch64 backend.
  test "$(uname -m)" = aarch64
  export HNS_PIANO_UPSTREAM=$root/native/ddsp-piano
  rt=$(realpath "${SCRATCH:?}/omnirun/projects/harmonic-noise-suppression/.trees/d9b898dfa4b2/results/noise_generator_paper/execution_source/2bef8503038191a350b74075ae21059980bf025c025e1a99c55c3955d701519b/genpaper-r8-piano-legacy-eb008e/native-runtime")
  test -f "$rt/tensorflow-23.12.sif"
  native=(apptainer exec --cleanenv --nv --bind "$rt:$rt,$job:$job,$data:$data,$runner:$runner" --pwd "$root" --env "HNS_PIANO_UPSTREAM=$HNS_PIANO_UPSTREAM" --env "PYTHONPATH=$PYTHONPATH" --env "PYTHONNOUSERSITE=1" --env "TF_FORCE_GPU_ALLOW_GROWTH=true" --env "TF_NUM_INTRAOP_THREADS=4" --env "TF_NUM_INTEROP_THREADS=2" --env "CROSSFLIGHT_REVISION=$CROSSFLIGHT_REVISION" "$rt/tensorflow-23.12.sif" "$rt/piano-venv/bin/python")
fi
"${native[@]}" -u "$runner" render "$method" --data "$data" --inputs "$inputs" --out "$out" \
  --source-sha "$hash" --work "$job/work" --device "$device" "${extra[@]}"
transfer --results-root "$job/results" push "$out"
