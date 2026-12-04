#!/usr/bin/env bash
# Native TF (Piano) and project Torch (EONE) both train mono sources; report in project Python.
set -euo pipefail
mode=${1:?smoke or fit}; arm=${2:?eone or piano}; project_py=$(command -v python)
case $mode in smoke|fit) ;; *) exit 2 ;; esac
case $arm in piano|eone) ;; *) exit 2 ;; esac
export PYTHONPATH="$PWD/src:$PWD/scripts" OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
scratch=${CROSSFLIGHT_SCRATCH:-${SCRATCH:-$HOME/.cache}/hns-crossflight}
data=$scratch/inputs-$(sha256sum scripts/crossflight_data.py | cut -c1-16)
mkdir -p "$data"
for rig in md2 november d3set; do
  (flock -x 9; if [[ ! -f $data/$rig/manifest.json ]]; then "$project_py" scripts/crossflight_data.py --rig "$rig" --out "$data"; fi) 9>"$data/$rig.lock"
done
data=$(realpath "$data"); root=$(pwd -P); native=("$project_py")
if [[ $arm == piano ]]; then
  export HNS_PIANO_UPSTREAM=$root/native/ddsp-piano
  if [[ $(uname -m) == aarch64 ]]; then
    # Reuse TF2.14, its matching cuDNN, and DDSP3.7 from the verified r8 job.
    rt=$(realpath "${SCRATCH:?}/omnirun/projects/harmonic-noise-suppression/.trees/d9b898dfa4b2/results/noise_generator_paper/execution_source/2bef8503038191a350b74075ae21059980bf025c025e1a99c55c3955d701519b/genpaper-r8-piano-legacy-eb008e/native-runtime")
    test -f "$rt/tensorflow-23.12.sif"
    native=(apptainer exec --cleanenv --nv --bind "$rt:$rt,$root:$root,$data:$data" --pwd "$root" --env "HNS_PIANO_UPSTREAM=$HNS_PIANO_UPSTREAM" --env "PYTHONPATH=$root/src:$root/scripts" --env "PYTHONNOUSERSITE=1" --env "TF_FORCE_GPU_ALLOW_GROWTH=true" --env "TF_NUM_INTRAOP_THREADS=4" --env "TF_NUM_INTEROP_THREADS=2" --env "CROSSFLIGHT_REVISION=$CROSSFLIGHT_REVISION" "$rt/tensorflow-23.12.sif" "$rt/piano-venv/bin/python")
  else
    rt=/gpfs/scratch/acw592/hns-stationary-comparison/runtime/piano-tf214-x86
    test -f "$rt/READY"
    if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
    module load cuda/11.8.0-gcc-12.2.0 cudnn/8.9.7.29-11-cuda-11.8.0-gcc-12.2.0
    cuda_root=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
    test -r "$cuda_root/nvvm/libdevice/libdevice.10.bc"
    export XLA_FLAGS="--xla_gpu_cuda_data_dir=$cuda_root" TF_FORCE_GPU_ALLOW_GROWTH=true TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=2 PYTHONNOUSERSITE=1
    native=("$rt/venv/bin/python")
  fi
fi
out=results/crossflight-joint-code-no-response/$mode/$arm
args=(scripts/joint_code_fit.py fit --arm "$arm" --data "$data" --out "$out")
if [[ $mode == smoke ]]; then
  "${native[@]}" -u "${args[@]}" --smoke
else
  "${native[@]}" -u "${args[@]}" | "$project_py" -u scripts/joint_code_fit.py log --out "$out"
fi
"$project_py" scripts/r2sync.py push "$out"
