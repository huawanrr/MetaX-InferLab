#!/usr/bin/env bash
# Run from any directory after the profile has confirmed the global kernel page size.
set -Eeuo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
run=${1:?Usage: run_benchmark.sh NEW_DIRECTORY GLOBAL_KERNEL_BLOCK [tile32|blockm32|blockm32_q2048|pvacc_q2048|warps8_q2048] [smoke|smoke-long]}
block=${2:?Provide the global kernel page length observed by the real worker}
candidate=${3:-tile32}
suite=${4:-smoke-long}
[[ $# -le 4 && ( $block == 16 || $block == 32 ) && ( $suite == smoke || $suite == smoke-long ) ]] || exit 2
[[ $candidate == tile32 || $candidate == blockm32 || $candidate == blockm32_q2048 || $candidate == pvacc_q2048 || $candidate == warps8_q2048 ]] || exit 2
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
[[ $CUDA_VISIBLE_DEVICES =~ ^[0-9]+$ ]] || { echo 'Select one physical GPU index' >&2; exit 2; }
# The observed TP4 cache has slot and singleton KV-head strides both 1024.
# Standalone workers have no vLLM config from which to infer this layout.
export VLLM_KV_CACHE_LAYOUT=NHD
export MACA_PATH=${MACA_PATH:-/opt/maca}
export MACA_CLANG_PATH=${MACA_CLANG_PATH:-"$MACA_PATH/mxgpu_llvm/bin"}
export PATH="/opt/conda/bin:$MACA_CLANG_PATH:$MACA_PATH/bin:$MACA_PATH/ompi/bin:$MACA_PATH/ucx/bin:/opt/mxdriver/bin:$PATH"
export LD_LIBRARY_PATH="$MACA_PATH/lib:$MACA_PATH/ompi/lib:$MACA_PATH/ucx/lib:/opt/mxdriver/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="/opt/mxdriver/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
mkdir "$run"
run=$(cd "$run" && pwd)
mkdir "$run/steps" "$run/source"
date -u +%FT%TZ > "$run/start.utc"
trap 'status=$?; printf "%s\n" "$status" > "$run/status"; date -u +%FT%TZ > "$run/stopped.utc"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf 'CUDA_VISIBLE_DEVICES=%q bash %q %q %q %q %q\n' "$CUDA_VISIBLE_DEVICES" "$here/run_benchmark.sh" "$run" "$block" "$candidate" "$suite" > "$run/command.sh"
for key in MACA_PATH MACA_CLANG_PATH PATH LD_LIBRARY_PATH LIBRARY_PATH CUDA_VISIBLE_DEVICES VLLM_KV_CACHE_LAYOUT; do
    printf '%s=%q\n' "$key" "${!key}" >> "$run/environment.txt"
done
files=(kernels/attention_prefill/{run_benchmark.sh,prepare.py,check_cpu.py,benchmark.py,fixtures.py,profile_report.py}
       scripts/c500_triton_attention/sitecustomize.py tests/kernels/paged_kv.py tools/trace_analyzer/moe.py)
if [[ $candidate == pvacc_q2048 ]]; then
    files+=(kernels/attention_prefill/pv_cancellation.py
            results/raw/attention-prefill/pv-acc-analysis/check_proposal.py
            results/raw/attention-prefill/micro-blockm32-q2048/independent-cpu/{compare_wrappers.py,kv-blockm-independent.py})
fi
if [[ $candidate == warps8_q2048 ]]; then
    files+=(kernels/attention_prefill/check_warps.py
            results/raw/attention-prefill/micro-blockm32-q2048/independent-cpu/{compare_wrappers.py,kv-blockm-independent.py})
fi
(cd "$repo" && cp --parents "${files[@]}" "$run/source")
(cd "$run/source" && sha256sum "${files[@]}") > "$run/source.sha256"
code="$run/source/kernels/attention_prefill"

stage() {
    local label=$1 rc=0
    shift
    local log="$run/steps/$label"
    printf '%q ' "$@" > "$log.command"
    printf '\n' >> "$log.command"
    date -u +%FT%TZ > "$log.start.utc"
    { time "$@" > "$log.stdout" 2> "$log.stderr"; } 2> "$log.time" || rc=$?
    date -u +%FT%TZ > "$log.end.utc"
    printf '%s\n' "$rc" > "$log.status"
    printf '%s exit=%s\n' "$label" "$rc"
    return "$rc"
}

gpu_snapshot() {
    local mode=$1
    mx-smi --show-process | awk -v gpu="$CUDA_VISIBLE_DEVICES" -v mode="$mode" '
      /Attached GPUs/ { attached=$NF }
      /no process found/ { empty=1 }
      /^\|[[:space:]]+[0-9]+[[:space:]]+[0-9]+[[:space:]]+/ {
        rows++; if ($2==gpu) { used++; memory+=$(NF-1) }
      }
      END {
        if (attached<=gpu || (!rows && !empty)) { print "Unknown GPU process table" > "/dev/stderr"; exit 2 }
        printf "physical_gpu=%s process_count=%d process_vram_MiB=%d\n", gpu, used, memory
        if (mode=="before" && used) { print "Selected GPU is already in use" > "/dev/stderr"; exit 1 }
      }' || return $?
    mx-smi --show-memory | awk -v gpu="$CUDA_VISIBLE_DEVICES" '
      /^GPU#[0-9]+/ { active=($1=="GPU#" gpu) }
      active && /^[[:space:]]*vram (total|used)[[:space:]]*:/ { print; seen++ }
      END { if (seen!=2) { print "Unknown GPU memory table" > "/dev/stderr"; exit 2 } }'
}

stage prepare python -P "$code/prepare.py" --output "$run/modules" --candidate "$candidate"
stage check-cpu python -P "$code/check_cpu.py" --modules "$run/modules" --candidate "$candidate"
stage before gpu_snapshot before
common=(python -P "$code/benchmark.py" --modules "$run/modules" --global-kernel-block "$block" --candidate "$candidate")
status=0
stage smoke "${common[@]}" --suite smoke --output "$run/smoke" || status=$?
if (( status == 0 )) && [[ $suite == smoke-long ]]; then
    stage before-long gpu_snapshot before || status=$?
    if (( status == 0 )); then
        stage long "${common[@]}" --suite long --output "$run/long" || status=$?
    fi
fi
stage after gpu_snapshot after || { if (( status == 0 )); then status=1; fi; }
exit "$status"
