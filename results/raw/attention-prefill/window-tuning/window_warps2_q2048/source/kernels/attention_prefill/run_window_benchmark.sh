#!/usr/bin/env bash
# Run with one physical C500 index and a fresh output path.
set -Eeuo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
[[ $# == 1 || $# == 2 ]] || { echo "Usage: CUDA_VISIBLE_DEVICES=0 bash $0 NEW_DIRECTORY [CANDIDATE]" >&2; exit 2; }
candidate_args=()
if [[ $# == 2 ]]; then
    case "$2" in
        window_warps8_q2048|window_warps2_q2048|window_stage1_q2048|window_stage2_q2048)
            candidate_args=(--candidate "$2") ;;
        *) echo "Unknown H256 window candidate: $2" >&2; exit 2 ;;
    esac
fi
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
[[ $CUDA_VISIBLE_DEVICES =~ ^[0-9]+$ ]] || { echo 'Select one physical GPU index' >&2; exit 2; }
export VLLM_KV_CACHE_LAYOUT=NHD PYTHONDONTWRITEBYTECODE=1
export MACA_PATH=${MACA_PATH:-/opt/maca}
export MACA_CLANG_PATH=${MACA_CLANG_PATH:-"$MACA_PATH/mxgpu_llvm/bin"}
export PATH="/opt/conda/bin:$MACA_CLANG_PATH:$MACA_PATH/bin:$MACA_PATH/ompi/bin:$MACA_PATH/ucx/bin:/opt/mxdriver/bin:$PATH"
export LD_LIBRARY_PATH="$MACA_PATH/lib:$MACA_PATH/ompi/lib:$MACA_PATH/ucx/lib:/opt/mxdriver/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="/opt/mxdriver/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
mkdir -- "$1"
run=$(cd "$1" && pwd)
mkdir -p "$run/steps" "$run/source"
date -u +%FT%TZ > "$run/start.utc"
{
    printf 'CUDA_VISIBLE_DEVICES=%q bash %q %q' "$CUDA_VISIBLE_DEVICES" "$here/run_window_benchmark.sh" "$run"
    if [[ $# == 2 ]]; then printf ' %q' "$2"; fi
    printf '\n'
} > "$run/command.sh"
for key in MACA_PATH MACA_CLANG_PATH PATH LD_LIBRARY_PATH LIBRARY_PATH CUDA_VISIBLE_DEVICES VLLM_KV_CACHE_LAYOUT TRITON_CACHE_DIR; do
    printf '%s=%q\n' "$key" "${!key-}" >> "$run/environment.txt"
done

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

gpu_idle() {
    local tag=$1
    mx-smi --show-process > "$run/$tag.processes.txt" || return $?
    mx-smi --show-memory > "$run/$tag.memory.txt" || return $?
    awk -v gpu="$CUDA_VISIBLE_DEVICES" '
        /Attached GPUs/ { attached=$NF }
        /no process found/ { empty=1 }
        /^\|[[:space:]]+[0-9]+[[:space:]]+[0-9]+[[:space:]]+/ {
            rows++; if ($2==gpu) { selected++; memory+=$(NF-1) }
        }
        END {
            if (attached<=gpu || (!rows && !empty)) { print "Unknown GPU process table"; exit 2 }
            printf "physical_gpu=%s process_count=%d process_vram_MiB=%d\n", gpu, selected, memory
            if (selected) { print "Selected GPU has active processes"; exit 1 }
        }' "$run/$tag.processes.txt"
}

finish() {
    local rc=$? release=0
    trap - EXIT
    set +e
    stage after gpu_idle after || release=$?
    printf '%s\n' "$release" > "$run/release.status"
    if (( rc == 0 && release != 0 )); then rc=$release; fi
    date -u +%FT%TZ > "$run/stopped.utc"
    printf '%s\n' "$rc" > "$run/status"
    exit "$rc"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
files=(kernels/attention_prefill/{run_window_benchmark.sh,window_prepare.py,window_benchmark.py,check_window.py,prepare.py,benchmark.py,fixtures.py,check_warps.py}
       scripts/c500_triton_attention/sitecustomize.py tests/kernels/paged_kv.py
       results/raw/attention-prefill/micro-blockm32-q2048/independent-cpu/{compare_wrappers.py,kv-blockm-independent.py})
(cd "$repo" && cp --parents "${files[@]}" "$run/source")
(cd "$run/source" && sha256sum "${files[@]}") > "$run/source.sha256"
git -C "$repo" rev-parse HEAD > "$run/checkout-head.txt" 2> "$run/checkout-head.stderr" || true
code="$run/source/kernels/attention_prefill"
stage prepare python -B -P "$code/window_prepare.py" --output "$run/modules" "${candidate_args[@]}"
stage cpu python -B -P "$code/check_window.py" --modules "$run/modules" --output "$run/cpu-launches.json" "${candidate_args[@]}"
stage before gpu_idle before
stage benchmark python -B -P "$code/window_benchmark.py" --modules "$run/modules" --output "$run/measurements" --warmup 3 --calls 3 --cpu-threads 8 "${candidate_args[@]}"
