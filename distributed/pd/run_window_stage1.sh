#!/usr/bin/env bash
set -Eeuo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
scripts="$repo/scripts"
compatible="$scripts/c500_triton_attention"
run=${1:?provide a new run directory}
arm=${2:?expected diagnostic, baseline, or stage1}
[[ $arm == diagnostic || $arm == baseline || $arm == stage1 ]]
client=window_stage1_service.py
case ${5:-1} in
  1) ;;
  4) [[ $arm != diagnostic ]]; client=window_stage1_c4.py ;;
  *) echo 'Expected client concurrency 1 or 4' >&2; exit 2 ;;
esac
mkdir "$run"
run=$(cd "$run" && pwd)
export MACA_PATH=${MACA_PATH:-/opt/maca}
export MACA_CLANG_PATH=${MACA_CLANG_PATH:-"$MACA_PATH/mxgpu_llvm/bin"}
export PATH="/opt/conda/bin:$MACA_CLANG_PATH:$MACA_PATH/ompi/bin:$MACA_PATH/ucx/bin:/opt/mxdriver/bin:$PATH"
export LD_LIBRARY_PATH="$MACA_PATH/lib:$MACA_PATH/ompi/lib:$MACA_PATH/ucx/lib:/opt/mxdriver/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="/opt/mxdriver/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export C500_PYTHON_DEPS="$here:$repo/kernels/attention_prefill"
export C500_ATTENTION_OVERRIDE_DIR="$run/compatibility"
export INFERLAB_PD_RUN="$run" INFERLAB_MOONCAKE_EVENTS="$run/connector-events"
export VLLM_SERVER_DEV_MODE=1 TRITON_CACHE_DIR="$run/triton-cache"
export C500_MAX_MODEL_LEN=33280 C500_MAX_NUM_SEQS=4 C500_GPU_MEM_FRACTION=0.85
model=${C500_PD_MODEL:-/data/models/gemma-4-31B-it}
port_set=(8010 8020 8030 8998)
memory=()
quality=()
if [[ $arm != diagnostic ]]; then
  samples=${4:?provide the frozen WikiText samples JSON as argument four}
  [[ -s $samples ]]
  quality=(--natural-samples "$samples")
  memory=(--kv-cache-memory-bytes 24696061952)
fi

finish() {
  status=$?
  trap - EXIT
  set +e
  cleanup=0
  /usr/bin/python3 "$here/window_stage1_stop.py" "$run" "$scripts" "${port_set[@]}" || cleanup=$?
  mx-smi --show-memory --show-process > "$run/released-gpu.txt" 2>&1
  date -u +%FT%TZ > "$run/completed.utc"
  printf '%s\n' "$cleanup" > "$run/cleanup.status"
  (( status != 0 || cleanup == 0 )) || status=$cleanup
  printf '%s\n' "$status" > "$run/run.status"
  exit "$status"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

date -u +%FT%TZ > "$run/started.utc"
mkdir "$C500_ATTENTION_OVERRIDE_DIR" "$INFERLAB_MOONCAKE_EVENTS" "$TRITON_CACHE_DIR"
cp "$compatible/prepare.py" "$compatible/sitecustomize.py" "$C500_ATTENTION_OVERRIDE_DIR/"
python3 -P "$C500_ATTENTION_OVERRIDE_DIR/prepare.py" > "$run/attention-prepare.log"
module=triton_unified_attention.py
control=$(sha256sum "$C500_ATTENTION_OVERRIDE_DIR/$module" | cut -d' ' -f1)
[[ $control == 940912ee3e65cdd6efd72b327e8be7ffc397eb6bf0db3e8bb78d82d8703d0fb6 ]]
export C500_PD_PREFILL_ATTENTION_OVERRIDE_DIR="$C500_ATTENTION_OVERRIDE_DIR"
if [[ $arm == stage1 ]]; then
  export C500_PD_PREFILL_ATTENTION_OVERRIDE_DIR="$run/producer-stage1"
  python3 "$here/window_stage1_prepare.py" "$C500_ATTENTION_OVERRIDE_DIR" "$C500_PD_PREFILL_ATTENTION_OVERRIDE_DIR"
fi
producer=$(sha256sum "$C500_PD_PREFILL_ATTENTION_OVERRIDE_DIR/$module" | cut -d' ' -f1)
printf '{"kv_producer":"%s","kv_consumer":"%s"}\n' "$producer" "$control" > "$run/overlays.json"
export C500_PD_PROXY_PATH="$run/mooncake_connector_proxy.py"
proxy_source=${3:-"$scripts/mooncake_connector_proxy.py"}
if [[ -f $proxy_source ]]; then cp "$proxy_source" "$C500_PD_PROXY_PATH"; fi
bash "$scripts/start_pd.sh" "$run" "$model" "${model##*/}" --enforce-eager \
  --attention-backend TRITON_ATTN --max-num-batched-tokens 2048 --enable-chunked-prefill \
  --enable-prefix-caching --worker-cls window_stage1_worker.WindowStage1Worker "${memory[@]}"
date -u +%FT%TZ > "$run/ready.utc"
mx-smi --show-memory --show-process > "$run/ready-gpu.txt"
python3 "$here/$client" "$run" "$arm" --model "${model##*/}" "${quality[@]}"
