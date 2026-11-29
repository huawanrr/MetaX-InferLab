#!/usr/bin/env bash
set -Eeuo pipefail

run=$1
gpus=$2
port=$3
model=$4
served_name=$5
tp=$6
shift 6

mkdir -p "$run"
mkdir "$run/.launch-lock" || { echo "This run already has a launcher: $run" >&2; exit 1; }
trap 'rmdir "$run/.launch-lock"' EXIT
[[ ! -e "$run/start.txt" ]] || { echo "Experiment already exists: $run" >&2; exit 1; }
python3 - "$port" <<'PY'
import socket
import sys

with socket.socket() as port:
    port.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    port.bind(("127.0.0.1", int(sys.argv[1])))
    port.listen(1)
PY

{
  date -Is
  hostname
  mx-smi
  mx-smi topo -m
  readlink -f /opt/maca
  python3 -c 'import importlib.metadata as m; print({x:m.version(x) for x in ["torch","transformers","vllm","vllm-metax","mooncake-transfer-engine","deep-ep"]})'
} >"$run/environment.txt"

args=(vllm serve "$model" --served-model-name "$served_name"
  --tensor-parallel-size "$tp" --dtype bfloat16
  --max-model-len "${C500_MAX_MODEL_LEN:-4096}" --max-num-seqs "${C500_MAX_NUM_SEQS:-4}"
  --gpu-memory-utilization "${C500_GPU_MEM_FRACTION:-0.85}"
  --host 127.0.0.1 --port "$port" "$@")
if [[ ${C500_ENABLE_MULTIMODAL:-0} != 1 ]]; then
  args+=(--language-model-only)
fi
{
  printf '#!/usr/bin/env bash\nset -e\nexport CUDA_VISIBLE_DEVICES=%q\n' "$gpus"
  python_paths=${C500_PYTHON_DEPS:-}
  if [[ -n ${C500_ATTENTION_OVERRIDE_DIR:-} ]]; then
    test -s "$C500_ATTENTION_OVERRIDE_DIR/triton_unified_attention.py"
    python_paths="$C500_ATTENTION_OVERRIDE_DIR${python_paths:+:$python_paths}"
  fi
  if [[ -n $python_paths ]]; then
    printf 'export PYTHONPATH=%q${PYTHONPATH:+:$PYTHONPATH}\n' "$python_paths"
  fi
  for name in VLLM_HOST_IP VLLM_MOONCAKE_BOOTSTRAP_PORT VLLM_NIXL_SIDE_CHANNEL_HOST VLLM_NIXL_SIDE_CHANNEL_PORT; do
    if [[ -v $name ]]; then
      printf 'export %s=%q\n' "$name" "${!name}"
    fi
  done
  if [[ -n ${MXSHMEM_LIB_PATH:-} ]]; then
    printf 'export MXSHMEM_LIB_PATH=%q\n' "$MXSHMEM_LIB_PATH"
    printf 'export LD_LIBRARY_PATH=%q${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}\n' "$MXSHMEM_LIB_PATH"
  fi
  printf 'exec '
  printf '%q ' "${args[@]}"
  printf '\n'
} >"$run/command.sh"
date -Is >"$run/start.txt"
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
pid=$(python3 "$here/vllm_process.py" launch "$run")
printf '%s server=%s port=%s\n' "$run" "$pid" "$port"
