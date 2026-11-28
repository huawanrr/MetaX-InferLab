"""Build a configuration index directly from the archived vLLM command lines."""
import json
import shlex
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FLAGS = ("--tensor-parallel-size", "--pipeline-parallel-size", "--data-parallel-size",
         "--data-parallel-size-local", "--enable-expert-parallel", "--all2all-backend",
         "--dtype", "--max-model-len", "--max-num-seqs","--gpu-memory-utilization",
         "--attention-backend","--enforce-eager","--kv-transfer-config",
         "--enable-prefix-caching","--no-enable-prefix-caching","--max-num-batched-tokens",
         "--distributed-executor-backend", "--api-server-count", "--kv-cache-memory-bytes",
         "--kv-cache-dtype", "--profiler-config", "--block-size")
BOOL_FLAGS = {"--enable-expert-parallel","--enforce-eager","--enable-prefix-caching","--no-enable-prefix-caching"}


def parse(path):
    lines=path.read_text(encoding="utf-8").replace("\\\n", " ").splitlines()
    command=next((shlex.split(s)[1:] for s in lines if s.startswith("exec vllm serve ")),None)
    if not command: return None
    env=[shlex.split(s)[1] for s in lines if s.startswith("export CUDA_VISIBLE_DEVICES=")]
    params={}
    for key in FLAGS:
        if key in command:
            value=True if key in BOOL_FLAGS else command[command.index(key)+1]
            params[key.lstrip("-")] = json.loads(value) if key in {"--kv-transfer-config", "--profiler-config"} else value
    return {"command":path.relative_to(ROOT).as_posix(),"model":Path(command[2]).name,
            "devices":env[0].partition("=")[2].split(",") if env else None,"explicit_options":params}


def main():
    groups={"parallel":[],"pd":[]}
    for p in sorted((ROOT/"results/raw").glob("**/command.sh")):
        case=parse(p)
        if case:
            key="pd" if "kv-transfer-config" in case["explicit_options"] else "parallel"
            groups[key].append(case)
    for key,rows in groups.items():
        p=ROOT/"configs"/key/"observed.json"
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(rows,indent=2)+"\n",encoding="utf-8")
        print(key,len(rows))


if __name__=="__main__": main()
