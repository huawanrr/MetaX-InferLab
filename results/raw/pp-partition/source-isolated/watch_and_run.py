import datetime, json, os, re, subprocess, sys, time
from pathlib import Path
root=Path(__file__).parent
previous=Path(sys.argv[1])/"results/36-24"
target=root/"results/30-30"
def utc(): return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")
def observe(stage, pid_file):
    result=subprocess.run(["mx-smi","--show-process"],capture_output=True,text=True,check=True,timeout=12)
    raw=result.stdout
    if not re.search(r"Attached GPUs\s+: 4\b",raw) or "End of Log" not in raw:
        raise ValueError("Unexpected mx-smi process table")
    matches=re.findall(r"^\|\s*(\d+)\s+(\d+)\s+(.+?)\s+(\d+)\s*\|",raw,re.M)
    expected=int(pid_file.read_text().strip()) if pid_file.is_file() else None
    rows=[]
    for gpu,pid,name,mib in matches:
        try: ses=os.getsid(int(pid))
        except ProcessLookupError: ses=None
        rows.append({"gpu":int(gpu),"mib":int(mib),"same_server_session":ses==expected and expected is not None,
                     "process_kind":"PP_worker" if name.startswith("VLLM::Worker_PP") else "other"})
    with (root/"gpu-occupancy.jsonl").open("a") as trace:
        trace.write(json.dumps({"utc":utc(),"stage":stage,"processes":rows})+"\n")
    return rows
def main():
    until=time.monotonic()+1200
    while time.monotonic()<until:
        rows=observe("36-24",previous/"server/server.pid")
        if any(not r["same_server_session"] or r["gpu"] not in (0,1) for r in rows):
            raise RuntimeError("Another GPU session is present; no replay started")
        if (previous/"completed.utc").exists() and not rows:
            time.sleep(2)
            if not observe("idle_gate", previous/"server/server.pid"):break
        time.sleep(10)
    else:raise TimeoutError("Previous PP arm did not release all GPUs")
    env=dict(os.environ,C500_PARTITIONS="30,30",C500_PARTITION_GPUS="0,1")
    with (root/"run.log").open("x") as log:
        runner=subprocess.Popen(["bash",str(root/"replay/benchmarks/serving/run_partition.sh"),str(root/"results")],
                                stdout=log,stderr=subprocess.STDOUT,env=env)
        while runner.poll() is None:
            observe("30-30-isolated",target/"server/server.pid")
            time.sleep(10)
        rc=runner.wait()
    observe("after_replay",target/"server/server.pid")
    return rc
try:
    code=main()
except BaseException as error:
    (root/"monitor-error.txt").write_text(type(error).__name__+": "+str(error))
    raise
else:
    (root/"status").write_text(str(code)+"\n")
    sys.exit(code)
