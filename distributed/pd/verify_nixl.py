"""Exercise two NixlConnector instances and reconcile decode-side token and byte counters."""
import argparse
import json
import re
import time
import uuid
from pathlib import Path
from urllib.request import Request, urlopen


def completion(port, payload):
    req = Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    with urlopen(req,timeout=110) as response:
        data = json.load(response)
    return data, 1000*(time.perf_counter()-start)


def counters(port):
    with urlopen(f"http://127.0.0.1:{port}/metrics",timeout=8) as response:
        lines=response.read().decode().splitlines()
    return [s for s in lines if s.startswith(("vllm:nixl_", "vllm:prompt_tokens_by_source", "vllm:external_prefix_cache_hits"))
            and "_created" not in s and "_bucket" not in s]


def total(lines, name, label=""):
    return sum(float(s.split()[-1]) for s in lines if re.match(re.escape(name)+r"(?:\{| )",s) and label in s)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--prefill",type=int,default=18410)
    p.add_argument("--decode",type=int,default=18420)
    p.add_argument("--model",default="gemma-4-31B-it")
    args=p.parse_args()
    run=args.output
    run.mkdir(exist_ok=True,parents=True)
    prompt=("Keep this passage for context. The garden has six rows and each row has seven flowers. "*32
            +"What is six times seven? Reply with only the number.")
    payload={"model":args.model,"messages":[{"role":"user","content":prompt}],"temperature":0,
             "max_tokens":12,"chat_template_kwargs":{"enable_thinking":False}}
    ref,_=completion(args.decode,dict(payload,cache_salt=uuid.uuid4().hex))
    reference=ref["choices"][0]["message"]["content"].strip()
    if not re.fullmatch(r"42[.!]?",reference):
        raise RuntimeError("Reference returned "+repr(reference))
    for i in range(3):
        salt=uuid.uuid4().hex
        before=counters(args.decode)
        pre,t1=completion(args.prefill,dict(payload,max_tokens=1,cache_salt=salt,
                           kv_transfer_params={"do_remote_decode":True,"do_remote_prefill":False}))
        handoff=pre.get("kv_transfer_params") or {}
        if not handoff.get("do_remote_prefill") or not any(handoff.get("remote_block_ids") or []):
            raise RuntimeError(f"Missing block metadata: {sorted(handoff)}")
        dec,t2=completion(args.decode,dict(payload,cache_salt=salt,kv_transfer_params=handoff))
        answer=dec["choices"][0]["message"]["content"].strip()
        after=counters(args.decode)
        # Metrics exporters may publish the previous engine statistics interval.
        for _ in range(15):
            if total(after,"vllm:nixl_bytes_transferred_sum")>total(before,"vllm:nixl_bytes_transferred_sum"): break
            time.sleep(1); after=counters(args.decode)
        metrics={}
        for name, key, label in [
              ("transfer_bytes","vllm:nixl_bytes_transferred_sum",""),("transfer_events","vllm:nixl_bytes_transferred_count",""),
              ("transfer_seconds","vllm:nixl_xfer_time_seconds_sum",""),("external_tokens","vllm:prompt_tokens_by_source_total",'source="external_kv_transfer"'),
              ("locally_computed_tokens","vllm:prompt_tokens_by_source_total",'source="local_compute"'),
              ("failed_transfers","vllm:nixl_num_failed_transfers_total","")]:
            metrics[name]=total(after,key,label)-total(before,key,label)
        record={"round":i+1,"reference":reference,"answer":answer,"usage":dec["usage"],
                "prefill_http_ms":t1,"decode_http_ms":t2,"block_ids":handoff["remote_block_ids"],
                "remote_num_tokens":handoff.get("remote_num_tokens"),"counter_deltas":metrics}
        (run/f"round-{i+1}.json").write_text(json.dumps(record,indent=2)+"\n")
        for tag,lines in [("before",before),("after",after)]:
            (run/f"round-{i+1}.{tag}.prom").write_text("\n".join(lines)+"\n")
        if (answer!=reference or metrics["failed_transfers"] or metrics["transfer_bytes"]<=0
                or metrics["transfer_events"]<=0 or metrics["external_tokens"]<=dec["usage"]["prompt_tokens"]//2
                or metrics["locally_computed_tokens"]>=dec["usage"]["prompt_tokens"]//2):
            raise RuntimeError(f"Round {i+1} failed validation: {record}")
        print(i+1,answer,metrics,flush=True)

    # Exercise a producer handoff whose client goes away before contacting decode.
    # The default connector lease is 30 s. A short local request also wakes an idle scheduler.
    key = "vllm:nixl_num_kv_expired_reqs_total"
    before_expiry = total(counters(args.prefill), key)
    unused, _ = completion(args.prefill, dict(payload, max_tokens=1, cache_salt=uuid.uuid4().hex,
                               kv_transfer_params={"do_remote_decode":True, "do_remote_prefill":False}))
    if not any((unused.get("kv_transfer_params") or {}).get("remote_block_ids") or []):
        raise RuntimeError("Producer did not reserve KV for the abandoned request")
    start = time.monotonic()
    expired = 0
    while time.monotonic()-start < 55 and expired <= 0:
        time.sleep(3)
        completion(args.prefill, dict(payload, messages=[{"role":"user","content":"Reply OK."}], max_tokens=1))
        expired = total(counters(args.prefill), key)-before_expiry
    (run/"lease.json").write_text(json.dumps({"producer_expired_counter_delta":expired,
        "poll_window_seconds":time.monotonic()-start, "observed":expired>0}, indent=2)+"\n")
    if expired<=0:
        raise RuntimeError("Transfers passed, but producer lease expiry was not observed in the measurement window")


if __name__=="__main__":
    main()
