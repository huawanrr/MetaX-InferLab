"""Independently reconstruct compiled service A/B results from request, SSE and metrics originals."""
import argparse
from datetime import datetime
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import random
from statistics import median
import struct
import unicodedata


def obj(path):
    return json.loads(path.read_bytes())


def numbers(path):
    raw = gzip.decompress(path.read_bytes()).decode()
    matches = re.findall(r'^vllm:prompt_tokens_by_source_total\{([^\n}]+)\}\s+([\d.eE+-]+)$', raw, re.M)
    totals = {}
    for labels, count in matches:
        source = re.search(r'\bsource="([^"]+)"', labels)[1]
        value = float(count)
        assert value.is_integer()
        totals[source] = totals.get(source, 0) + int(value)
    assert set(totals) == {'local_compute','local_cache_hit','external_kv_transfer'}
    assert any(line.startswith('vllm:cache_config_info{') and 'enable_prefix_caching="True"' in line
               for line in raw.splitlines())
    return totals


def ids_hash(values):
    return hashlib.sha256(struct.pack("<%sI" % len(values), *values)).hexdigest()


def stream(path):
    n, repeat = map(int, re.fullmatch(r"i(\d+)-r(\d+)", path.name).groups())
    record = obj(path/"result.json")
    request = json.loads(gzip.decompress((path/"request.json.gz").read_bytes()))
    after, before = (numbers(path/f"{kind}.prom.gz") for kind in ("after","before"))
    delta = {k:after[k]-before[k] for k in before}
    assert delta == record["prompt_source_deltas"] == {"local_compute":n,"local_cache_hit":0,"external_kv_transfer":0}
    lines = gzip.decompress((path/"response.sse.gz").read_bytes()).splitlines(keepends=True)
    timestamps = obj(path/"line-arrivals-ms.json")
    assert len(lines) == len(timestamps) and timestamps == sorted(timestamps)
    tokens, arrivals, chunks, text, ids = [], [], [], [], set()
    done, finish, usage, echo = None, None, {}, None
    for line, ms in zip(lines, timestamps, strict=True):
        if not line.startswith(b"data:"):
            continue
        content = line.removeprefix(b"data:").strip()
        if content == b"[DONE]":
            assert done is None
            done = ms
            continue
        event = json.loads(content)
        assert done is None and "error" not in event
        ids.add(event["id"])
        if event.get("usage") is not None:
            usage = event["usage"]
        for choice in event["choices"]:
            assert choice["index"] == 0
            if choice.get("prompt_token_ids") is not None:
                assert choice["prompt_token_ids"] == request["prompt"]
                echo = True
            packet = choice.get("token_ids") or []
            if packet:
                tokens.extend(packet)
                chunks.append(len(packet))
                arrivals.append(ms)
            text.append(choice["text"])
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
    assert done is not None and len(ids)==1 and finish == "length" and not record["errors"]
    assert usage["prompt_tokens"]==len(request["prompt"])==n and usage["completion_tokens"]==len(tokens)==128
    assert not (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    assert ids_hash(request["prompt"])==record["prompt_ids_sha256"]
    assert tokens==record["token_ids"] and "".join(text)==record["text"] and ids_hash(tokens)==record["output_ids_sha256"]
    assert record["usage"]==usage and record["done"] and record["response_id"]==next(iter(ids))
    assert record["token_chunks_ms_and_count"]==[[ms,sz] for ms,sz in zip(arrivals,chunks,strict=True)]
    assert bool(echo)==record["prompt_echo_seen"] and record["finish_reason"]==finish
    assert record["phase"]==("warmup" if repeat==0 else "measured") and record["repeat"]==repeat
    tpot=(arrivals[-1]-arrivals[0])/127 if max(chunks)==1 else None
    assert record["ttft_ms"]==arrivals[0] and record["tpot_ms"]==tpot and record["wall_ms"]>=done
    wall=record["wall_ms"]
    assert math.isclose(128000/wall,record["output_tokens_per_s"])
    return {"input_sha256":ids_hash(request["prompt"]),"output_sha256":ids_hash(tokens),"response_text_sha256":hashlib.sha256("".join(text).encode()).hexdigest(),"id":next(iter(ids)),
            "prompt_echo_present":bool(echo),"token_chunks":len(chunks),"max_tokens_in_chunk":max(chunks),
            "ttft_ms":arrivals[0],"tpot_ms":tpot,"done_arrival_ms":done,"wall_ms":wall,
            "wall_minus_done_ms":wall-done,"output_tokens_s":128000/wall,"source_delta":delta}, request, tokens


def quality(root, arms):
    folders=[root/a/"quality" for a in arms]
    ids=obj(folders[0]/"manifest.json")["case_ids"]
    assert ids==obj(folders[1]/"manifest.json")["case_ids"]
    grades=[0,0]
    losses=[[],[]]
    teacher_score_pairs=[]
    exact=0
    rows=[]
    def norm(t):
        return [" ".join(x.casefold().split()) for x in unicodedata.normalize("NFKC",t).strip().removesuffix(".").split(",")]
    for key in ids:
        a,b=[obj(d/f"{key}.json") for d in folders]
        for k in ["id","prompt","prompt_ids","answer","target_ids"]:assert a[k]==b[k]
        counts=[int(norm(r["text"])==norm(r["answer"])) for r in (a,b)]
        grades=[x+y for x,y in zip(grades,counts,strict=True)]
        same=a["generated_ids"]==b["generated_ids"]
        exact+=same
        if all(r["teacher"]["available"] for r in (a,b)):
            teacher_score_pairs.extend(zip(a['teacher']['target_logprobs'],b['teacher']['target_logprobs'],strict=True))
            for r,dst in zip((a,b),losses,strict=True):
                scores=r["teacher"]["target_logprobs"]
                assert len(scores)==len(r["target_ids"]) and r["teacher"]["answer_start_index"]==len(r["prompt_ids"])
                dst.extend(-x for x in scores)
        rows.append({"case":key,"prompt_token_count":len(a["prompt_ids"]),"reference_token_count":len(a["target_ids"]),
                     "correct":counts,"generated_ids_equal":same,"finish":[r["finish_reason"] for r in (a,b)]})
    nll=[math.fsum(v)/len(v) if v else None for v in losses]
    summary=obj(root/"quality-compare.json")
    assert len(ids)==8 and grades==summary["normalized_correct"] and exact==summary["identical_output_cases"]
    assert len(losses[0])==len(losses[1])==summary["paired_teacher_target_tokens"]
    assert all((x is None and y is None) or math.isclose(x,y,abs_tol=1e-12) for x,y in zip(nll,summary["paired_teacher_nll_per_target_token"],strict=True))
    return {"normalized_correct":grades,"exact_output_id_pairs":exact,"cases":rows,
            "paired_reference_tokens":len(losses[0]),"reference_nll_nats_per_token":nll,
            "identical_reference_logprob_positions":sum(a==b for a,b in teacher_score_pairs)}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("output",type=Path)
    args=ap.parse_args();root=args.root
    manifest=obj(root/"modules/manifest.json")
    provided=obj(root/"performance-compare.json")
    arms=["baseline",(root/"candidate.txt").read_text().strip()]
    assert (root/"status").read_text().strip()=="0" and (root/"execution-mode.txt").read_text().strip()=="compiled"
    runtime=obj(root/"runtime-pair.json")
    runs={}
    for arm in arms:
        d=root/arm
        release=obj(d/"release.json")
        assert release["ok"] and release["released"] and release["samples"][-1]["no_gpu_processes"] and release["samples"][-1]["port_available"]
        workers=[obj(s) for s in sorted((d/"provenance").glob("rank-*.json"))]
        assert {j["rank"] for j in workers}==set(range(4)) and len({j["pid"] for j in workers})==4
        assert all(j["source_sha256"]==manifest["modules"][arm] and len(j["layers"])==60 for j in workers)
        assert hashlib.sha256((root/"modules"/arm/"triton_unified_attention.py").read_bytes()).hexdigest()==manifest["modules"][arm]
        logs={n:(d/"server"/n).read_text(encoding="utf-8",errors="replace").splitlines() for n in ("stdout.log","stderr.log")}
        config=[(name,i+1) for name,lines in logs.items() for i,line in enumerate(lines) if "Initializing a V1 LLM engine" in line and "VLLM_COMPILE" in line and "FULL_AND_PIECEWISE" in line]
        capture=[{"source":name,"line":i+1,"text":line[:400]} for name,lines in logs.items() for i,line in enumerate(lines) if "graph capturing finished" in line.lower()]
        pool=[line for lines in logs.values() for line in lines if 'CUDA graph pool memory:' in line]
        assert len(config)==1 and capture and len(pool)==4
        modes=("mixed prefill-decode, PIECEWISE","decode, FULL")
        graph_completions={m: next(line for line in logs["stderr.log"] if m in line and "3/3" in line) for m in modes}
        assert {re.search(r"Worker_TP(\d+)", line)[1] for line in pool}=={"0","1","2","3"}
        expected_env={"VLLM_SERVER_DEV_MODE":"1","PYTHONFAULTHANDLER":"1"}
        assert all(w["runtime_environment"]==expected_env for w in workers)
        assert runtime[arm]["runtime_environment"]==[expected_env]*4
        runs[arm]={"worker_runtime_environment":expected_env,"graph_capture_completions":graph_completions,"worker_pids":[w["pid"] for w in workers],"module_sha256":manifest["modules"][arm],"graph_config_lines":config,
                   "capture_finished_lines":capture,"actual_graph_pool_lines":pool,"release_ok":True}
    assert runtime[arms[0]]["argv"]==runtime[arms[1]]["argv"]
    assert runtime[arms[0]]["backend_source"]==runtime[arms[1]]["backend_source"]
    assert runtime[arms[0]]["device_selection"]==runtime[arms[1]]["device_selection"]
    order=(root/"arm-order.txt").read_text().splitlines()
    assert order==["warps8_q2048","baseline"]
    assert datetime.fromisoformat((root/order[0]/"stopped.utc").read_text().strip())<=datetime.fromisoformat((root/order[1]/"start.utc").read_text().strip())
    assert manifest["baseline_variant"]=="blockm32_q2048" and manifest["modules"]["baseline"]=="5890064c5a1c425598c9ff813cb18cc5a5d17579bb27e87076cc5c4fcc6070cf"
    assert manifest["modules"]["warps8_q2048"]=="d3e60b5b8fdf9002e5ed6f9cdf08950b5253c5a0ae5083f7174af5a8a2e2063b"
    for arm in arms:
        obs=obj(root/arm/"observer-before-performance.json")["results"]
        assert {r["rank"] for r in obs}==set(range(4)) and all(not r["active"] for r in obs)
        assert {r["pid"] for r in obs}==set(runs[arm]["worker_pids"])
        assert all(r["source_sha256"]==manifest["modules"][arm] for r in obs)
        runs[arm]["observer_inactive_at_perf_start"]=True
        assert obj(root/arm/"perf/workload.json")["baseline_variant"]=="blockm32_q2048"
    assert provided["arm_order"]==order and provided["baseline_variant"]=="blockm32_q2048"
    sources=set(); response_ids=set();rows=[];by_length={};max_tail=0
    fixtures=[obj(root/a/"perf/workload.json") for a in arms]
    assert fixtures[0]["vocab"]==fixtures[1]["vocab"] and all(ids_hash(f["vocab"])==f["vocab_sha256"] for f in fixtures)
    assert all(f["profile"] is False and f["concurrency"]==1 and f["output_tokens"]==128 for f in fixtures)
    for n in (8192,32768):
        subset=[]
        for repeat in range(4):
            items=[stream(root/a/"perf"/f"i{n}-r{repeat}") for a in arms]
            reqs=[x[1].copy() for x in items]
            for w,r,_ in items:
                assert r["cache_salt"] not in sources and w["id"] not in response_ids
                sources.add(r["cache_salt"]); response_ids.add(w["id"])
                max_tail=max(max_tail,w["wall_minus_done_ms"])
            for r in reqs: r.pop("cache_salt")
            assert reqs[0]==reqs[1]
            phase='warmup' if repeat==0 else 'measured'
            rng=random.Random(f'inferlab-pd-v1/{n}:128:1/{phase}/{repeat}/0')
            assert reqs[0]['prompt']==rng.choices(fixtures[0]['vocab'],k=n)
            a,b=[x[0] for x in items]; ids=[x[2] for x in items]
            row={"input":n,"repeat":repeat,"result":{arms[0]:a,arms[1]:b},"first_output_divergence":next((i for i,(x,y) in enumerate(zip(*ids)) if x!=y),None),
                 "matching_output_positions":sum(x==y for x,y in zip(*ids)),"text_equal":a["response_text_sha256"]==b["response_text_sha256"]}
            check=next(p for p in provided["pairs"] if p["inputs"]==n and p["repeat"]==repeat)
            assert check["text_equal"]==row["text_equal"] and check["ids_equal"]==(ids[0]==ids[1]) and check["first_different_index"]==row["first_output_divergence"]
            for label in ("ttft_ms","tpot_ms","wall_ms"):
                assert a[label]==check[label][arms[0]] and b[label]==check[label][arms[1]]
            rows.append(row)
            if repeat:subset.append(row)
        summary={}
        for field in ("ttft_ms","tpot_ms","wall_ms","done_arrival_ms","output_tokens_s"):
            paired=[(w["result"][arms[0]][field],w["result"][arms[1]][field]) for w in subset]
            if any(a is None or b is None for a,b in paired):
                summary[field]=None
                continue
            left,right=zip(*paired)
            pct=[(b/a-1)*100 for a,b in paired]
            summary[field]={"arm_medians":[median(left),median(right)],"paired_candidate_minus_baseline":[b-a for a,b in paired],
                            "median_paired_candidate_minus_baseline":median(b-a for a,b in paired),"paired_change_pct":pct,
                            "median_paired_change_pct":median(pct),"change_of_medians_pct":(median(right)/median(left)-1)*100}
        by_length[str(n)]=summary
    out={"scope":"Unprofiled four-card service A/B, Eight-warps candidate first, Q2048 BLOCK_M32 control (storage role baseline) second, three measured repetitions per input. Order and time effects cannot be separated. The four-rank terminal observer was inactive at the start of each performance arm. The separate natural-text quality requests have their own observed execution coverage. Timed performance has no device trace or per-call kernel evidence.",
         "wall_scope":"TTFT and singleton-chunk TPOT reconstructed exactly from original wire SSE/line arrival times. DONE arrival is independently reconstructed; wall uses the separately recorded immediately-after-DONE monotonic clock sample. Their positive gap is retained for every request.",
         "arms":arms,"actual_chronological_arm_order":order,"control_variant":manifest["baseline_variant"],"runtime":runs,"shape_measurements":by_length,"rows":rows,"max_wall_minus_done_ms":max_tail,"quality":quality(root,arms)}
    with args.output.open("x",encoding="utf-8") as f: json.dump(out,f,allow_nan=False,indent=2);f.write("\n")


if __name__=="__main__":
    main()
