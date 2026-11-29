"""Independently replay a completed TP2 topology tar and optionally publish its evidence to a fresh destination."""
import argparse
from collections import Counter
from datetime import datetime
import gzip
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path, PurePosixPath
import random
import re
from shutil import copyfile
from statistics import mean, median
import struct
import tarfile
import tempfile
import unicodedata

PAIRS = ("01", "03", "21", "23")
LENGTHS = (512, 8192)
FIELDS = ("ttft_ms", "tpot_ms", "wall_ms", "output_tokens_per_s")
MODEL = "gemma-4-31B-it"
COMPAT = "940912ee3e65cdd6efd72b327e8be7ffc397eb6bf0db3e8bb78d82d8703d0fb6"
SOURCES = ("local_compute","local_cache_hit","external_kv_transfer")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def token_sha(ids):
    return sha(struct.pack(f"<{len(ids)}I", *ids))


def save(path, data):
    with path.open("x",encoding="utf-8",newline="\n") as stream:
        json.dump(data,stream,ensure_ascii=False,allow_nan=False,indent=2)
        stream.write("\n")


def close(a,b):
    return (a is None and b is None) or (a is not None and b is not None and math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-10))


def read_tar(path):
    payloads = {}
    with tarfile.open(path,mode="r:*") as tar:
        for item in tar:
            if item.isdir(): continue
            name = PurePosixPath(item.name)
            if not item.isfile() or name.is_absolute() or ".." in name.parts or str(name) in payloads:
                raise ValueError(f"Unexpected archive member {item.name}")
            payloads[str(name)] = tar.extractfile(item).read()
    order_files = [p for p in payloads if PurePosixPath(p).name=="pair-order.txt"]
    if len(order_files)!=1: raise ValueError("Expected one pair-order.txt identifying the run root")
    prefix = order_files[0][:-len("pair-order.txt")]
    run = {p[len(prefix):]:b for p,b in payloads.items() if p.startswith(prefix)}
    return payloads, prefix, run


def counters(blob):
    counts, config = {}, []
    for line in gzip.decompress(blob).decode().splitlines():
        if line.startswith("vllm:cache_config_info{"):
            config.append('enable_prefix_caching="True"' in line)
        if not line.startswith("vllm:prompt_tokens_by_source_total{"): continue
        labels, raw = line.rsplit("}",1)
        tags=dict(re.findall(r'(\w+)="([^"]*)"', labels))
        key=tags["source"]
        value=float(raw)
        assert tags["engine"]=="0" and tags["model_name"]==MODEL and key not in counts
        assert value.is_integer() and value>=0
        counts[key]=int(value)
    assert set(counts)==set(SOURCES) and config and all(config)
    return counts


def stream(run, pair, length, repeat, vocab):
    folder=f"{pair}/client/i{length}-r{repeat}/"
    req=json.loads(gzip.decompress(run[folder+"request.json.gz"]))
    actual=json.loads(run[folder+"result.json"])
    phase="measured" if repeat else "warmup"
    expected=random.Random(f"inferlab-pd-v1/{length}:128:1/{phase}/{repeat}/0").choices(vocab,k=length)
    salt=req.pop("cache_salt")
    assert re.fullmatch(r"[a-f0-9]{32}",salt) and actual["cache_salt"]==salt
    assert req=={"model":MODEL,"prompt":expected,"max_tokens":128,"ignore_eos":True,"temperature":0,"seed":678,
                 "add_special_tokens":False,"stream":True,"return_token_ids":True,"stream_options":{"include_usage":True}}
    assert actual["prompt_ids_sha256"]==token_sha(expected) and not actual["errors"]
    assert (actual["inputs"],actual["repeat"],actual["phase"])==(length,repeat,phase)
    before,after=[counters(run[folder+s+".prom.gz"]) for s in ("before","after")]
    delta={k:after[k]-before[k] for k in SOURCES}
    assert delta==dict(zip(SOURCES,(length,0,0)))==actual["prompt_source_deltas"]
    lines=gzip.decompress(run[folder+"response.sse.gz"]).splitlines()
    stamps=json.loads(run[folder+"line-arrivals-ms.json"])
    assert len(lines)==len(stamps) and stamps and stamps==sorted(stamps) and all(math.isfinite(x) and x>=0 for x in stamps)
    assert lines[-1].removeprefix(b"data:").strip()==b"[DONE]"
    ids,text,chunks,completion_ids=[],[],[],set()
    finish,usage,echo=None,None,False
    for index,(line,ms) in enumerate(zip(lines,stamps,strict=True)):
        if not line.startswith(b"data:"): continue
        content=line[5:].strip()
        if content==b"[DONE]":
            assert index==len(lines)-1
            continue
        event=json.loads(content)
        assert "error" not in event and event["id"]
        completion_ids.add(event["id"])
        if event.get("usage") is not None:usage=event["usage"]
        for choice in event["choices"]:
            assert choice["index"]==0
            if choice.get("prompt_token_ids") is not None:
                assert choice["prompt_token_ids"]==expected
                echo=True
            packet=choice.get("token_ids") or []
            assert all(type(t) is int and t>=0 for t in packet)
            if packet:chunks.append([ms,len(packet)]);ids.extend(packet)
            text.append(choice["text"])
            if choice.get("finish_reason") is not None:finish=choice["finish_reason"]
    body="".join(text)
    assert completion_ids=={actual["response_id"]} and finish==actual["finish_reason"]=="length" and actual["done"]
    assert usage==actual["usage"] and usage["prompt_tokens"]==length and usage["completion_tokens"]==len(ids)==128
    assert (usage.get("prompt_tokens_details") or {}).get("cached_tokens") in (None,0)
    assert ids==actual["token_ids"] and token_sha(ids)==actual["output_ids_sha256"] and body==actual["text"]
    assert chunks==actual["token_chunks_ms_and_count"] and echo==actual["prompt_echo_seen"]
    ttft=chunks[0][0]
    tpot=(chunks[-1][0]-ttft)/127 if all(k==1 for _,k in chunks) else None
    wall=actual["wall_ms"]
    assert close(actual["ttft_ms"],ttft) and close(actual["tpot_ms"],tpot)
    assert wall>=stamps[-1]>0 and close(actual["output_tokens_per_s"],128000/wall)
    return {"ttft_ms":ttft,"tpot_ms":tpot,"wall_ms":wall,"output_tokens_per_s":128000/wall,
            "done_arrival_ms":stamps[-1],"wall_minus_done_ms":wall-stamps[-1],"output_ids_sha256":token_sha(ids),
            "text_sha256":sha(body.encode()),"response_id":actual["response_id"],"prompt_source_deltas":delta,
            "prompt_ids_sha256":token_sha(expected),"prompt_echo":echo},ids,body,salt


def performance(run):
    official=json.loads(run["comparison.json"])
    assert official["pair_order"]==list(PAIRS)
    fixtures=[json.loads(run[f"{p}/client/workload.json"]) for p in PAIRS]
    assert all(x["pair"]==p and x["run_id"]==official["run_id"] for p,x in zip(PAIRS,fixtures,strict=True))
    vocab=fixtures[0]["vocab"]
    assert all(x["vocab"]==vocab and x["vocab_sha256"]==token_sha(vocab) and x["context"]>=8320 for x in fixtures)
    rows, summaries, salts, completions = [],{},{},set()
    for length in LENGTHS:
        selected=[]
        for repeat in range(4):
            vals={p:stream(run,p,length,repeat,vocab) for p in PAIRS}
            ref=next(r for r in official["trials"] if r["inputs"]==length and r["repeat"]==repeat)
            pairs=[]
            for p,(actual,ids,body,salt) in vals.items():
                assert salt not in salts and actual["response_id"] not in completions
                salts[salt]=(p,length,repeat);completions.add(actual["response_id"])
                for key in FIELDS:assert close(actual[key],ref["by_pair"][p][key])
            for a,b in combinations(PAIRS,2):
                ids1,ids2=vals[a][1],vals[b][1]
                first=next((i for i,(x,y) in enumerate(zip(ids1,ids2,strict=True)) if x!=y),None)
                pairs.append({"pairs":[a,b],"ids_equal":first is None,"first_different_index":first,"text_equal":vals[a][2]==vals[b][2]})
            assert pairs==ref["output_comparisons"]
            record={"inputs":length,"repeat":repeat,"phase":"measured" if repeat else "warmup",
                    "pair_outputs":pairs,"by_pair":{p:vals[p][0] for p in PAIRS}}
            rows.append(record)
            if repeat:selected.append(record)
        table={}
        for f in FIELDS:
            values={p:[r["by_pair"][p][f] for r in selected] for p in PAIRS}
            med={p:median(v) if None not in v else None for p,v in values.items()}
            ref=official["summary"][str(length)][f]
            assert all(close(v,ref["pair_medians"][p]) for p,v in med.items())
            row={"pair_medians":med,"formal_values":values}
            if None not in med.values():
                node=(med["01"]+med["23"])/2;system=(med["03"]+med["21"])/2
                diff=[(values["03"][i]+values["21"][i]-values["01"][i]-values["23"][i])/2 for i in range(3)]
                row.update(node_mean_of_pair_medians=node,sys_mean_of_pair_medians=system,
                           sys_minus_node_pct=(100*(system/node-1) if node else None),
                           repeat_sys_minus_node=diff,median_paired_sys_minus_node=median(diff))
                for key in ("node_mean_of_pair_medians","sys_mean_of_pair_medians","sys_minus_node_pct","median_paired_sys_minus_node"):
                    assert close(row[key],ref[key])
            table[f]=row
        summaries[str(length)]=table
    assert len(salts)==len(completions)==32
    exact=all(x["ids_equal"] and x["text_equal"] for row in rows for x in row["pair_outputs"])
    assert exact==official["all_outputs_exact"]
    return {"requests":32,"formal_requests":24,"distinct_salts":32,"distinct_response_ids":32,"all_outputs_exact":exact,
            "rows":rows,"summary":summaries,"timing_scope":"TTFT and singleton-chunk TPOT computed from wire SSE timestamps. Wall is the stored immediately-after-DONE timer; each independently reconstructed DONE arrival is retained."}


def percentile(values, frac):
    s=sorted(values); index=(len(s)-1)*frac; lo=math.floor(index)
    return s[lo]+(s[math.ceil(index)]-s[lo])*(index-lo)


def collectives(run):
    rows={}
    for pair in PAIRS:
        data=json.loads(run[f"collectives/{pair}.json"])
        assert data["completed"] and data["dtype"]=="bfloat16" and data["visible_devices"]==",".join(pair)
        assert (data["world_size"],data["rounds"],data["samples_per_round"],data["warmups_per_round"])==(2,3,20,5)
        assert data["group_order"]==[[0,1]] and data["sizes_kib_per_rank"]==[11,256,5376,21504]
        assert len(data["cases"])==4
        for c in data["cases"]:
            size=c["input_bytes_per_rank"]//1024
            assert c["op"]=="all_reduce" and c["ranks"]==[0,1] and c["correct_on_all_participating_ranks"]
            assert c["input_bytes_per_rank"]==c["output_bytes_per_rank"]==size*1024
            assert len(c["rounds"])==3 and size in data["sizes_kib_per_rank"]
            xs=[]
            for r in c["rounds"]:
                v=r["max_rank_us_by_sample"]
                assert len(v)==20 and all(math.isfinite(x) and x>0 for x in v)
                assert close(median(v),r["p50_us"]) and close(percentile(v,.95),r["p95_us"])
                xs.extend(v)
            assert close(median(xs),c["p50_us"]) and close(percentile(xs,.95),c["p95_us"])
            results=rows.setdefault(str(size),{})
            assert pair not in results
            results[pair]={"p50_us":median(xs),"p95_us":percentile(xs,.95),"round_medians_us":[r["p50_us"] for r in c["rounds"]]}
    for size, values in rows.items():
        assert set(values)==set(PAIRS)
        node=mean(values[p]["p50_us"] for p in ("01","23"))
        system=mean(values[p]["p50_us"] for p in ("03","21"))
        values["node_mean_pair_p50_us"]=node
        values["sys_mean_pair_p50_us"]=system
        values["sys_minus_node_pct"]=100*(system/node-1)
    return {"samples":4*4*3*20,"size_kib_per_rank":rows,"scope":"Synchronous standalone BF16 AllReduce, slowest rank per call; five warmups before each set of 20 timed samples."}


def quality(run):
    def norm(t):return [" ".join(s.casefold().split()) for s in unicodedata.normalize("NFKC",t).strip().removesuffix(".").split(",")]
    ids=json.loads(run["01/quality/manifest.json"])["case_ids"]
    assert len(ids)==len(set(ids))==8
    arms={};details={}
    for p in PAIRS:
        assert json.loads(run[f"{p}/quality/manifest.json"])["case_ids"]==ids
        records=[json.loads(run[f"{p}/quality/{name}.json"]) for name in ids]
        assert all(x["teacher"]["available"] and len(x["teacher"]["target_logprobs"])==len(x["target_ids"]) for x in records)
        scores=[n for q in records for n in q["teacher"]["target_logprobs"]]
        correct=[norm(q["text"])==norm(q["answer"]) for q in records]
        arms[p]=records
        details[p]={"normalized_correct":sum(correct),"wrong_cases":[n for n,ok in zip(ids,correct) if not ok],
                    "reference_tokens":len(scores),"nll_nats_per_reference_token":-math.fsum(scores)/len(scores)}
    comparisons=[]
    for a,b in combinations(PAIRS,2):
        exact=matching=0
        for x,y in zip(arms[a],arms[b],strict=True):
            assert all(x[k]==y[k] for k in ("prompt_ids","target_ids","answer","id"))
            exact+=x["generated_ids"]==y["generated_ids"]
            matching+=sum(u==v for u,v in zip(x["teacher"]["target_logprobs"],y["teacher"]["target_logprobs"],strict=True))
        comparisons.append({"pairs":[a,b],"equal_greedy_sequences":exact,"equal_reference_logprob_positions":matching})
        if a=="01":
            official=json.loads(run[f"quality-01-{b}.json"])
            assert official["normalized_correct"]==[details[a]["normalized_correct"],details[b]["normalized_correct"]]
            assert official["identical_output_cases"]==exact
            assert official["paired_teacher_target_tokens"]==details[a]["reference_tokens"]==details[b]["reference_tokens"]
            assert all(close(v,details[p]["nll_nats_per_reference_token"]) for p,v in zip((a,b),official["paired_teacher_nll_per_target_token"]))
    return {"by_pair":details,"paired":comparisons}


def placement(run):
    summary={}
    prev=None
    for p in PAIRS:
        start=datetime.fromisoformat(run[f"{p}/start.utc"].decode().strip())
        stop=datetime.fromisoformat(run[f"{p}/stopped.utc"].decode().strip())
        assert start<=stop and (prev is None or prev<=start)
        prev=stop
        rel=json.loads(run[f"{p}/release.json"])
        assert rel["ok"] and rel["released"] and all(rel["samples"][-1][k] for k in ("port_available","no_gpu_processes"))
        by_time={}
        for when in ("before","after"):
            o=json.loads(run[f"{p}/observation-{when}.json"])
            assert o["ok"] and o["requested_devices_in_rank_order"]==list(map(int,p)) and not o["other_processes_on_selected_gpus"]
            workers=[]
            for i,w in enumerate(o["workers"]):
                assert w["rank"]==i and w["physical_gpu"]==int(p[i]) and w["source_sha256"]==COMPAT
                assert w["gpu_process"]["gpu"]==w["physical_gpu"] and w["gpu_process"]["pid"]==w["pid"]
                assert len(w["threads"])>0 and w["layer_count"]==60
                workers.append({"rank":i,"physical_gpu":w["physical_gpu"],"pid":w["pid"],"pci":w["pci"],
                                "gpu_memory_mib":w["gpu_process"]["gpu_memory_mib"],
                                "affinity_counts":[{"cpus":c,"mems":m,"threads":n} for (c,m),n in sorted(
                                   Counter((t["Cpus_allowed_list"],t["Mems_allowed_list"]) for t in w["threads"]).items())],
                                "resident_pages_by_node":w["numa_maps"]["resident_pages_by_node"]})
            assert len(workers)==2
            by_time[when]=workers
        assert [(v["pid"],v["pci"]) for v in by_time["before"]]==[(v["pid"],v["pci"]) for v in by_time["after"]]
        node=by_time["before"][0]["pci"]["numa_node"]==by_time["before"][1]["pci"]["numa_node"]
        assert node==(p in ("01","23"))
        summary[p]={"numa_relation":"NODE" if node else "SYS","release_ok":True,"workers":by_time}
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output",type=Path,help="New replay JSON file")
    mode.add_argument("--publish",type=Path,help="Repository root; requires fresh raw and processed destinations")
    parser.add_argument("--tar-sha",help="Expected SHA-256 from the remote transfer receipt")
    args=parser.parse_args()
    original_sha=sha(args.archive.read_bytes())
    if args.tar_sha and args.tar_sha.lower()!=original_sha:raise ValueError("Archive SHA-256 differs from remote receipt")
    files,prefix,run=read_tar(args.archive)
    assert run["status"].strip()==b"0" and run["pair-order.txt"].decode().split()==list(PAIRS)
    revision=run["source-commit.txt"].decode().strip()
    assert re.fullmatch(r"[a-f0-9]{40}",revision) and not run["source-status.txt"].strip()
    for line in run["source.sha256"].decode().splitlines():
        digest,path=line.split(maxsplit=1)
        path="source/"+path.rsplit("/source/",1)[1]
        assert sha(run[path])==digest
    result={"revision":revision,"archive_sha256":original_sha,"run_id":run["run-id.txt"].decode().strip(),
            "physical_pair_order":list(PAIRS),"streaming":performance(run),"allreduce":collectives(run),
            "fixed_qa":quality(run),"placement":placement(run)}
    if args.output:
        save(args.output,result)
        return
    root=args.publish.resolve()
    dest=root/"results/raw/topology/tp2-pairs"
    processed=root/"results/processed/tp2-topology.json"
    if dest.exists() or processed.exists():raise FileExistsError("Publication requires fresh destinations")
    dest.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix="tp2-pairs.pending-",dir=dest.parent))
    copyfile(args.archive,stage/"attempt.tar.gz")
    copyfile(__file__,stage/"verify.py")
    selected=["source-commit.txt","source-status.txt","source.sha256","run-id.txt","pair-order.txt","model-quick-check.txt","host-policy.json",
              "topology.txt","comparison.json","completed.utc","status","modules/manifest.json"]
    for p in PAIRS:
        selected.extend([f"collectives/{p}.json",f"{p}/observation-before.json",f"{p}/observation-after.json",
                         f"{p}/release.json",f"{p}/client/workload.json",f"{p}/server/command.sh"])
        if p!="01":selected.append(f"quality-01-{p}.json")
    for name in selected:
        path=stage/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(run[name])
    save(stage/"artifact-manifest.json",{"original_archive_sha256":original_sha,"run_path_prefix_in_tar":prefix,
         "members":{n:{"bytes":len(b),"sha256":sha(b)} for n,b in files.items()},
         "byte_identical_views":sorted(selected),"source_commit":revision})
    save(stage/"independent-replay.json",result)
    readme = f"""# 31B TP2 四组物理卡对照原件

提交 `{revision}` 按有向 `CUDA_VISIBLE_DEVICES` 顺序运行 01、03、21、23。01 与 23 为 NODE，03 与 21 为 SYS。每个卡对运行一个模型实例，顺序测 512 和 8,192 个输入 token，每次生成 128 个、并发为 1。每个长度预热一次后正式测三次。32 个真实请求共 24 个正式样本，各请求使用独立 cache salt，同形状同轮的四个输入逐 token 对齐。

[完整原件包](attempt.tar.gz) 收录每条请求的 JSON、原始 SSE、逐行到达时间、服务端计数器、固定八题、启动与设备回收、rank 的 PCI 与内存归属、线程亲和、完整冻结源码和独立集合通信原始样本。共有 {len(files)} 个文件，包 SHA-256 为 `{original_sha}`。[成员 SHA-256 映射](artifact-manifest.json) · [现场客户端比较](comparison.json) · [独立复算结果](independent-replay.json) · [跨实验汇总](../../../processed/tp2-topology.json)

在仓库根目录运行下列命令可复算整份独立检查。TTFT 取首个生成 token 抵达时间，TPOT 仅在每个 token 独立抵达时计算。端到端墙钟使用收到 `[DONE]` 后另采的单调时钟值，另存的 `done_arrival_ms` 可从 SSE 时间戳独立得到。卡对间输出变化会保留首个分叉位置和有效计时。

```bash
p=results/raw/topology/tp2-pairs
tmp=$(mktemp -d)
python3 "$p/verify.py" "$p/attempt.tar.gz" --output "$tmp/replay.json"
cmp "$p/independent-replay.json" "$tmp/replay.json"
```

每类结果先算两个物理卡对各自的三次中位数，再对两个中位数取算术平均。也可以按重复号先求一组 SYS 与一组 NODE 的差，再取三次差值的中位数。每个卡对仅启动一次，固定顺序可以平衡两类的平均位置，无法消除所有时序或设备差异。CPU 和内存采用同一继承策略，实际线程亲和、两个 NUMA 节点驻留页数存于各卡对的 observation-before / after 文件中。独立 BF16 AllReduce 用每次最慢 rank 的同步耗时，与整模型 TPOT 采用各自的计时口径。
"""
    (stage/"README.md").write_bytes(readme.encode("utf-8"))
    compact={k:v for k,v in result.items() if k not in ("streaming","placement")}
    compact["streaming"]={k:v for k,v in result["streaming"].items() if k!="rows"}
    compact["placement"]={p:{"numa_relation":v["numa_relation"],"release_ok":v["release_ok"]} for p,v in result["placement"].items()}
    processed.parent.mkdir(parents=True,exist_ok=True)
    stage.rename(dest)
    save(processed,compact)
    print(f"Verified and published {len(files)} tar members, 32 requests and 960 AllReduce samples",flush=True)


if __name__=="__main__":
    main()
