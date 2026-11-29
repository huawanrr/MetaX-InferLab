"""Independent replay of the four C500 traces and the two 8K diagnostic requests."""
import argparse
import base64
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
import struct


SHA = "d3e60b5b8fdf9002e5ed6f9cdf08950b5253c5a0ae5083f7174af5a8a2e2063b"
TAG = "w8-compiled-8k"


def j(path):
    return json.loads(path.read_bytes())


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def occupied(intervals):
    # Sweep the interval endpoints rather than summing individual GPU durations.
    changes = Counter()
    for left, right in intervals:
        assert right >= left
        changes[left] += 1
        changes[right] -= 1
    previous = busy = duration = 0
    for point, step in sorted(changes.items()):
        if busy:
            duration += point - previous
        busy += step
        previous = point
    assert not busy
    return duration


def trace_report(root, rank, server_result):
    traces = list((root/"trace").glob(f"rank{rank}.*.json.gz"))
    assert len(traces) == 1
    tr = traces[0]
    raw = tr.read_bytes()
    ev = json.loads(gzip.decompress(raw))["traceEvents"]
    begin, *rows, end = [json.loads(s) for s in (root/"profile-calls"/TAG/f"rank-{rank}.jsonl").read_bytes().splitlines()]
    prov = j(root/"provenance"/f"rank-{rank}.json")
    assert end["kind"] == "end" and end["summary"]["errors"] == 0 and begin["kind"] == "begin"
    assert set(begin["layers"]) == set(prov["layers"]) and len(prov["layers"]) == 60
    assert all((r["pid"], r["rank"], r["source_sha256"], r["tag"]) == (prov["pid"], rank, SHA, TAG) for r in [begin,*rows,end])
    single = re.compile(r"^(?:mc|cu|cuda|hip)(?:Module)?Launch(?:Cooperative)?Kernel(?:Ex)?C?(?:_v\d+)?(?:_ptsz)?$", re.I)
    scopes, launches, gpu, graph_ids = {}, [], [], set()
    for e in ev:
        if e.get("ph") != "X" or "dur" not in e:
            continue
        cat,n = e.get("cat",""),e["name"]
        a=e.get("args",{})
        corr=a.get("correlation")
        if cat in ("cpu_op","user_annotation") and n.startswith("inferlab_compiled/"):
            assert n not in scopes
            scopes[n]=e
        elif cat.endswith(("_runtime","_driver")) and "graphlaunch" in n.lower():
            if isinstance(corr,int) and corr>0:
                graph_ids.add(corr)
        elif cat.endswith(("_runtime","_driver")) and single.fullmatch(n) and isinstance(corr,int) and corr>0:
            launches.append(e)
        elif cat=="kernel":
            assert a["device"]==rank
            gpu.append(e)
    by_corr=defaultdict(list)
    for e in gpu:
        by_corr[e["args"].get("correlation")].append(e)
    counter=Counter(e["args"]["correlation"] for e in launches)
    category_by_id={}
    hashes=defaultdict(set)
    groups=defaultdict(list)
    layer_names=defaultdict(list)
    for r in rows:
        if r["max_q"]==1:
            continue
        assert r["max_q"]==2048 and r["num_seqs"]==1
        dim,k=r["head_dim"],r["max_k"]
        layer_names[k,dim].append(r["layer"])
        marker=scopes[r["marker"]]
        assert marker["pid"]==prov["pid"]
        inside=[l for l in launches if l["pid"]==marker["pid"] and l["tid"]==marker["tid"]
                and l["ts"]>=marker["ts"] and l["ts"]+l["dur"]<=marker["ts"]+marker["dur"]]
        related=[]
        for host in inside:
            corr=host["args"]["correlation"]
            if corr in graph_ids or counter[corr]!=1 or len(by_corr[corr])!=1:
                continue
            if by_corr[corr][0]["name"]=="kernel_unified_attention":
                related.append(by_corr[corr][0])
        device,=related
        terminal,=r["launches"]
        meta=terminal["compiled"]
        args=device["args"]
        assert args["grid"]==terminal["grid"]+[1] and args["shared memory"]==meta["shared"]
        assert args["block"]==[meta["num_warps"]*64,1,1] and meta["num_warps"]=={256:4,512:8}[dim]
        hashes[dim].add(terminal["compiled_hash"])
        assert id(device) not in category_by_id
        category_by_id[id(device)]=f"h{dim}_prefill"
        groups[k,dim].append((device["ts"],device["ts"]+device["dur"]))
    for k in (2048,4096,6144,8192):
        assert sorted(layer_names[k,256]+layer_names[k,512])==sorted(prov["layers"])
        assert len(layer_names[k,256])==50 and len(layer_names[k,512])==10
        assert all(set(layer_names[k,d])==set(layer_names[2048,d]) for d in (256,512))
    independent=defaultdict(list)
    symbols=defaultdict(list)
    device_times=[]
    for e in gpu:
        t=(e["ts"],e["ts"]+e["dur"]);device_times.append(t)
        name=category_by_id.get(id(e))
        if name is None:
            name="kernel_with_graph_launch_correlation" if e["args"].get("correlation") in graph_ids else "other_or_unattributed_device_kernel"
        independent[name].append(t);symbols[e["name"]].append(t)
    total=occupied(device_times)
    assert abs(total-server_result["all_device_kernel_union_us"])<1e-5
    categories={key:{"count":len(v),"union_us":occupied(v),"fraction_of_all_device_kernel_union":occupied(v)/total}
                for key,v in independent.items()}
    for name,v in categories.items():
        recorded=server_result["categories"][name]
        assert len(independent[name])==recorded["device_events"] and abs(v["union_us"]-recorded["device_union_us"])<1e-5
    chunks={f"q2048_k{k}_h{d}":{"count":len(v),"union_us":occupied(v)} for (k,d),v in sorted(groups.items())}
    for name,v in chunks.items():
        recorded=server_result["prefill_by_chunk"][name]
        assert v["count"]==recorded["launches"] and abs(v["union_us"]-recorded["device_union_us"])<1e-5
    assert all(len(s)==1 for s in hashes.values())
    return {"rank":rank,"trace":tr.name,"trace_sha256":sha(raw),"device_kernel_union_us":total,"categories":categories,
            "cpu_visible_decode_attention_calls":sum(r["max_q"]==1 for r in rows),"graph_launch_correlations":len(graph_ids),
            "compiled_hashes_by_dimension":{k:sorted(v) for k,v in hashes.items()},"prefill_by_chunk":chunks,
            "top_device_symbols_by_self_union":[{"symbol":n,"events":len(symbols[n]),"union_us":v} for n,v in
                                                sorted(((n,occupied(v)) for n,v in symbols.items()),key=lambda p:-p[1])[:12]]}


def source_counters(path):
    data=gzip.decompress(path.read_bytes()).decode()
    rows=[l for l in data.splitlines() if l.startswith("vllm:prompt_tokens_by_source_total{")]
    return {re.search(r'\bsource="([^"]+)"',l)[1]:int(float(l.rsplit(maxsplit=1)[1])) for l in rows}


def requests(root):
    prompt=j(root/"requests/prompt.json")
    assert len(prompt)==8192
    request_fp=sha(struct.pack("<8192I",*prompt))
    phases={}
    for phase in ("warmup","profile"):
        d=root/"requests"/phase
        req=json.loads(gzip.decompress((d/"request.json.gz").read_bytes()))
        assert req["prompt"]==prompt and req["max_tokens"]==2 and req["temperature"]==0
        sse=gzip.decompress((d/"response.sse.gz").read_bytes()).splitlines()
        ids=[];usage=None;done=False;echo=False;finish=None
        for line in sse:
            if not line.startswith(b"data:"):
                continue
            item=line[5:].strip()
            if item==b"[DONE]":
                done=True;continue
            msg=json.loads(item)
            usage=msg.get("usage") or usage
            for choice in msg["choices"]:
                if choice.get("prompt_token_ids") is not None:
                    assert choice["prompt_token_ids"]==prompt;echo=True
                ids.extend(choice.get("token_ids") or [])
                finish=choice.get("finish_reason") or finish
        start=source_counters(d/"before.prom.gz");stop=source_counters(d/"after.prom.gz")
        deltas={s:stop[s]-start[s] for s in start}
        assert sorted(deltas.values())==[0,0,8192] and deltas["local_compute"]==8192
        assert echo and done and finish=="length" and len(ids)==usage["completion_tokens"]==2 and usage["prompt_tokens"]==8192
        assert j(d/"result.json")["token_ids"]==ids
        phases[phase]={"output_ids":ids,"prompt_sha256":request_fp,"cache_salt":req["cache_salt"],"prompt_sources":deltas}
    assert phases["warmup"]["output_ids"]==phases["profile"]["output_ids"] and phases["warmup"]["cache_salt"]!=phases["profile"]["cache_salt"]
    return phases


def xcore_elf(blob):
    magic=b"__CLANG_OFFLOAD_BUNDLE__"
    assert blob.startswith(magic)
    n,=struct.unpack_from("<Q",blob,len(magic));cursor=len(magic)+8
    for _ in range(n):
        offset,length,name_length=struct.unpack_from("<QQQ",blob,cursor);cursor+=24
        name=blob[cursor:cursor+name_length];cursor+=name_length
        if name==b"maca-mxc-metax-macahca--xcore1000":
            elf=blob[offset:offset+length]
            assert elf.startswith(b"\x7fELF")
            return elf
    raise ValueError("No xcore1000 ELF in device bundle")


def compiled_files(root,ranks):
    manifest=j(root/"compiler-cache-live-manifest.json")
    aot=manifest["aot_path"]
    stdout=(root/"server/stdout.log").read_bytes()
    assert sha(stdout)==manifest["source_log_sha256"]
    hits=re.findall(r"\(Worker_TP(\d+) pid=(\d+)\)[^\n]*?Directly load AOT compilation from path (\S+)",stdout.decode().split("\0")[0])
    assert set(hits)=={(str(i),str(j(root/"provenance"/f"rank-{i}.json")["pid"]),f"{aot}/rank_{i}_0/model") for i in range(4)}
    out={}
    for dim,hashes in ranks[0]["compiled_hashes_by_dimension"].items():
        h,=hashes
        encoded=base64.b32encode(bytes.fromhex(h)).decode().rstrip("=")
        rows=manifest["artifacts"][h]
        assert len(rows)==4 and {r["rank"] for r in rows}==set(range(4))
        receipts=[]
        first_elf=None
        for row in sorted(rows,key=lambda s:s["rank"]):
            rank=row["rank"]
            assert row["source"]==f"{aot}/inductor_cache/triton/{rank}/{encoded}"
            cache=root/"compiler-cache-live"/str(rank)/h
            actual={k.name:sha(k.read_bytes()) for k in sorted(cache.iterdir()) if k.is_file()}
            assert actual==row["files"] and len(actual)==7
            meta=j(cache/"kernel_unified_attention.json")
            assert meta["hash"]==h and meta["num_warps"]=={256:4,512:8}[dim]
            blob=(cache/"kernel_unified_attention.mcfatbin").read_bytes();elf=xcore_elf(blob)
            if first_elf is None:
                first_elf=elf
            else:
                assert elf==first_elf
            receipts.append({"rank":rank,"members":actual,"target_elf_sha256":sha(elf),"target_elf_bytes":len(elf)})
        assert len({r["target_elf_sha256"] for r in receipts})==1
        out[dim]={"compiled_hash":h,"rank_cache_key":encoded,"ranks":receipts}
    return {"aot_cache_key":aot.rsplit("/",1)[-1],"startup_log_sha256":sha(stdout),"head_dimensions":out}


def compare(root):
    result=j(root/"compiled-profile.json")
    assert result["ok"] and not result["errors"] and (root/"status").read_text().strip()=="0"
    source_hashes={}
    for line in (root/"source.sha256").read_text().splitlines():
        digest,absolute=line.split(maxsplit=1)
        relative=absolute.split("/source/",1)[1]
        assert sha((root/"source"/relative).read_bytes())==digest and relative not in source_hashes
        source_hashes[relative]=digest
    assert len(source_hashes)==20 and not (root/"source-status.txt").read_bytes().strip()
    assert sha((root/"modules/warps8_q2048/triton_unified_attention.py").read_bytes())==SHA
    assert len(result["ranks"])==4 and {x["rank"] for x in result["ranks"]}==set(range(4))
    phases=requests(root)
    ranks=[trace_report(root,i,next(r for r in result["ranks"] if r["rank"]==i)) for i in range(4)]
    assert len({json.dumps(r["compiled_hashes_by_dimension"],sort_keys=True) for r in ranks})==1
    cache=compiled_files(root,ranks)
    for action in ("status","begin","end"):
        path=root/"requests"/f"rpc-{action}-response"
        res=j(path.with_suffix(".json"))
        assert json.loads(path.with_suffix(".bin").read_bytes())==res and len(res["results"])==4
        assert {r["rank"] for r in res["results"]}==set(range(4))
        for r in res["results"]:
            p=j(root/"provenance"/f"rank-{r['rank']}.json")
            assert p["pid"]==r["pid"] and p["source_sha256"]==r["source_sha256"]==SHA and r["action"]==action
            if action=="status":
                assert r["active"] is False
            else:
                assert r["tag"]==TAG
    assert not j(root/"requests/cleanup.json")["errors"]
    kv={}
    for side in ("before","after"):
        m=gzip.decompress((root/f"kv-{side}/metrics.prom.gz").read_bytes()).decode()
        row,=[r for r in m.splitlines() if r.startswith("vllm:cache_config_info{")]
        tags=dict(re.findall(r'(\w+)="([^"]*)"',row))
        pre,=[r for r in m.splitlines() if r.startswith("vllm:num_preemptions_total{")]
        kv[side]={"per_worker_bytes":int(tags["kv_cache_memory_bytes"]),"allocated_blocks":int(tags["num_gpu_blocks"]),
                  "preemptions":float(pre.rsplit(maxsplit=1)[1])}
        assert kv[side]=={"per_worker_bytes":38654705664,"allocated_blocks":58982,"preemptions":0}
    rel=j(root/"release.json")
    assert rel["ok"] and rel["released"] and rel["samples"][-1]["port_available"] and rel["samples"][-1]["no_gpu_processes"]
    assert rel["stop"]["returncode"]==0 and re.search(r"^\|\s*no process found\s*\|",rel["samples"][-1]["mx_smi"]["stdout"],re.M)
    return {"scope":"One instrumented diagnostic request, comparing per-rank kernel interval unions; not wall time or a serving A/B.",
            "source_commit":(root/"source-commit.txt").read_text().strip(),"source_sha256":SHA,"requests":phases,"kv":kv,"ranks":ranks,
            "loaded_aot_cache":cache, "frozen_source_files":len(source_hashes),
            "release":{"ok":True,"port":rel["port"],"elapsed_s":rel["elapsed_s"],"finished_utc":rel["finished_utc"]}}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path);parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args();result=compare(args.run)
    with args.out.open("x", encoding="utf8",newline="\n") as f:
        json.dump(result,f,indent=2);f.write("\n")
