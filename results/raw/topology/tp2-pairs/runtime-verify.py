"""Offline independent replay of the frozen four-pair C500 TP2 runtime records (stdlib only)."""
import argparse
import base64
from collections import Counter, defaultdict
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path
import re
import shlex

PAIRS = {"01": "NODE", "03": "SYS", "21": "SYS", "23": "NODE"}
PCI = ["0000:45:00.0", "0000:58:00.0", "0000:84:00.0", "0000:ac:00.0"]
SHA = "940912ee3e65cdd6efd72b327e8be7ffc397eb6bf0db3e8bb78d82d8703d0fb6"
COMMIT = "db186f0d07fa6db96b7ce9aa83bbb1a2affbbaef"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def get(path):
    return json.loads(path.read_bytes())


def lines(path):
    return path.read_text(encoding="utf-8", errors="replace").splitlines()


def empty_smi(raw):
    return (re.search(r"Attached GPUs\s+: 4\b", raw) and "End of Log" in raw
            and re.search(r"^\|\s*no process found\s*\|\s*$", raw, re.M)
            and not re.search(r"^\|\s*\d+\s+\d+\s+\S+", raw, re.M))


def ts(s):
    return datetime.fromisoformat(s.strip().replace("Z", "+00:00"))


def numa(n):
    raw = gzip.decompress(base64.b64decode(n["raw_gzip_base64"], validate=True))
    assert digest(raw) == n["raw_sha256"]
    policies, node_pages = Counter(), Counter()
    by_size = defaultdict(Counter)
    rows = [l.split() for l in raw.decode(errors="replace").splitlines() if l.strip()]
    for row in rows:
        policies[row[1]] += 1
        keys = dict(x.split("=", 1) for x in row[2:] if "=" in x)
        for key, count in keys.items():
            if re.fullmatch(r"N[0-9]+", key):
                node_pages[key[1:]] += int(count)
                by_size[keys.get("kernelpagesize_kB", "unreported")][key[1:]] += int(count)
    assert n["mappings"] == len(rows) and node_pages == n["resident_pages_by_node"]
    assert by_size == n["pages_by_kernelpagesize_kB_and_node"] and policies == n["mapping_policy_counts"]
    kib = Counter()
    for size, nodes in by_size.items():
        if size.isdigit():
            for node, count in nodes.items():
                kib[node] += count * int(size)
    return {"raw_sha256": digest(raw), "mapping_count": len(rows), "pages_by_node": node_pages,
            "resident_kib_by_node_where_kernelpagesize_reported": kib,
            "pages_without_reported_page_size": by_size.get("unreported", {}), "policy_vma_counts": policies}


def evidence_snapshot(arm, when, pair):
    path = arm / f"observation-{when}.json"
    s = get(path)
    devs = [int(x) for x in pair]
    assert s["ok"] and s["requested_devices_in_rank_order"] == devs and s["expected_attention_sha256"] == SHA
    assert not s["other_processes_on_selected_gpus"] and s["placement_policy"]["observer_sets_affinity"] is False
    assert s["server_pid"] == int((arm / "server/server.pid").read_text())
    commands = s["commands"]
    assert all(r["returncode"] == 0 for r in commands.values())
    proc_lines = commands["processes"]["stdout"]
    proc_rows = [(int(a), int(b), int(mem)) for a,b,mem in
                 re.findall(r"^\|\s*(\d+)\s+(\d+)\s+[^|\n]+?\s+(\d+)\s*\|$", proc_lines, re.M)]
    assert sorted(proc_rows) == sorted((r["gpu"],r["pid"],r["gpu_memory_mib"]) for r in s["process_rows"])
    ids = re.findall(r"^\|[^|\n]+\|\s*(\d+)\s+(?:Off|On)\s*\|\s*([\da-fA-F:.]+)\s*\|",
                     commands["devices"]["stdout"], re.M)
    assert sorted(ids) == [(str(i),v) for i,v in enumerate(PCI)]
    topo = commands["topology"]["stdout"]
    for g, other in (devs, devs[::-1]):
        cells, = [line.split() for line in topo.splitlines() if re.match(fr"^GPU{g}\s", line)]
        assert cells[1+other] == s["selected_links"][f"{g}->{other}"] == PAIRS[pair]
    assert [w["rank"] for w in s["workers"]] == [0,1]
    worker_out, tids_different = [], []
    for w, gpu in zip(s["workers"], devs):
        rank, pid = w["rank"], w["pid"]
        f = arm / "provenance" / f"rank-{rank}.json"
        r = get(f)
        assert digest(f.read_bytes()) == w["startup_sha256"]
        assert (r["rank"],r["pid"],r["source_sha256"]) == (rank,pid,SHA) and r["source_sha256"] == w["source_sha256"]
        assert r["backend_sha256"] == w["backend_sha256"] and len(r["layers"]) == len(set(r["layers"])) == w["layer_count"] == 60
        assert w["attention_source"] == r["source"] and r["source"].endswith("/modules/baseline/triton_unified_attention.py")
        assert w["physical_gpu"] == gpu and w["pci"]["bdf"] == PCI[gpu] and int(w["pci"]["numa_node"]) == gpu//2
        assert w["pci"]["vendor"] == "0x9999" and w["pci"]["device"] == "0x4001"
        assert [(g,p,m) for g,p,m in proc_rows if p == pid] == [(gpu,pid,w["gpu_process"]["gpu_memory_mib"])]
        assert [(g,p) for g,p,_ in proc_rows if g == gpu] == [(gpu,pid)]
        assert w["linux_session"] == s["server_pid"] and int(w["status"]["Pid"]) == int(w["status"]["Tgid"]) == pid
        assert int(w["start_ticks"]) > 0 and any(int(t["Pid"]) == pid for t in w["threads"])
        masks = Counter()
        last_cpus = Counter()
        for t in w["threads"]:
            assert int(t["Tgid"]) == pid and t["last_cpu"] in range(128) and int(t["start_ticks"]) > 0
            cpu, mem = t["Cpus_allowed_list"], t["Mems_allowed_list"]
            masks[f"cpu={cpu};mem={mem}"] += 1
            last_cpus[t["last_cpu"]] += 1
            if (cpu,mem) != ("0-127","0-1"):
                tids_different.append({"rank":rank,"tid":int(t["Pid"]),"cpu_list":cpu,"mem_list":mem})
        worker_out.append({"rank":rank,"pid":pid,"gpu":gpu,"bdf":PCI[gpu],"numa_node":gpu//2,
                           "gpu_memory_mib":w["gpu_process"]["gpu_memory_mib"],"start_ticks":w["start_ticks"],
                           "layers":w["layer_count"],"attention_sha256":SHA, "backend_sha256":r["backend_sha256"],
                           "leader_allowed_cpu_list":w["status"]["Cpus_allowed_list"],"leader_allowed_mem_list":w["status"]["Mems_allowed_list"],
                           "startup_sha256":w["startup_sha256"],"thread_count":len(w["threads"]),
                           "thread_affinity_counts":masks,"tid_last_cpu_counts":last_cpus,
                           "vanished_tids":w["vanished_tids_during_snapshot"],"numa_maps":numa(w["numa_maps"])})
    assert tids_different == s["affinity_differences"]
    return {"file_sha256":digest(path.read_bytes()), "started_utc":s["started_utc"],"finished_utc":s["finished_utc"],
            "selected_links":s["selected_links"],"server_pid":s["server_pid"],"workers":worker_out,
            "observed_nondefault_affinity_count":len(tids_different)}


def startup_logs(arm, workers):
    evidence = defaultdict(list)
    values = set()
    identities = {w["pid"]:w["rank"] for w in workers}
    files = {}
    for name in ("stdout.log", "stderr.log"):
        path = arm / "server" / name
        files[name] = digest(path.read_bytes())
        for i,l in enumerate(lines(path),1):
            raw = re.sub(r"\x1b\[[\d;]*[A-Za-z]", "", l)
            values.update(re.findall(r"\bdisable_custom_all_reduce\s*=\s*(True|False)",raw))
            for typ, pattern in {
                    "collective_vendor_library":r"Found mccl from library ",
                    "collective_compatibility_version":r"vLLM is using nccl==",
                    "model_weight_allocation":r"Model loading took [\d.]+ GiB memory",
                    "available_kv_memory":r"Available KV cache memory:",
                    "engine_kv_capacity":r"GPU KV cache size: .*?Maximum concurrency",
                    "all_reduce_implementation_selection":r"Using \[.*?\] all-reduce|custom all.reduce is disabled",
                    "compile_cache_directory":r"Using cache directory: ",
                    "aot_load":r"Directly load AOT compilation from path",
                    "aot_save":r"Saving AOT|Save.*?AOT compilation|Saved AOT",
                    "compiled_range_hit":r"Directly load the compiled graph\(s\) for compile range",
                    "compiled_range_build":r"Compil(?:e|ed|ing) (?:a |the )?graph for compile range|Compiling a graph for",
                    "compile_time":r"torch.compile took|torch.compile time|Compiling a graph for.* took",
                    "actual_graph_pool":r"CUDA graph pool memory: .*?\(actual\)",
                    "graph_capture_finished":r"Graph capturing finished"}.items():
                m=re.search(pattern,raw,re.I)
                if not m or len(raw)>1500:
                    continue
                worker=re.search(r"\(Worker(?:_TP(\d+))? pid=(\d+)\)",raw)
                pid=int(worker[2]) if worker else None
                rank=identities.get(pid)
                if worker and worker[1] is not None:
                    assert rank == int(worker[1]), (typ,pid,rank)
                evidence[typ].append({"file":name,"line":i,"rank_from_provenance":rank,"log":raw})
    assert len(values)==1, "Ambiguous or missing disable_custom_all_reduce setting"
    observed = {k:sorted({row["rank_from_provenance"] for row in evidence[k] if row["rank_from_provenance"] is not None})
                for k in ("actual_graph_pool","graph_capture_finished","aot_load","aot_save","compiled_range_hit","compiled_range_build")}
    return {"sha256":files,"disable_custom_all_reduce":values.pop()=="True","observed_ranks":observed,"evidence":dict(evidence)}


def command(arm, pair):
    t = (arm/"server/command.sh").read_bytes()
    source = t.decode().splitlines(keepends=True)
    index, = [n for n,l in enumerate(source) if l.startswith("export CUDA_VISIBLE_DEVICES=")]
    assert shlex.split(source[index].strip()) == ["export",f"CUDA_VISIBLE_DEVICES={pair[0]},{pair[1]}"]
    source[index] = "export CUDA_VISIBLE_DEVICES=<pair>\n"
    launch, = [shlex.split(l) for l in source if l.startswith("exec ")]
    assert launch[:4] == ["exec","vllm","serve","/data/models/gemma-4-31B-it"]
    for option,value in {"--tensor-parallel-size":"2","--max-model-len":"8448","--max-num-batched-tokens":"2048",
                         "--dtype":"bfloat16","--max-num-seqs":"4","--gpu-memory-utilization":"0.85",
                         "--attention-backend":"TRITON_ATTN","--worker-cls":"serving_worker.ServingWorker"}.items():
        assert launch[launch.index(option)+1]==value
    assert json.loads(launch[launch.index("--compilation-config")+1]) == {
        "mode":3,"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,2,4],"max_cudagraph_capture_size":4}
    return {"sha256":digest(t),"sha256_masking_only_device_line":digest("".join(source).encode()),"argv":launch}


def release(arm, port):
    f=arm/"release.json"
    r=get(f)
    assert all(r[k] is True for k in ("ok","released"))
    assert r["stop"]["returncode"]==0 and r["port"]==port and r["gpu_ordinals"]==[0,1,2,3]
    s=r["samples"][-1]
    assert s["port_available"] and s["no_gpu_processes"] and s["mx_smi"]["returncode"]==0 and empty_smi(s["mx_smi"]["stdout"])
    assert empty_smi((arm/"before-process.txt").read_text())
    return {"sha256":digest(f.read_bytes()),"port":port,"all_four_gpus_empty":True,
            "finished_utc":r["finished_utc"],"elapsed_s":r["elapsed_s"]}


def cache_metrics(arm):
    paths=sorted((arm/"client").glob("*/*.prom.gz"))
    assert len(paths)==16
    summary=[]
    for path in paths:
        raw=path.read_bytes()
        values=gzip.decompress(raw).decode().splitlines()
        config,=[l for l in values if l.startswith("vllm:cache_config_info{")]
        labels=dict(re.findall(r'(\w+)="([^"]*)"',config))
        preempt,=[float(l.rsplit(maxsplit=1)[-1]) for l in values if l.startswith("vllm:num_preemptions_total{")]
        summary.append({"path":path.relative_to(arm).as_posix(),"sha256":digest(raw),
                        "num_gpu_blocks":int(labels["num_gpu_blocks"]),"manager_base_block_size":int(labels["block_size"]),
                        "explicit_kv_cache_memory_bytes":labels["kv_cache_memory_bytes"],"preemptions_total":preempt})
    assert len({s["num_gpu_blocks"] for s in summary})==1
    return summary


def main(root):
    assert lines(root/"pair-order.txt") == list(PAIRS) and lines(root/"status") == ["0"]
    assert lines(root/"source-commit.txt") == [COMMIT] and not (root/"source-status.txt").read_bytes().strip()
    src={}
    for l in lines(root/"source.sha256"):
        h, path=l.split(maxsplit=1); rel = path.split("/source/",1)[1]; f=root/"source"/rel
        assert digest(f.read_bytes())==h and rel not in src
        src[rel]=h
    assert len(src)==17 and {p.relative_to(root/"source").as_posix() for p in (root/"source").rglob("*") if p.is_file()}==set(src)
    module=root/"modules/baseline/triton_unified_attention.py"
    assert digest(module.read_bytes()) == SHA == get(root/"modules/manifest.json")["modules"]["baseline"]
    host=get(root/"host-policy.json")
    assert host["driver_cpus"] == list(range(128))
    pairs={}; pids=[]; cmd_digests=set(); backends=set()
    for pair in PAIRS:
        arm=root/pair
        c=command(arm,pair);cmd_digests.add(c["sha256_masking_only_device_line"])
        pre,post=[evidence_snapshot(arm,k,pair) for k in ("before","after")]
        signatures=lambda s:[(w["pid"],w["rank"],w["gpu"],w["bdf"],w["start_ticks"],w["startup_sha256"]) for w in s["workers"]]
        assert signatures(pre)==signatures(post)
        assert ts(pre["finished_utc"])<ts(post["started_utc"])
        logs=startup_logs(arm,pre["workers"])
        assert logs["disable_custom_all_reduce"] is True
        for typ, phrase in (("collective_vendor_library","libmccl.so"),("collective_compatibility_version","nccl==2.16.5"),
                            ("all_reduce_implementation_selection","Using ['PYNCCL'] all-reduce backends (in dispatch order) for group 'tp:0'")):
            assert any(phrase in row["log"] for row in logs["evidence"][typ])
        pids.extend(w["pid"] for w in pre["workers"])
        backends.update(w["backend_sha256"] for w in pre["workers"])
        port=int(c["argv"][c["argv"].index("--port")+1])
        rel=release(arm,port)
        pairs[pair]={"command":c,"before":pre,"after":post,"runtime_logs":logs,"release":rel,
                     "metrics_snapshots":cache_metrics(arm)}
    assert len(cmd_digests)==len(backends)==1 and len(set(pids))==8
    fractions=[]
    for evidence in pairs.values():
        for w in evidence["after"]["workers"]:
            kib=w["numa_maps"]["resident_kib_by_node_where_kernelpagesize_reported"]
            fractions.append(kib["1"]/sum(kib.values()))
    return {"source_commit":COMMIT,"attention_sha256":SHA,"backend_sha256":backends.pop(),"frozen_sources":src,
            "identical_commands_except_devices":True,"eight_distinct_worker_pids":True,"run_id":lines(root/"run-id.txt")[0],
            "host_cpuset":host["cpuset"],"driver_cpu_count":len(host["driver_cpus"]),"pairs":pairs,
            "after_node1_fraction_range_across_individual_workers": [min(fractions),max(fractions)],
            "scope":"NUMA page counts belong to individual PID snapshots; shared pages are not aggregated across ranks. Runtime all-reduce logs identify initialization or selection, not measured wire traffic."}


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run",type=Path);ap.add_argument("--out",required=True,type=Path)
    a=ap.parse_args()
    result=main(a.run)
    with a.out.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(result,f,indent=2);f.write("\n")
