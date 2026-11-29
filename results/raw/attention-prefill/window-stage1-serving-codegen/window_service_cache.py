"""Collect exactly the two Prefill executables observed in each rank of a completed stage1 A/B."""
import argparse
import base64
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import struct
import tarfile

CANDIDATE = "window_stage1_q2048"
CONTROL = "warps8_q2048"
SOURCE = {"baseline": "d3e60b5b8fdf9002e5ed6f9cdf08950b5253c5a0ae5083f7174af5a8a2e2063b",
          CANDIDATE: "26efa2bd6370bf968b51d69b90a5353b4fedd4df426a2b1bcb75308a5221275d"}
KERNEL = "kernel_unified_attention"
SHA = re.compile(r"[0-9a-f]{64}")
PATH_LINE = re.compile(r"\(Worker_TP(\d+) pid=(\d+)\)[^\n]*?\b(Directly load AOT compilation from path|saved AOT compiled function to)\s+(\S+)")


def require(test, message):
    if not test:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write("\n")


def machine(blob):
    magic = b"__CLANG_OFFLOAD_BUNDLE__"
    if blob.startswith(magic):
        count, = struct.unpack_from("<Q", blob, len(magic))
        cursor, matches = len(magic) + 8, []
        for _ in range(count):
            off, size, n = struct.unpack_from("<QQQ", blob, cursor)
            cursor += 24
            name = blob[cursor:cursor+n]
            cursor += n
            if name == b"maca-mxc-metax-macahca--xcore1000":
                require(off+size <= len(blob), "Truncated device bundle")
                matches.append(blob[off:off+size])
        require(len(matches) == 1, "Expected one xcore1000 ELF")
        elf = matches[0]
    else:
        elf = blob
    require(elf.startswith(b"\x7fELF\x02\x01"), "Expected little-endian ELF64")
    off, = struct.unpack_from("<Q", elf, 40)
    step, count, names_index = struct.unpack_from("<HHH", elf, 58)
    require(step >= 64 and 0 < count and names_index < count and off+step*count <= len(elf), "Malformed ELF sections")
    rows = [struct.unpack_from("<IIQQQQIIQQ", elf, off+step*i) for i in range(count)]
    names = rows[names_index]
    strings = elf[names[4]:names[4]+names[5]]
    text = [r for r in rows if strings[r[0]:].split(b"\0",1)[0] == b".text"]
    require(len(text) == 1 and text[0][5] > 0 and text[0][4]+text[0][5] <= len(elf), "Missing ELF .text")
    section = elf[text[0][4]:text[0][4]+text[0][5]]
    return section, {"container_sha256": sha(blob), "elf_sha256": sha(elf), "text_sha256": sha(section),
                     "text_bytes": len(section)}


def aot_paths(raw, workers):
    text = re.sub(r"\x1b\[[0-9;]*m", "", raw.decode("utf-8", errors="replace"))
    hits = defaultdict(list)
    for number, line in enumerate(text.splitlines(), 1):
        m = PATH_LINE.search(line)
        if not m:
            continue
        rank, pid = map(int, m.group(1, 2))
        require(rank in workers and pid == workers[rank]["pid"], f"AOT log PID/rank differs on line {number}")
        path = PurePosixPath(m[4])
        require(path.is_absolute() and ".." not in path.parts and len(path.parts) >= 5
                and path.parts[-2:] == (f"rank_{rank}_0", "model") and path.parts[-4] == "torch_aot_compile"
                and SHA.fullmatch(path.parts[-3]), "Unrecognized rank AOT model path")
        hits[rank].append({"startup_operation": m[3], "model_path": str(path), "line": number, "log_text": line})
    require(set(hits) == set(range(4)) and all(len({x["model_path"] for x in rows}) == 1 for rows in hits.values()),
            "Missing or ambiguous rank AOT identity")
    return hits


def document_hashes(arm, name, workers):
    quality = arm/"long-quality"
    manifest = read(quality/"manifest.json")
    tags = manifest["tags"]
    samples = json.loads(gzip.decompress((quality/"samples.json.gz").read_bytes()))["documents"]
    docs = [s["sample"] for s in samples]
    require(len(docs) == len(set(docs)) == 4 and all(type(d) is int and d >= 0 for d in docs)
            and {p.name for p in quality.glob("doc-*") if p.is_dir()} == {f"doc-{d}" for d in docs},
            "Frozen sample IDs do not match quality document directories")
    require(manifest["arm"] == (CONTROL if name == "baseline" else name) and manifest["source_sha256"] == SOURCE[name]
            and len(tags) == len(set(tags)) == 4 and all(re.fullmatch(r"windowq-[0-9a-f]{32}", t) for t in tags),
            "Unexpected long quality manifest")
    found, others = defaultdict(dict), defaultdict(dict)
    inputs = []
    for doc, tag in zip(docs, tags, strict=True):
        for rank, owner in workers.items():
            path = quality/f"doc-{doc}"/f"rank-{rank}.jsonl.gz"
            packed = path.read_bytes()
            raw = gzip.decompress(packed)
            begin, *rows, end = [json.loads(line) for line in raw.splitlines()]
            require(begin["kind"] == "begin" and end["kind"] == "end" and end["summary"]["errors"] == 0
                    and set(begin["layers"]) == set(owner["layers"])
                    and all((r["rank"],r["pid"],r["tag"],r["source_sha256"]) ==
                            (rank,owner["pid"],tag,SOURCE[name]) for r in [begin,*rows,end]), "Quality identity mismatch")
            per_group = defaultdict(set)
            counts = Counter()
            for ix, row in enumerate(rows, 1):
                require(row["call"] == ix and row["kind"] == "call" and "error" not in row, "Failed worker call")
                if row["max_q"] != 2048:
                    for launch in row["launches"]:
                        dim, h, meta = row["head_dim"], launch["compiled_hash"], launch["compiled"]
                        require(dim in (256,512) and SHA.fullmatch(h) and launch["kwargs"]["HEAD_SIZE"] == dim,
                                "Unexpected other quality launch")
                        entry = others[rank].setdefault((dim,h), {"compiler":meta, "shapes":Counter()})
                        require(entry["compiler"] == meta,"Compiler metadata changed for one non-prefill hash")
                        entry["shapes"][f"q{row['max_q']}-k{row['max_k']}"] += 1
                    continue
                dim, kv = row["head_dim"], row["max_k"]
                require(dim in (256,512) and kv in (2048,4096) and row["num_seqs"] == len(row["launches"]) == 1,
                        "Unexpected full chunk")
                e, = row["launches"]
                h, meta = e["compiled_hash"], e["compiled"]
                stages = 3 if name == "baseline" and dim == 256 else 1
                warps = 4 if dim == 256 else 8
                require(SHA.fullmatch(h) and (meta["num_warps"],meta["num_stages"],meta["num_ctas"]) == (warps,stages,1)
                        and e["kwargs"]["HEAD_SIZE"] == dim and e["kwargs"]["IS_3D"] is False,
                        "Unexpected observed compiler specialization")
                if dim in found[rank]:
                    require(found[rank][dim] == (h,meta), "Observed multiple executables/resource layouts for one head size")
                found[rank][dim] = h,meta
                counts[kv,dim] += 1
                per_group[kv,dim].add(row["layer"])
            require(counts == {(k,d): n for k in (2048,4096) for d,n in ((256,50),(512,10))}
                    and all(len(per_group[key]) == n for key,n in counts.items())
                    and all(per_group[2048,d] == per_group[4096,d] for d in (256,512))
                    and per_group[2048,256] | per_group[2048,512] == set(owner["layers"]), "Incomplete chunk/layer coverage")
            end_hashes = {h for g in end["summary"]["groups"] for h in g["compiled_hashes"]}
            raw_hashes = {e["compiled_hash"] for r in rows for e in r["launches"]}
            require(end_hashes == raw_hashes, "End summary and observed executable hashes disagree")
            inputs.append({"rank":rank,"doc":doc,"tag":tag,"file":path.relative_to(arm).as_posix(),
                           "gzip_sha256":sha(packed),"jsonl_sha256":sha(raw)})
    return found, others, inputs


def collect(args):
    run, out = args.run_dir, args.out
    require((run/"status").is_file(), "Driver has not exited")
    module_manifest = read(run/"modules"/"manifest.json")
    require(module_manifest["modules"] == SOURCE and module_manifest["candidate"] == CANDIDATE and
            module_manifest["baseline_variant"] == CONTROL, "Wrong paired run")
    result = {"scope":"Full 2048-token Prefill only, both 4K chunks of four natural texts, separately per TP rank.",
              "run":str(run), "driver_status":int((run/"status").read_text()), "arms":{}}
    for name in SOURCE:
        release = read(run/name/"release.json")
        require(release["ok"] is True and release["released"] is True, f"{name} has not released resources")
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, out/"exporter.py")
    for name in SOURCE:
        arm = run/name
        prov = {i: arm/"provenance"/f"rank-{i}.json" for i in range(4)}
        workers = {i: read(p) for i,p in prov.items()}
        require(all(p["source_sha256"] == SOURCE[name] and p["rank"] == i and len(set(p["layers"])) == 60
                    for i,p in workers.items()) and len({p["pid"] for p in workers.values()}) == 4, "Bad startup provenance")
        raw = (arm/"server"/"stdout.log").read_bytes()
        hits = aot_paths(raw, workers)
        observed, others, inputs = document_hashes(arm,name,workers)
        rows = []
        for rank in range(4):
            model = PurePosixPath(hits[rank][0]["model_path"])
            root = Path(str(model.parent.parent))
            observed_hashes = {(dim,h):("full_prefill",meta) for dim,(h,meta) in observed[rank].items()}
            for key, entry in others[rank].items():
                if key in observed_hashes:
                    require(observed_hashes[key][1] == entry["compiler"], "Resource change at same hash")
                else:
                    observed_hashes[key] = "other_observed",entry["compiler"]
            for (dim,h),(scope,expected) in sorted(observed_hashes.items()):
                key = base64.b32encode(bytes.fromhex(h)).decode().rstrip("=")
                cache = root/"inductor_cache"/"triton"/str(rank)/key
                require(cache.is_dir(), f"Exact rank-qualified AOT cache not found: {cache}")
                target = out/name/f"rank-{rank}"/f"h{dim}-{h}"
                target.mkdir(parents=True)
                members = {}
                for src in sorted(cache.iterdir()):
                    require(src.is_file() and not src.is_symlink() and src.stat().st_size <= 64*1024**2,
                            f"Unexpected entry in exact cache {src}")
                    data = src.read_bytes()
                    (target/src.name).write_bytes(data)
                    members[src.name] = {"sha256":sha(data),"bytes":len(data)}
                meta = read(target/(KERNEL+".json"))
                require(meta["hash"] == h and meta["name"] == KERNEL and meta["target"]["backend"] == "maca"
                        and all(meta[k] == v for k,v in expected.items()), "On-disk metadata differs from worker")
                bundle = target/(KERNEL+".mcfatbin")
                if not bundle.is_file():
                    bundle = target/(KERNEL+".cubin")
                section, identity = machine(bundle.read_bytes())
                raw_text = target/"xcore1000.text.bin"
                with raw_text.open("xb") as stream:
                    stream.write(section)
                rows.append({"rank":rank,"pid":workers[rank]["pid"],"head_dim":dim,"compiled_hash":h,"scope":scope,
                             "other_observed_shapes":others[rank].get((dim,h),{}).get("shapes",{}),
                             "compiler":expected,"base32_key":key,"source_directory":str(cache),
                             "output_directory":target.relative_to(out).as_posix(),"binary":bundle.name,
                             "members":members,**identity})
        result["arms"][name] = {"startup_log_sha256":sha(raw), "release_sha256":sha((arm/"release.json").read_bytes()),
                                "provenance_sha256":{i:sha(p.read_bytes()) for i,p in prov.items()},
                                "attention_source_sha256":SOURCE[name],"aot_log_lines":hits,"quality_inputs":inputs,"kernels":rows}
    save(out/"manifest.json",result)
    print("Exported",sum(len(a["kernels"]) for a in result["arms"].values()),
          "rank-qualified records. SHA256",sha((out/"manifest.json").read_bytes()))


def micro_binary(archive, suffix):
    with tarfile.open(archive, "r:*") as tf:
        match = [p for p in tf if p.isfile() and (p.name == suffix or p.name.endswith("/"+suffix))]
        require(len(match) == 1, f"No unique micro binary {suffix} in {archive}")
        return machine(tf.extractfile(match[0]).read())[1]


def compare(args):
    manifest = read(args.export_dir/"manifest.json")
    base = args.repo/"results/raw/attention-prefill"
    window_path = base/"window-tuning"/CANDIDATE/"compiled-text.json"
    windows = read(window_path)["variants"]
    global_path = base/"warps8-codegen/summary.json"
    global_ref = read(global_path)["variants"][CONTROL]
    refs = {"inputs": {str(p.relative_to(args.repo)):sha(p.read_bytes()) for p in (window_path,global_path)}}
    win_tar = args.window_micro_tar
    if win_tar:
        archive_index = window_path.parent/"package-index.json"
        require(sha(win_tar.read_bytes()) == read(archive_index)["archive_sha256"], "Window micro tar SHA mismatch")
        refs["inputs"][win_tar.name] = sha(win_tar.read_bytes())
    global_tar = base/"micro-warps8-q2048/compiled-cache.tar.gz"
    refs["inputs"][str(global_tar.relative_to(args.repo))] = sha(global_tar.read_bytes())
    gh = global_ref["compiled_hash"]
    actual = micro_binary(global_tar, f"{gh}/{KERNEL}.mcfatbin")
    require(actual["text_sha256"] == global_ref["elf_text"]["sha256"], "Global micro .text identity mismatch")
    refs["global"] = {"compiled_hash":gh, **actual}
    results = []
    for name in SOURCE:
        w = windows[name]
        wh = w["compiled_hash"]
        if win_tar:
            actual = micro_binary(win_tar, f"measurements/compiler-cache/{wh}/{KERNEL}.mcfatbin")
            require(actual["text_sha256"] == w["elf_text_sha256"] and actual["container_sha256"] == w["mcfatbin_sha256"],
                    "Window micro .text identity mismatch")
        refs[name] = {"compiled_hash":wh,"text_sha256":w["elf_text_sha256"],"text_bytes":w["elf_text_bytes"],
                      "verified_against_micro_tar":bool(win_tar)}
        records = manifest["arms"][name]["kernels"]
        full = [r for r in records if r["scope"] == "full_prefill"]
        require({(r["rank"],r["head_dim"]) for r in full} == {(i,d) for i in range(4) for d in (256,512)}
                and len(full) == 8,"Incomplete export")
        for row in records:
            cache = args.export_dir/row["output_directory"]
            for member, check in row["members"].items():
                require(sha((cache/member).read_bytes()) == check["sha256"], f"Export changed: {member}")
            section, binary = machine((cache/row["binary"]).read_bytes())
            require(section == (cache/"xcore1000.text.bin").read_bytes() and all(row[k]==v for k,v in binary.items()),
                    "Export executable changed")
            if row["scope"] != "full_prefill":
                continue
            g = refs[name] if row["head_dim"] == 256 else refs["global"]
            results.append({"arm":name,"rank":row["rank"],"head_dim":row["head_dim"],"runtime_hash":row["compiled_hash"],
                            "micro_hash":g["compiled_hash"],"compiled_hash_equal":g["compiled_hash"]==row["compiled_hash"],
                            "runtime_text_sha256":binary["text_sha256"],"micro_text_sha256":g["text_sha256"],
                            "text_equal":g["text_sha256"]==binary["text_sha256"]})
    pairs = []
    for rank in range(4):
        for dim in (256,512):
            a,b = [next(x for x in results if (x["arm"],x["rank"],x["head_dim"])==(name,rank,dim)) for name in SOURCE]
            pairs.append({"rank":rank,"head_dim":dim,"compiled_hash_equal":a["runtime_hash"]==b["runtime_hash"],
                          "text_equal":a["runtime_text_sha256"]==b["runtime_text_sha256"]})
    save(args.out, {"export_manifest_sha256":sha((args.export_dir/"manifest.json").read_bytes()),
                    "micro_references":refs,"service_vs_micro":results,"service_arm_pairs":pairs})
    print("Verified 16 binaries; paired instruction comparisons saved to",args.out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(required=True)
    c = modes.add_parser("collect", help="Run on the service host after both arms were released")
    c.add_argument("--run-dir",required=True,type=Path)
    c.add_argument("--out",required=True,type=Path,help="Fresh output directory")
    c.set_defaults(fn=collect)
    v = modes.add_parser("compare", help="Run offline on the transferred export and frozen micro references")
    v.add_argument("--export-dir",required=True,type=Path)
    v.add_argument("--repo",required=True,type=Path)
    v.add_argument("--window-micro-tar",type=Path,help="Verify window micro ELF bytes against its frozen extraction index")
    v.add_argument("--out",required=True,type=Path,help="Fresh report file")
    v.set_defaults(fn=compare)
    args = cli.parse_args()
    args.fn(args)
