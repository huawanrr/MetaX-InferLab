"""Check each long-quality launch and compare the actual xcore1000 instruction bytes, offline."""
import argparse
import base64
from collections import Counter
import gzip
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import window_service_cache as evidence


def member(archive, name):
    entry = archive.getmember(str(name))
    if not entry.isfile() or entry.size > 64 * 1024**2:
        raise ValueError(f"Unexpected member {name}")
    return archive.extractfile(entry).read()


def quality_evidence(arm, name, desc, owners):
    # The public service archive preserves the sample IDs and source hashes while omitting article token streams.
    samples = evidence.read(arm.parent/"wikitext-input-provenance.json")["documents"]
    manifest = evidence.read(arm/"long-quality/manifest.json")
    ids = [s["sample"] for s in samples]
    evidence.require(ids == [0,5,9,14] and len(set(manifest["tags"]))==4 and
                     manifest["arm"]==(evidence.CONTROL if name=="baseline" else name), "Unexpected document or arm identity")
    full, observed, receipts = {}, set(), []
    for sample, tag in zip(ids, manifest["tags"], strict=True):
        for rank, owner in owners.items():
            path = arm/"long-quality"/f"doc-{sample}"/f"rank-{rank}.jsonl.gz"
            packed=path.read_bytes()
            raw=gzip.decompress(packed)
            evidence.require(raw == (arm/"quality-trace"/tag/f"rank-{rank}.jsonl").read_bytes(), "Worker and client copies differ")
            begin,*calls,end = [json.loads(line) for line in raw.splitlines()]
            evidence.require(begin["kind"]=="begin" and end["kind"]=="end" and end["summary"]["errors"]==0
                             and all((r["rank"],r["pid"],r["tag"],r["source_sha256"])==(rank,owner["pid"],tag,evidence.SOURCE[name])
                                     for r in [begin,*calls,end]), "Trace provenance differs")
            counts, layers = Counter(), {}
            for row in calls:
                dim, q, k = row["head_dim"],row["max_q"],row["max_k"]
                for launch in row["launches"]:
                    digest=launch["compiled_hash"]
                    observed.add((rank,dim,digest))
                    if q!=2048:
                        continue
                    spec=digest,launch["compiled"]
                    expected = (4,3 if name=="baseline" else 1) if dim==256 else (8,1)
                    evidence.require((spec[1]["num_warps"],spec[1]["num_stages"])==expected, "Unexpected actual warp/stage setting")
                    evidence.require(row["num_seqs"]==1 and len(row["launches"])==1 and full.setdefault((rank,dim),spec)==spec,
                                     "Unexpected executable or query count within a Prefill group")
                    counts[k,dim]+=1
                    layers.setdefault((k,dim),set()).add(row["layer"])
            evidence.require(counts=={(k,d):n for k in (2048,4096) for d,n in ((256,50),(512,10))} and
                             all(layers[2048,d]==layers[4096,d] and len(layers[2048,d])==n for d,n in ((256,50),(512,10)))
                             and layers[2048,256] | layers[2048,512]==set(owner["layers"]), "Incomplete Prefill layer coverage")
            receipts.append({"rank":rank,"doc":sample,"tag":tag,"file":path.relative_to(arm).as_posix(),
                             "gzip_sha256":evidence.sha(packed),"jsonl_sha256":evidence.sha(raw)})
    evidence.require(receipts==desc["quality_inputs"],"Raw quality files differ from the service export")
    return full,observed,receipts


def verify(raw, packed, manifest, micro_root):
    result = {"arms": {}, "paired": []}
    window_micro = evidence.read(micro_root/"window-tuning"/evidence.CANDIDATE/"compiled-text.json")
    global_micro = evidence.read(micro_root/"warps8-codegen/summary.json")["variants"][evidence.CONTROL]
    with tarfile.open(packed, "r:gz") as bundle, tarfile.open(micro_root/"micro-warps8-q2048/compiled-cache.tar.gz") as global_bundle:
        global_bytes = member(global_bundle, f"{global_micro['compiled_hash']}/{evidence.KERNEL}.mcfatbin")
        global_text, global_elf = evidence.machine(global_bytes)
        evidence.require(global_elf["text_sha256"] == global_micro["elf_text"]["sha256"], "Published H512 micro reference changed")
        paired = {}
        for name, source in evidence.SOURCE.items():
            arm, desc = raw/name, manifest["arms"][name]
            owners = {i:evidence.read(arm/"provenance"/f"rank-{i}.json") for i in range(4)}
            evidence.require(all(p["source_sha256"] == source and p["rank"] == i and
                                 evidence.sha((arm/"provenance"/f"rank-{i}.json").read_bytes()) == desc["provenance_sha256"][str(i)]
                                 for i,p in owners.items()), "Worker source/provenance differs")
            log = (arm/"server/stdout.log").read_bytes()
            locations = evidence.aot_paths(log, owners)
            evidence.require(evidence.sha(log) == desc["startup_log_sha256"] and
                             {str(k):v for k,v in locations.items()} == desc["aot_log_lines"], "Worker startup evidence differs")
            evidence.require(evidence.sha((arm/"release.json").read_bytes()) == desc["release_sha256"] and
                             evidence.read(arm/"release.json")["ok"], "Worker release evidence differs")
            found, expected, inputs = quality_evidence(arm, name, desc, owners)
            records = desc["kernels"]
            evidence.require(len(records)==len(expected) and {(x["rank"],x["head_dim"],x["compiled_hash"]) for x in records}==expected,
                             "Artifact set differs from raw rank launches")
            window_ref = window_micro["variants"][name]
            w_hash = window_ref["compiled_hash"]
            w_bytes = member(bundle, f"micro-window/{w_hash}/{evidence.KERNEL}.mcfatbin")
            w_text, w_elf = evidence.machine(w_bytes)
            evidence.require(w_elf["container_sha256"] == window_ref["mcfatbin_sha256"] and
                             w_elf["text_sha256"] == window_ref["elf_text_sha256"], "Published H256 micro reference changed")
            out = []
            for row in records:
                rank, dim, h = row["rank"], row["head_dim"], row["compiled_hash"]
                root = PurePosixPath(locations[rank][0]["model_path"]).parent.parent
                key = base64.b32encode(bytes.fromhex(h)).decode().rstrip("=")
                source_directory = PurePosixPath(row["source_directory"].replace("\\", "/"))
                evidence.require(row["base32_key"] == key and source_directory == root/"inductor_cache"/"triton"/str(rank)/key,
                                 "Artifact source does not resolve below this worker's AOT root")
                directory = row["output_directory"]
                for file, receipt in row["members"].items():
                    data = member(bundle,f"{directory}/{file}")
                    evidence.require(len(data)==receipt["bytes"] and evidence.sha(data)==receipt["sha256"],f"Artifact changed: {file}")
                binary = member(bundle,f"{directory}/{row['binary']}")
                run_text, run_elf = evidence.machine(binary)
                evidence.require(all(row[k] == v for k,v in run_elf.items()) and
                                 member(bundle,f"{directory}/xcore1000.text.bin")==run_text, "Runtime target .text differs")
                metadata=json.loads(member(bundle,f"{directory}/{evidence.KERNEL}.json"))
                evidence.require(metadata["hash"] == h and all(metadata[k]==v for k,v in row["compiler"].items()),"Compiler metadata differs")
                if row["scope"] != "full_prefill":
                    continue
                evidence.require(found[rank,dim]==(h,row["compiler"]),"Raw launch does not match this executable")
                micro_text, micro_elf, micro_hash = (w_text,w_elf,w_hash) if dim==256 else (global_text,global_elf,global_micro["compiled_hash"])
                out.append({"rank":rank,"pid":row["pid"],"head_dim":dim,"compiled":row["compiler"],"runtime_hash":h,
                            "micro_hash":micro_hash,"compiled_hash_equal":h==micro_hash,"text_equal":run_text==micro_text,
                            "runtime_target":run_elf,"micro_target":micro_elf})
                paired[rank,dim,name] = h,run_text
            result["arms"][name] = {"source_sha256":source,"rank_documents":len(inputs),"compiled_full_prefill":out}
        for rank in range(4):
            for dim in (256,512):
                left, right = [paired[rank,dim,n] for n in evidence.SOURCE]
                result["paired"].append({"rank":rank,"head_dim":dim,"compiled_hash_equal":left[0]==right[0],"text_equal":left[1]==right[1]})
    return result


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--service",type=Path,default=HERE.parent/"serving-window-stage1")
    cli.add_argument("--write",type=Path,help="Write a new report instead of comparing to summary.json")
    args=cli.parse_args()
    artifact=HERE/"runtime-codegen.tar.gz"
    acquisition=evidence.read(HERE/"acquisition.json")
    evidence.require(evidence.sha(artifact.read_bytes()) == acquisition["public_archive"]["sha256"], "Public archive changed")
    evidence.require(evidence.sha((HERE/"window_service_cache.py").read_bytes())==acquisition["exporter_sha256"],
                     "The successful exporter source differs from the service snapshot")
    manifest=HERE/"export-manifest.json"
    evidence.require(evidence.sha(manifest.read_bytes())==acquisition["export_manifest_sha256"],"Export manifest changed")
    result=verify(args.service,artifact,evidence.read(manifest),HERE.parent)
    if args.write:
        evidence.save(args.write,result)
    else:
        evidence.require(result == evidence.read(HERE/"summary.json"),"Summary differs from raw evidence")
    print("All rank records, AOT roots and actual runtime/micro .text comparisons verified.")
