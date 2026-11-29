"""Join observed worker launches to their compiler artifacts and compare the xcore1000 executables."""
from collections import defaultdict
import base64
import hashlib
import json
from pathlib import Path
import re
import runpy
import struct
import sys
import tarfile


HERE = Path(__file__).resolve().parent
MICRO = HERE.parent / "micro-warps8-q2048"
ELF = runpy.run_path(str(HERE.parent / "runtime-analysis/verify.py"))
SOURCE = "d3e60b5b8fdf9002e5ed6f9cdf08950b5253c5a0ae5083f7174af5a8a2e2063b"
MODEL = "gemma-4-31B-it"
FILENAME = "kernel_unified_attention"
EXTENSIONS = ("json", "ttgir", "llir", "mcfatbin")
msgpack = runpy.run_path(str(HERE.parent / "warps8-codegen/verify.py"))["msgpack"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def compiler_files(archive, prefix):
    return {ext: archive.extractfile(f"{prefix}/{FILENAME}.{ext}").read() for ext in EXTENSIONS}


def describe(files):
    m = json.loads(files["json"])
    elf = ELF["executable"](files["mcfatbin"])
    sections = ELF["sections"](elf)
    note = sections[".note"]
    ns, ds, typ = struct.unpack_from("<III", note)
    start = 12 + (ns + 3) // 4 * 4
    assert typ == 48 and note[12:12+ns] == b"MetaX\0"
    kernel, = msgpack.unpackb(note[start:start+ds], raw=False)["macahca.kernels"]
    assert kernel[".name"] == FILENAME
    return {"compiled_hash": m["hash"], "compiler": {k: m[k] for k in ("num_warps", "num_stages", "num_ctas", "shared")},
            "sha256": {ext: sha(data) for ext, data in files.items()},
            "xcore1000_elf": {"bytes": len(elf), "sha256": sha(elf)},
            "elf_text": {"bytes": len(sections[".text"]), "sha256": sha(sections[".text"])},
            "note_fields": {k: kernel[k] for k in (".private_memory_size", ".mtreg_count", ".streg_count", ".max_block_size")}}


def observed(archive, service):
    manifest = json.load(archive.extractfile("long-quality/manifest.json"))
    assert manifest["model"] == MODEL and manifest["arm"] == "warps8_q2048"
    assert [r["sample"] for r in manifest["requests"]] == [0, 5, 9, 14]
    assert len({r["request_id"] for r in manifest["requests"]}) == 4
    receipts = []
    pids = set()
    for rank in range(4):
        prov = json.load(archive.extractfile(f"provenance/rank-{rank}.json"))
        assert prov["rank"] == rank and prov["source_sha256"] == SOURCE
        pids.add(prov["pid"])
        for doc in manifest["requests"]:
            tag = doc["request_id"]
            path = f"quality-trace/{tag}/rank-{rank}.jsonl"
            raw = archive.extractfile(path).read()
            first, *rows, last = [json.loads(line) for line in raw.splitlines()]
            assert (first["kind"], last["kind"]) == ("begin", "end") and len(rows) == 120
            assert first["layers"] == sorted(prov["layers"]) and len(set(first["layers"])) == 60
            assert all((line["rank"], line["pid"], line["tag"], line["source_sha256"]) ==
                       (rank, prov["pid"], tag, SOURCE) for line in (first, *rows, last))
            counts = defaultdict(list)
            for i, row in enumerate(rows, 1):
                assert (row["kind"], row["call"], row["max_q"], row["num_seqs"]) == ("call", i, 2048, 1)
                assert "error" not in row and row["layer"] in prov["layers"]
                dim = row["head_dim"]
                assert row["q"]["shape"] == [2048, 8, dim]
                launch, = row["launches"]
                artifact = service[dim]
                assert launch["compiled_hash"] == artifact["compiled_hash"] and launch["compiled"] == artifact["compiler"]
                assert "PV_ACCUMULATE" not in launch["kwargs"]
                counts[row["max_k"], dim].append(row["layer"])
            assert set(counts) == {(k, d) for k in (2048, 4096) for d in service}
            assert all(set(counts[2048, d]) == set(counts[4096, d]) for d in service)
            for k in (2048, 4096):
                assert sorted(counts[k, 512] + counts[k, 256]) == first["layers"]
            summary = last["summary"]
            assert (summary["calls"], summary["launches"], summary["errors"]) == (120, 120, 0)
            assert len(summary["groups"]) == len(counts)
            for group in summary["groups"]:
                k, dim = group["max_k"], group["head_dim"]
                expected = 10 if dim == 512 else 50
                assert group["layers"] == sorted(counts[k, dim]) and group["launches"] == group["distinct_layers"] == expected
                assert group["compiled_hashes"] == [service[dim]["compiled_hash"]]
                assert group["compiled_num_warps"] == {str(service[dim]["compiler"]["num_warps"]): expected}
            receipts.append({"sample": doc["sample"], "rank": rank, "pid": prov["pid"], "trace": path, "sha256": sha(raw),
                             "h512_calls_by_max_k": [len(counts[k, 512]) for k in (2048, 4096)],
                             "h256_calls_by_max_k": [len(counts[k, 256]) for k in (2048, 4096)]})
    assert len(pids) == 4
    return receipts


def compare(micro, serving):
    # Ignore source location definitions/call suffixes and the temporary LLVM ModuleID.
    def tt(data):
        return [re.sub(r"\s+loc\(#loc[0-9]*\)", "", line).rstrip() for line in data.decode().splitlines()
                if not line.startswith("#loc")]

    def ll(data):
        return [line for line in data.decode().splitlines() if not line.startswith("; ModuleID = ")]

    def signature(left, right, value, before, after):
        assert len(left) == len(right)
        (a, b), = [(x, y) for x, y in zip(left, right) if x != y]
        assert a.replace(before, after, 1) == b and a.count(before) == 1
        assert all(len(re.findall(re.escape(value) + r"\b", "\n".join(body))) == 1 for body in (left, right))
        return {"compared_lines": len(left), "different_lines": 1, "micro_parameter": before,
                "serving_parameter": after, "occurrences_in_each_ir": 1}

    tt_diff = signature(tt(micro["ttgir"]), tt(serving["ttgir"]), "%softcap", "%softcap: f32",
                        "%softcap: i32 {tt.divisibility = 16 : i32}")
    ll_diff = signature(ll(micro["llir"]), ll(serving["llir"]), "%10", "float %10,", "i32 %10,")
    a, b = (ELF["executable"](files["mcfatbin"]) for files in (micro, serving))
    assert a == b and micro["mcfatbin"] != serving["mcfatbin"]
    return {"normalized_ttgir": tt_diff, "normalized_llvm": ll_diff,
            "outer_mcfatbin_identical": False, "full_target_elf_identical": True}


def report():
    bundle = HERE / "serving-artifacts.tar.gz"
    with tarfile.open(bundle) as arc:
        files = {d: compiler_files(arc, f"cache/H{d}") for d in (256, 512)}
        service = {d: describe(blocks) for d, blocks in files.items()}
        locations = json.load(arc.extractfile("cache-locations.json"))
        for dim, artifact in service.items():
            row = locations[str(dim)]
            assert row["selected_cache_rank_directory"] == "0" and set(row["ranks"]) == {"0", "1", "2", "3"}
            assert row["base32_compiled_hash_key"] == base64.b32encode(bytes.fromhex(artifact["compiled_hash"])).decode().rstrip("=")
            for ext in EXTENSIONS:
                assert row["ranks"]["0"][f"{FILENAME}.{ext}"] == artifact["sha256"][ext]
            assert all(r[f"{FILENAME}.mcfatbin"] == artifact["sha256"]["mcfatbin"] for r in row["ranks"].values())
        receipts = observed(arc, service)
    long = json.loads((MICRO / "long.json").read_bytes())
    hashes = {launch["compiled_hash"] for case in long["cases"] for launch in
              case["variants"]["warps8_q2048"]["inspection_launches"] if launch["kernel"] == FILENAME}
    micro_hash, = hashes
    assert micro_hash != service[512]["compiled_hash"]
    with tarfile.open(MICRO / "compiled-cache.tar.gz") as arc:
        micro = compiler_files(arc, micro_hash)
    with tarfile.open(HERE.parent / "runtime-analysis/compiled-artifacts.tar.gz") as arc:
        old_window = compiler_files(arc, "serving_m32_h256")
    assert json.loads(old_window["json"])["hash"] == service[256]["compiled_hash"]
    assert ELF["executable"](old_window["mcfatbin"]) == ELF["executable"](files[256]["mcfatbin"])
    return {"scope": "Four C500 TP4 ranks, four 4096-token long-quality inputs, observed candidate arm after timed requests.",
            "source_sha256": SOURCE, "serving_archive_sha256": sha(bundle.read_bytes()), "serving": service,
            "micro_h512": describe(micro), "micro_vs_serving_h512": compare(micro, files[512]),
            "earlier_narrow_m32_serving_h256_same_hash_and_elf": True, "worker_trace_receipts": receipts}


if __name__ == "__main__":
    output = (json.dumps(report(), indent=2) + "\n").encode()
    if len(sys.argv) == 2 and sys.argv[1] == "--print":
        sys.stdout.buffer.write(output)
    else:
        assert len(sys.argv) == 1 and (HERE / "summary.json").read_bytes() == output
        print("Verified 16 worker traces, both serving artifacts, and the H512 micro-versus-serving executable comparison.")
