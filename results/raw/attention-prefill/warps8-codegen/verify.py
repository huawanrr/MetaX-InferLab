"""Rebuild the microbenchmark's paired compiler comparison from its frozen cache."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import runpy
from statistics import median
import struct
import tarfile

try:
    import msgpack
except ImportError:
    from pip._vendor import msgpack


HERE = Path(__file__).resolve().parent
MICRO = HERE.parent / "micro-warps8-q2048"
ELF = runpy.run_path(str(HERE.parent / "runtime-analysis/verify.py"))
ARMS = ("baseline", "warps8_q2048")
KERNEL = "kernel_unified_attention"
SIZES = (2048, 8192, 32768)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def describe_llvm(text):
    block = None
    blocks = defaultdict(Counter)
    for line in text.splitlines():
        label = re.match(r"^([-A-Za-z$._0-9]+):", line)
        if label:
            block = label[1]
        call = re.search(r"\bcall\b.*?@llvm\.mxc\.([^ (]+)\(", line)
        if call:
            blocks[block][call[1]] += 1
    mma = "mma.f32.16x16x2bf16"
    load, store = "ldg.predicator.v8i16", "stg.predicator.v8i16"
    # Identify these static basic blocks by their intrinsics, independently of label numbering.
    loop, = [key for key, c in blocks.items() if c[mma]]
    entry, = [key for key, c in blocks.items() if c[load] and key != loop]
    epilogue, = [key for key, c in blocks.items() if c[store]]
    assert entry != epilogue != loop and blocks[loop][load]
    counts = sum(blocks.values(), Counter())
    return {
        "static_intrinsic_call_sites": dict(sorted(counts.items())),
        "input_vector_load_sites": {"label": entry, "count": blocks[entry][load]},
        "mma_loop_vector_load_sites": {"label": loop, "count": blocks[loop][load]},
        "output_vector_store_sites": {"label": epilogue, "count": blocks[epilogue][store]},
    }


def inspect(bundle, index, hash_id):
    row = index[hash_id]
    code = {}
    for extension in ("json", "ttgir", "llir", "mcfatbin"):
        name = f"{KERNEL}.{extension}"
        code[extension] = bundle.extractfile(f"{hash_id}/{name}").read()
        assert sha(code[extension]) == row["files"][name]
    metadata = json.loads(code["json"])
    assert metadata["hash"] == hash_id
    assert all(metadata[k] == v for k, v in row["metadata"].items())
    sections = ELF["sections"](ELF["executable"](code["mcfatbin"]))
    note = sections[".note"]
    namesz, descsz, typ = struct.unpack_from("<III", note)
    start = 12 + (namesz + 3) // 4 * 4
    assert typ == 48 and note[12:12 + namesz] == b"MetaX\0"
    kernel, = msgpack.unpackb(note[start:start + descsz], raw=False)["macahca.kernels"]
    assert kernel[".name"] == KERNEL
    ttgir = [re.sub(r"\s+loc\(#loc[0-9]*\)", "", line).rstrip()
             for line in code["ttgir"].decode().splitlines() if not line.startswith("#loc")]
    pv, = [line.strip() for line in ttgir if "tt.dot " in line and "-> tensor<32x512xf32," in line]
    output_id, = re.findall(r"^(%\w+) =", pv)
    zero_id, = re.findall(r"tt.dot %\w+, %\w+, (%\w+),", pv)
    zero, = [line.strip() for line in ttgir if line.strip().startswith(zero_id + " = arith.constant dense<0.000000e+00>")]
    fma, = [line.strip() for line in ttgir if re.search(r"\bmath\.fma .*?, " + re.escape(output_id) + r" :", line)]
    return {
        "compiled_hash": hash_id,
        "cache_file_sha256": row["files"],
        "metadata": row["metadata"],
        "elf_note": {key: kernel[key] for key in
                     (".max_block_size", ".mtreg_count", ".streg_count", ".private_memory_size")},
        "elf_text": {"bytes": len(sections[".text"]), "sha256": sha(sections[".text"])},
        "pv_recurrence_ttgir": [zero, pv, fma],
        "llvm": describe_llvm(code["llir"].decode()),
    }, ttgir


def report():
    archive = MICRO / "compiled-cache.tar.gz"
    index_file, long_file = MICRO / "cache-index.json", MICRO / "long.json"
    index, long = [json.loads(path.read_bytes()) for path in (index_file, long_file)]
    cases = long["cases"]
    assert [case["lengths"] for case in cases] == [[n] for n in SIZES]
    assert long["source"]["baseline_variant"] == "blockm32_q2048" and long["source"]["candidate"] == ARMS[1]
    variants, ir, measured = {}, {}, []
    with tarfile.open(archive) as bundle:
        for arm, warps in zip(ARMS, (4, 8)):
            launches = [case["variants"][arm]["inspection_launches"] for case in cases]
            assert all(len(seq) == 1 and seq[0]["kernel"] == KERNEL for seq in launches)
            compiled, = {seq[0]["compiled_hash"] for seq in launches}
            item, ir[arm] = inspect(bundle, index, compiled)
            for case, (launch,) in zip(cases, launches):
                assert ["long", case["name"], arm] in index[compiled]["observations"]
                assert launch["compiler"] == item["metadata"] and launch["compiler"]["num_warps"] == warps
                assert launch["registers"] == item["elf_note"][".mtreg_count"]
                assert launch["spills"] * 4 == item["elf_note"][".private_memory_size"]
                kineto, = case["variants"][arm]["kineto_device_events"]
                assert kineto["grid"] == [513, 1, 1] and kineto["block"] == [64 * warps, 1, 1]
                assert kineto["shared_memory"] == launch["compiler"]["shared"] == 65536
            item.update(source_sha256=long["source"]["modules"][arm], grid=kineto["grid"],
                        block=kineto["block"], driver_spills=launch["spills"])
            variants[arm] = item
    a, b = (ir[key] for key in ARMS)
    assert len(a) == len(b)
    changed = [(left, right) for left, right in zip(a, b) if left != right]
    assert [left.split()[0] for left, _ in changed] == ["#blocked", "#blocked1", "#mma", "module"]
    for case in cases:
        assert case["status"] == "pass" and case["queries"] == [2048] and case["warps8_q2048_active"]
        assert case["different_output_bitpatterns_between_variants"] == 0
        timings = {}
        for arm in ARMS:
            values = case["variants"][arm]
            assert median(values["event_us_per_call"]) == values["event_median_us"]
            timings[arm] = values["event_median_us"] / 1000
        measured.append({"case": case["name"], "event_median_ms": timings, "bitpattern_differences": 0})
    return {"scope": "Single C500 microbenchmark, 2048 query tokens, H512, 8Q/1KV, paged BF16.",
            "input_sha256": {p.name: sha(p.read_bytes()) for p in (archive, index_file, long_file)},
            "variants": variants, "normalized_ttgir_differences": changed, "measurements": measured}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, help="Write a new JSON instead of checking the archived summary")
    args = parser.parse_args()
    blob = (json.dumps(report(), ensure_ascii=False, indent=2) + "\n").encode()
    if args.write:
        with args.write.open("xb") as stream:
            stream.write(blob)
    else:
        assert (HERE / "summary.json").read_bytes() == blob
        print("Verified both compiled kernels and all three measured shapes against summary.json.")
