"""Replay the Runtime IR/ELF section comparisons with Python's standard library."""
import hashlib
import json
from pathlib import Path
import re
import struct
import tarfile


def sha(b):
    return hashlib.sha256(b).hexdigest()


def executable(fatbin):
    magic = b"__CLANG_OFFLOAD_BUNDLE__"
    assert fatbin.startswith(magic)
    i = len(magic)
    count, = struct.unpack_from("<Q", fatbin, i)
    i += 8
    for _ in range(count):
        offset, size, namelen = struct.unpack_from("<QQQ", fatbin, i)
        i += 24
        name = fatbin[i:i+namelen].decode()
        i += namelen
        blob = fatbin[offset:offset+size]
        if name == "maca-mxc-metax-macahca--xcore1000" and blob.startswith(b"\x7fELF"):
            return blob
    raise AssertionError("No xcore1000 ELF")


def sections(elf):
    offset, = struct.unpack_from("<Q", elf, 40)
    step, count, index = struct.unpack_from("<HHH", elf, 58)
    rows = [struct.unpack_from("<IIQQQQIIQQ", elf, offset+step*i) for i in range(count)]
    table = rows[index]
    names = elf[table[4]:table[4]+table[5]]
    return {names[row[0]:].split(b"\0", 1)[0].decode(): elf[row[4]:row[4]+row[5]] for row in rows}


def main():
    folder = Path(__file__).resolve().parent
    report = json.loads((folder/"compiled-evidence.json").read_bytes())
    bodies = {}
    with tarfile.open(folder/"compiled-artifacts.tar.gz") as bundle:
        for key, row in report["artifacts"].items():
            files = {}
            for suffix, fp in row["selected_files"].items():
                b = bundle.extractfile(key+"/kernel_unified_attention."+suffix).read()
                assert sha(b) == fp["sha256"] and len(b) == fp["bytes"]
                files[suffix] = b
            assert json.loads(files["json"])["hash"] == row["compiled_hash"]
            ttgir = "\n".join(re.sub(r"\s+loc\(#loc[0-9]*\)", "", ln).rstrip()
                               for ln in files["ttgir"].decode().splitlines() if not ln.startswith("#loc")).strip().encode()
            llvm = "\n".join(ln for ln in files["llir"].decode().splitlines()
                             if not ln.startswith("; ModuleID = ")).strip().encode()
            assert sha(ttgir) == row["normalized_ttgir_sha256"] and sha(llvm) == row["normalized_llvm_sha256"]
            elf = executable(files["mcfatbin"])
            assert sha(elf) == row["elf"]["sha256"]
            sec = sections(elf)
            for name, fp in row["elf_sections"].items():
                assert sha(sec[name]) == fp["sha256"] and len(sec[name]) == fp["bytes"]
            bodies[key] = ttgir, llvm, sec
    for pair, check in report["comparisons"].items():
        a, b = [bodies[k] for k in pair.split("__")]
        assert (a[0] == b[0]) == check["normalized_ttgir_identical"]
        assert (a[1] == b[1]) == check["normalized_LLVM_identical"]
        for name, answer in check["sections_identical"].items():
            assert (a[2][name] == b[2][name]) == answer
    counts = json.loads((folder/"quality-coverage.json").read_bytes())
    assert all(len(v) == 16 and sum(r["calls"] for r in v) == 1920 for v in counts["arms"].values())
    assert sum(r["different"] for r in counts["qa_gold_changes"]) == 33
    assert sum(r["target_positions"] for r in counts["qa_gold_changes"]) == 220
    print("6 compiled artifacts, 4 comparison pairs, 32 rank receipts, and fixed QA position counts verified")


if __name__ == "__main__":
    main()
