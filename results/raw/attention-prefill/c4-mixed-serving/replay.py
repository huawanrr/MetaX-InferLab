"""Replay the published C4 SSE, KV snapshots, launch records and quality scores."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
import tarfile
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO / "kernels/attention_prefill"))
import concurrency_quality as quality
import mixed_serving as serving


def read(path):
    return json.loads(path.read_bytes())


def need(condition, message):
    if not condition:
        raise ValueError(message)


def recorded_launches(root, arm, digest):
    base = root / arm
    wave = base / "concurrent-natural"
    cfg = read(wave / "manifest.json")
    workers = quality.workers(wave / "provenance", arm, digest)
    need(workers == quality.workers(base / "provenance", arm, digest), "Quality provenance differs from startup")
    start, end = [quality.receipts(wave, action, cfg["tag"], workers) for action in ("begin", "end")]
    quality.receipts(wave, "status", cfg["tag"], workers)
    before, after = [quality.q.counters(gzip.decompress((wave / f"{phase}.prom.gz").read_bytes())) for phase in ("before", "after")]
    need({k: after[k] - before[k] for k in before} == quality.EXPECTED, "Wrong natural prompt source counters")
    counts = []
    for first, last in zip(start, end, strict=True):
        rank = first["rank"]
        raw = gzip.decompress((wave / f"rank-{rank}.jsonl.gz").read_bytes())
        original = base / "quality-trace" / cfg["tag"] / f"rank-{rank}.jsonl"
        need(raw == original.read_bytes(), "Client trace differs from worker trace")
        summary = quality.trace(raw, first, last, arm)
        targets = [json.loads(line) for line in raw.splitlines()[1:-1]]
        targets = [row for row in targets if quality.target(row)]
        hashes = sorted({launch["compiled_hash"] for row in targets for launch in row["launches"]})
        counts.append({"rank": rank, "prefill_steps": len(summary["steps"]), "matched_mixed_launches": len(targets),
                       "stages": sorted({l["compiled"]["num_stages"] for row in targets for l in row["launches"]}),
                       "compiled_hashes": hashes, "raw_sha256": summary["raw_sha256"]})
    return counts


def qa_check(root):
    tool = runpy.run_path(str(REPO / "benchmarks/kv_cache/quality.py"))
    a, b = [root / arm / "quality" for arm in serving.ARMS]
    manifest = read(a / "manifest.json")
    need(manifest == read(b / "manifest.json") and len(manifest["case_ids"]) == 8, "Wrong fixed QA manifest")
    correct, identical, gold, changed = [0, 0], 0, 0, 0
    for key in manifest["case_ids"]:
        x, y = [read(folder / f"{key}.json") for folder in (a, b)]
        need(all(x[k] == y[k] for k in ("prompt_ids", "target_ids", "answer")), "Fixed QA input changed")
        identical += int(x["generated_ids"] == y["generated_ids"] and x["text"] == y["text"])
        for index, row in enumerate((x, y)):
            correct[index] += int(tool["grade"](row["text"], row["answer"])["normalized_match"])
        for left, right in zip(x["teacher"]["target_logprobs"], y["teacher"]["target_logprobs"], strict=True):
            gold += 1
            changed += int(left != right)
    summary = read(root / "quality-compare.json")
    need(correct == summary["normalized_correct"] and gold == summary["paired_teacher_target_tokens"], "Fixed QA replay differs")
    return {"cases": 8, "correct": correct, "identical_outputs": identical, "reference_positions": gold, "different_scores": changed}


def replay(root, scalar):
    for line in (root / "source.sha256").read_text().splitlines():
        hash_value, name = line.split("  ", 1)
        need(sha256((root / "source" / name).read_bytes()).hexdigest() == hash_value, f"Changed source {name}")
    perf = serving.performance(root)
    need(perf == read(root / "performance-compare.json"), "Formal performance replay differs")
    digests = serving.verify(root / "modules")["modules"]
    pools, traces = {}, {}
    for arm in serving.ARMS:
        runtime = serving.provenance(root, arm)
        saved = read(root / arm / "runtime-before-performance.json")
        need(all(saved[k] == value for k, value in runtime.items()), "Runtime receipt changed")
        serving.status_receipt(root / arm / "observer-before-performance", runtime["workers"])
        pools[arm] = {phase: serving.check_pool(root / arm / phase) for phase in ("kv-before", "kv-after")}
        need(read(root / arm / "release.json")["ok"], "Missing process, GPU and port release evidence")
        traces[arm] = recorded_launches(root, arm, digests[arm])
    geometries = {(p["kv_cache_memory_bytes"], p["num_gpu_blocks"], p["cache_dtype"], p["block_size"])
                  for phases in pools.values() for p in phases.values()}
    need(len(geometries) == 1, "Different KV pools")
    docs = scalar["documents"]
    rows = [row for doc in docs for row in doc["scores"]]
    need([doc["sample"] for doc in docs] == list(quality.q.ARTICLES) and len(rows) == 1024, "Wrong natural score scope")
    different = sum(r["baseline_nll"] != r["candidate_nll"] for r in rows)
    for row in rows:
        need(row["candidate_minus_baseline_nll"] == row["candidate_nll"] - row["baseline_nll"], "Changed score delta")
    differences = sum(doc["outputs"]["baseline"] != doc["outputs"][serving.CANDIDATE] for doc in docs)
    gate = {"passed": different == differences == 0, "gold_positions": 1024, "different_gold_nll": different,
            "greedy_documents": 4, "different_greedy_documents": differences}
    need(scalar["gate"] == gate, "Quality summary differs from published scalar evidence")
    return {"driver_status": int((root / "status").read_text()), "source_commit": (root / "source-commit.txt").read_text().strip(),
            "runtime_modules": digests, "performance": perf, "kv_pools": pools, "fixed_qa": qa_check(root),
            "natural_quality": {"gate": gate, "summary": quality.q.nll_summary(rows), "launches": traces,
                                "scope": "Replays published scalar scores and output hashes; full natural HTTP is held in the private original."},
            "both_arms_released": True}


def report(output):
    archive = HERE / "attempt-records.tar.gz"
    inventory = read(HERE / "archive-manifest.json")
    need(archive.stat().st_size == inventory["bytes"] and sha256(archive.read_bytes()).hexdigest() == inventory["sha256"],
         "Published archive sha or size differs")
    with TemporaryDirectory() as scratch, tarfile.open(archive) as tar:
        tar.extractall(scratch, filter="data")
        result = replay(Path(scratch) / "run", read(HERE / "natural-scores.json"))
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    report(parser.parse_args().output)
