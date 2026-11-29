"""Recheck 31B PV natural scores and trace receipts, plus historical narrow-M32 reproducibility.

Python 3.10+, standard library. Pass the complete private PV evidence directory,
the previous serving-compiled/blockm32_q2048 directory, and a NEW output JSON.
The output contains counts, digests and aggregate statistics. Inputs stay local.
"""
import argparse
import gzip
import hashlib
import json
import math
import re
import statistics
import struct
from collections import Counter
from http.client import HTTPResponse
from io import BytesIO
from pathlib import Path, PurePosixPath

MODEL = "gemma-4-31B-it"
ARMS = ("baseline", "pvacc_q2048")
SOURCE = ("5890064c5a1c425598c9ff813cb18cc5a5d17579bb27e87076cc5c4fcc6070cf",
          "591e23ce7516a3f4a64bd1520d41f894256eeed359f418e57008aa0745274189")
# From independent re-encoding of the four article ranges from the pinned parquet.
WINDOWS = {
    0: (547, "0e0bd5765c539bc3aba8001113b6aa260420015970d2baa17a73ca710709df29"),
    5: (441, "b4c658c1dd20eca41f7925158c273d485bca6435c41d91e93133854b56701a88"),
    9: (5829, "c31a9d4d7b8d2b290427a4d6d37f820c8405042706610ea8e43dc3c4e38e58fb"),
    14: (1770, "ad54939b90439b445ffa707f62a3e6656bcfa51744ee15252e3959c6ea5f5791"),
}
POSITIONS = [*range(1920, 2048), *range(3968, 4096)]


def need(condition, message):
    if not condition:
        raise ValueError(message)


def json_file(path):
    return json.loads(path.read_bytes())


def ids_sha(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


class Wire:
    def __init__(self, content):
        self.stream = BytesIO(content)

    def makefile(self, *_):
        return self.stream


def exchange(folder):
    request = gzip.decompress((folder / "request.http.gz").read_bytes())
    body = json.loads(request.split(b"\r\n\r\n", 1)[1])
    response = HTTPResponse(Wire(gzip.decompress((folder / "response.http.gz").read_bytes())))
    response.begin()
    need(response.status == 200, f"{folder.name}: HTTP {response.status}")
    return body, json.loads(response.read())


def counters(path):
    out = {}
    for line in gzip.decompress(path.read_bytes()).decode().splitlines():
        if line.startswith("vllm:prompt_tokens_by_source_total{"):
            key = re.search(r'source="([^"]+)"', line)[1]
            need('engine="0"' in line and f'model_name="{MODEL}"' in line and key not in out, "Counter labels")
            count = float(line.rsplit(" ", 1)[1])
            need(count.is_integer() and count >= 0, "Counter value")
            out[key] = int(count)
    return out


def trace(arm_dir, folder, tag, sha):
    begin, end = [exchange(folder / action) for action in ("begin", "end")]
    need(begin[0]["kwargs"] == {"tag": tag, "action": "begin"} and end[0]["kwargs"] == {"tag": tag, "action": "end"}, "RPC tag/action")
    times = [json_file(x / "http-timing.json") for x in (folder / "begin", folder, folder / "end")]
    ticks = [t[k] for t in times for k in ("start_mono_ns", "end_mono_ns")]
    need(all(a < b for a, b in zip(ticks, ticks[1:])), "RPC did not bracket this request")
    rank_maps = [{v["rank"]: v for v in reply["results"]} for _, reply in (begin, end)]
    need(all(len(reply["results"]) == 4 for _, reply in (begin, end))
         and all(set(m) == {0, 1, 2, 3} for m in rank_maps), "Four worker receipts")
    totals = Counter()
    for rank in range(4):
        b, e = (m[rank] for m in rank_maps)
        rel = Path("quality-trace", tag, f"rank-{rank}.jsonl")
        need(PurePosixPath(e["path"]).parts[-3:] == rel.parts and b["path"] == e["path"], "Worker log path")
        rows = list(map(json.loads, (arm_dir / rel).read_bytes().splitlines()))
        need(rows[0]["kind"] == "begin" and rows[-1]["kind"] == "end" and rows[-1]["summary"] == e["summary"], "Worker receipts")
        need(not e["summary"]["errors"] and all(r["rank"] == rank and r["pid"] == b["pid"] and
             r["source_sha256"] == sha and r["tag"] == tag for r in [b, e, *rows]), "Worker identity")
        layers = {2048: set(), 4096: set()}
        n = 0
        for row in rows[1:-1]:
            need(row["kind"] == "call" and "error" not in row and row["launches"], "Empty/error call")
            for launch in row["launches"]:
                n += 1
                kw = launch["kwargs"]
                target = row["max_q"] == 2048 and row["head_dim"] == 512
                need(launch["compiled_hash"] and kw.get("PV_ACCUMULATE", False) ==
                     (target and arm_dir.name == ARMS[1]), "PV dispatch")
                if target:
                    group = layers[row["max_k"]]
                    need(row["layer"] not in group and (kw["BLOCK_M"], kw["TILE_SIZE"], kw["BLOCK_SIZE"], kw["HEAD_SIZE"],
                         launch["compiled"]["num_stages"], launch["compiled"]["num_warps"]) == (32, 16, 32, 512, 1, 4), "Target specialization")
                    group.add(row["layer"])
        need(len(layers[2048]) == 10 and layers[2048] == layers[4096], "Two sets of global layers")
        need(len(rows) - 2 == e["summary"]["calls"] and n == e["summary"]["launches"], "Summary/raw mismatch")
        totals.update(rank_files=1, visible_launches=n, targeted_launches=20)
    return dict(totals)


def natural(arm_dir, doc, sha):
    path = arm_dir / "long-quality" / f"doc-{doc['sample']}"
    need(not (path / "error.json").exists(), "Failed observation")
    req, reply = exchange(path)
    need(req["model"] == reply["model"] == MODEL and req["temperature"] == 0 and req["max_tokens"] == 64 and
         req["prompt_logprobs"] == 1 and req["ignore_eos"] and req["return_token_ids"], "Completion settings")
    choice = reply["choices"][0]
    ids = doc["input_ids"]
    need(len(ids) == 4096 and choice["prompt_token_ids"] == req["prompt"] == ids and
         len(choice["token_ids"]) == 64 and choice["finish_reason"] == "length", "Token IDs")
    need(reply["usage"]["prompt_tokens"] == 4096 and reply["usage"]["completion_tokens"] == 64, "Token usage")
    before, after = (counters(path / f"{name}.prom.gz") for name in ("before", "after"))
    delta = {key: after[key] - before[key] for key in before}
    need(delta == dict(local_compute=4096, local_cache_hit=0, external_kv_transfer=0), "Prompt counter delta")
    gold = []
    for pos in POSITIONS:
        value = choice["prompt_logprobs"][pos][str(ids[pos])]
        lp = value["logprob"] if isinstance(value, dict) else value
        need(type(lp) in (int, float) and math.isfinite(lp) and lp <= 0, "Gold logprob")
        gold.append(-lp)
    receipt = trace(arm_dir, path, req["request_id"], sha)
    return req, reply["id"], choice["token_ids"], gold, receipt


def summary(values):
    absolute = sorted(map(abs, values))
    def quantile(p):
        x = p * (len(absolute) - 1)
        i = math.floor(x)
        return absolute[i] + (x - i) * (absolute[math.ceil(x)] - absolute[i])
    return {"n": len(values), "mean_delta_nll": statistics.mean(values), "mean_abs_delta_nll": statistics.mean(absolute),
            "abs_p50": quantile(.5), "abs_p95": quantile(.95), "abs_p99": quantile(.99), "abs_max": absolute[-1],
            "higher": sum(v > 0 for v in values), "lower": sum(v < 0 for v in values),
            "equal": values.count(0), "abs_ge_1": sum(v >= 1 for v in absolute), "abs_ge_3": sum(v >= 3 for v in absolute)}


def sse(folder):
    request = json.loads(gzip.decompress((folder / "request.json.gz").read_bytes()))
    lines = gzip.decompress((folder / "response.sse.gz").read_bytes()).splitlines()
    need(sum(line == b"data: [DONE]" for line in lines) == 1, "SSE terminator")
    rows = [json.loads(line[6:]) for line in lines if line.startswith(b"data: ") and line != b"data: [DONE]"]
    choices = [c for row in rows for c in row.get("choices", [])]
    prompt = [c["prompt_token_ids"] for c in choices if c.get("prompt_token_ids")]
    output = [i for c in choices for i in (c.get("token_ids") or [])]
    need(prompt == [request["prompt"]] and len(output) == 128 and rows[-1]["usage"]["completion_tokens"] == 128, "Historical SSE IDs")
    return {k: v for k, v in request.items() if k != "cache_salt"}, output


def historical(now, previous):
    for root in (previous, now):
        need(all(json_file(root / "provenance" / f"rank-{i}.json")["source_sha256"] == SOURCE[0]
                 for i in range(4)), "Historical control source")
    for length in (8192, 32768):
        for repeat in range(4):
            relative = Path("perf", f"i{length}-r{repeat}")
            need(sse(now / relative) == sse(previous / relative), "Historical performance request or response mismatch")
    cases = sorted(p.name for p in (now / "quality").glob("*.json") if p.name != "manifest.json")
    need(len(cases) == 8, "Eight fixed questions")
    tokens = 0
    for case in cases:
        x, y = [json_file(r / "quality" / case) for r in (previous, now)]
        need(all(x[k] == y[k] for k in ("prompt_ids", "target_ids", "generated_ids", "teacher")), "Historical QA mismatch")
        tokens += len(x["teacher"]["target_logprobs"])
    return {"same_control_source_sha256": SOURCE[0], "identical_performance_requests": 8,
            "identical_generated_positions": 1024, "identical_free_answer_cases": 8,
            "identical_fixed_answer_teacher_scores": tokens, "repeated_natural_documents": 0}


def audit(root, old):
    docs = json_file(root / "long-quality-samples.json")
    published = json_file(root / "long-quality-compare.json")
    need([d["sample"] for d in docs["documents"]] == list(WINDOWS), "Sample set")
    totals = [[], []]
    blocks = [[], []]
    seen = [set(), set(), set()]
    results = []
    for doc, archived in zip(docs["documents"], published["documents"], strict=True):
        sample = doc["sample"]
        need((doc["offset"], ids_sha(doc["input_ids"])) == WINDOWS[sample], "Independent source window digest")
        x, y = [natural(root / arm, doc, sha) for arm, sha in zip(ARMS, SOURCE)]
        for req, response_id, *_ in (x, y):
            for values, value in zip(seen, (req["cache_salt"], req["request_id"], response_id)):
                values.add(value)
        settings = [{k: v for k, v in rec[0].items() if k not in ("cache_salt", "request_id")} for rec in (x, y)]
        need(settings[0] == settings[1], "Paired inputs and sampling")
        for total, scores in zip(totals, (x[3], y[3])):
            total.extend(scores)
        ds = [b - a for a, b in zip(x[3], y[3], strict=True)]
        for group, vals in zip(blocks, (ds[:128], ds[128:])):
            group.extend(vals)
        for r, pos, a, b in zip(archived["per_token"], POSITIONS, x[3], y[3], strict=True):
            need([r["position"], r["token_id"], r["baseline_nll"], r["candidate_nll"], r["candidate_minus_baseline_nll"]]
                 == [pos, doc["input_ids"][pos], a, b, b - a], "Archived scalar differs from wire")
        different = [i for i, (a, b) in enumerate(zip(x[2], y[2], strict=True)) if a != b]
        first = different[0] if different else None
        need(archived["first_different_index"] == first and archived["greedy_ids"] ==
             {"blockm32_q2048": x[2], "pvacc_q2048": y[2]}, "Archived greedy differs from wire")
        imax = max(range(256), key=lambda i: abs(ds[i]))
        results.append({"sample": sample, "input_sha256": WINDOWS[sample][1], "offset": doc["offset"],
                        "delta": summary(ds), "blocks": [summary(ds[:128]), summary(ds[128:])],
                        "largest_absolute_delta_position": POSITIONS[imax], "signed_delta_at_largest": ds[imax],
                        "first_greedy_divergence_zero_based": first, "changed_greedy_positions": len(different),
                        "trace_by_arm": dict(zip(ARMS, (x[4], y[4])))})
    need(all(len(v) == 8 for v in seen), "Reused request identifiers/salts")
    return {"baseline_source_sha256": SOURCE[0], "candidate_source_sha256": SOURCE[1],
            "parquet_sha256": docs["parquet_sha256"], "tokenizer_sha256": docs["tokenizer_sha256"],
            "arms_mean_gold_nll": list(map(statistics.mean, totals)), "delta": summary(blocks[0] + blocks[1]),
            "blocks": list(map(summary, blocks)), "documents": results, "historical_control": historical(root / ARMS[0], old)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("private_run", type=Path)
    p.add_argument("previous_narrow_control", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = audit(args.private_run, args.previous_narrow_control)
    with args.output.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
