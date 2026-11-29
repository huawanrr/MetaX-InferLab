"""Close one Mooncake proxy SSE stream mid-generation and observe both engines."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import time
from urllib.request import urlopen
import uuid

from sweep import CORPUS, post, read_events, save

METRICS = ("num_requests_running", "num_requests_waiting", "kv_cache_usage_perc",
           "generation_tokens_total", "request_success_total", "num_preemptions_total",
           "prompt_tokens_by_source_total")


def sample(base, timeout):
    with urlopen(base + "/metrics", timeout=timeout) as response:
        lines = response.read().decode().splitlines()
    found = {}
    selected = []
    for line in lines:
        match = re.fullmatch(r'vllm:([^ {]+)(?:\{(.*?)\})?\s+([-\d.+eE]+)', line)
        if not match or match[1] not in METRICS:
            continue
        metric = match[1]
        value = float(match[3])
        key = metric
        if metric in ("request_success_total", "prompt_tokens_by_source_total"):
            label = "finished_reason" if metric == "request_success_total" else "source"
            reason = re.search(fr'(?:^|,){label}="([^"]+)"', match[2] or "")
            if not reason:
                continue
            key += "/" + reason[1]
        found[key] = found.get(key, 0) + value
        selected.append(line)
    missing = [m for m in METRICS if not any(k.split("/")[0] == m for k in found)]
    return {"values": found, "missing_metrics": missing, "prometheus": selected}


def snapshot(args, deadline=None):
    result = {}
    for role, base in (("prefill", args.prefill), ("decode", args.decode)):
        try:
            timeout = min(0.9, deadline - time.monotonic()) if deadline is not None else 5
            if timeout <= 0:
                raise TimeoutError("Observation deadline reached before scrape")
            result[role] = sample(base, timeout)
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError("Scrape finished outside the observation window")
        except (OSError, ValueError) as error:
            result[role] = {"values": {}, "missing_metrics": list(METRICS),
                            "error": f"{type(error).__name__}: {error}"}
    return result


def deltas(before, after):
    return {role: {k: v - before[role]["values"][k] for k, v in row["values"].items()
                   if k in before[role]["values"]} for role, row in after.items()}


def baseline(args):
    readings = []
    for _ in range(12):
        item = snapshot(args)
        readings.append(item)
        if len(readings) >= 3:
            values = [[r[role]["values"] for r in readings[-3:]] for role in ("prefill", "decode")]
            if all(all(v.get("num_requests_running") == 0 and v.get("num_requests_waiting") == 0 for v in rows)
                   and rows[0] == rows[1] == rows[2] for rows in values):
                return readings, True
        time.sleep(1)
    return readings, False


def generate_then_close(args, arrivals):
    with post(args.decode + "/tokenize", {"model": args.model, "prompt": CORPUS,
              "add_special_tokens": False}, 30) as response:
        vocabulary = json.load(response)["tokens"]
    prompt = random.Random("inferlab-pd-cancel-2048").choices(vocabulary, k=2048)
    body = {"model": args.model, "prompt": prompt, "temperature": 0, "ignore_eos": True,
            "max_tokens": 4096, "add_special_tokens": False, "cache_salt": uuid.uuid4().hex,
            "stream": True, "return_token_ids": True, "stream_options": {"include_usage": True}}
    start = time.monotonic_ns()
    tokens = 0
    request_ids = set()
    with post(args.base + "/v1/completions", body, 180) as response:
        for raw in response:
            if not raw.startswith(b"data:"):
                continue
            data = raw[5:].strip()
            if data == b"[DONE]":
                break
            obj = json.loads(data)
            if obj.get("id"):
                request_ids.add(obj["id"])
            if "error" in obj:
                raise ValueError("Proxy returned a streaming error before cancellation")
            size = sum(len(c.get("token_ids") or []) for c in obj.get("choices", []))
            if size:
                tokens += size
                arrivals.append({"ms": (time.monotonic_ns() - start) / 1e6,
                                 "chunk_tokens": size, "total_tokens": tokens})
            if tokens >= 16:
                break
    closed = time.monotonic_ns()
    if not 16 <= tokens < 4096:
        raise ValueError(f"Expected a partial stream; saw {tokens}/4096 tokens")
    return start, closed, tokens, sorted(request_ids)


def classify(delta, stable, recovered, received, identified):
    dec = delta["decode"]
    aborts = dec.get("request_success_total/abort")
    limits = dec.get("request_success_total/length")
    generated = dec.get("generation_tokens_total")
    if not stable:
        return "baseline_not_verified"
    finishes = {k: v for k, v in dec.items() if k.startswith("request_success_total/")}
    if not identified or sum(finishes.values()) != 1 or any(v < 0 for v in finishes.values()):
        return "single_finished_request_not_identified"
    if aborts == 1 and limits == 0 and generated is not None and received <= generated < 4096:
        return "abort_before_limit_and_queues_restored" if recovered else "abort_before_limit"
    if limits == 1 and aborts == 0 and generated == 4096:
        return "generation_reached_length_after_client_close"
    if not recovered:
        return "queues_or_counters_unresolved_at_deadline"
    return "queues_restored_finish_reason_unresolved"


def decode_abort_dispatch(path, result):
    """Match the installed AsyncLLM logger after it submits an EngineCore abort."""
    ids = result.get("sse_ids", [])
    candidates = []
    if len(ids) == 1 and re.fullmatch(r"cmpl-[A-Za-z0-9-]+", ids[0]):
        request = re.compile(r"(?<![\w-])" + re.escape(ids[0]) + r"(?:-[\w-]+)?(?=[,.\s]|$)")
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if "Aborted request(s)" in line and request.search(line.partition("Aborted request(s)")[2]):
                candidates.append(line)
    dec = result.get("final_delta", {}).get("decode", {})
    generated = dec.get("generation_tokens_total")
    received = result.get("received", 0)
    confirmed = bool(candidates and result.get("request_matched") and result.get("queues_at_baseline")
                     and generated is not None and 0 < received <= generated < 4096)
    return {"scope": "Decode AsyncLLM returned from submitting this request's abort to EngineCore",
            "request_log": path.name, "lines": candidates, "confirmed_with_observation": confirmed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8030")
    parser.add_argument("--prefill", default="http://127.0.0.1:8010")
    parser.add_argument("--decode", default="http://127.0.0.1:8020")
    parser.add_argument("--model", required=True)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--decode-request-log", type=Path,
                        help="Decode stdout from a separate --enable-log-requests diagnostic")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    result = {"stage": "baseline", "partial_stream": [], "observation_complete": False,
              "attribution": "incomplete", "recovery_ok": False,
              "observation": "client disconnect after >=16 of 4096 tokens, then up to 60 s before independent recovery"}
    try:
        samples, stable = baseline(args)
        save(args.out / "baseline.json", {"stable": stable, "snapshots": samples})
        before = samples[-1]
        result["stage"] = "stream"
        start, closed, received, ids = generate_then_close(args, result["partial_stream"])
        result.update(start_mono_ns=start, closed_mono_ns=closed, received=received, sse_ids=ids)
        deadline_ns = closed + 60_000_000_000
        deadline = deadline_ns / 1e9
        result["stage"] = "observations"
        save(args.out / "status.json", result)
        first_abort = None
        restored = False
        first_after = None
        last_good = None
        last_s = None
        next_scrape = closed / 1e9
        with (args.out / "polls.jsonl").open("x", encoding="utf-8") as stream:
            while time.monotonic() < deadline:
                time.sleep(max(0.0, min(next_scrape, deadline) - time.monotonic()))
                if time.monotonic() >= deadline:
                    break
                current = snapshot(args, deadline)
                since = (time.monotonic_ns() - closed) / 1e9
                delta = deltas(before, current)
                timely = since <= 60 and all(not s.get("error") for s in current.values())
                at_baseline = all(all(delta[role].get(k) == 0 for k in ("num_requests_running", "num_requests_waiting"))
                                  for role in ("prefill", "decode"))
                if timely:
                    first_after = first_after or current
                    last_good, last_s, restored = current, since, at_baseline
                if timely and first_abort is None and delta["decode"].get("request_success_total/abort", 0) >= 1:
                    first_abort = since
                row = {"seconds_after_close": since, "current": current, "in_window_complete_pair": timely,
                       "delta_from_baseline": delta, "queues_at_baseline": at_baseline}
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                next_scrape = max(next_scrape + 1, time.monotonic())
        if last_good is None:
            raise ValueError("No paired metric samples finished inside the 60-second window")
        delta = deltas(before, last_good)
        events = read_events(args.events, start, deadline_ns)
        id_match = re.fullmatch(r"cmpl-([0-9a-fA-F-]{36})", ids[0]) if len(ids) == 1 else None
        digest = hashlib.sha256(f"xfer-{id_match[1]}".encode()).hexdigest() if id_match else None
        per_rank = {rank: sorted({h for e in events if e["kind"] == "transfer"
                                  and e["role"] == "kv_producer" and e["rank"] == rank
                                  for h in e["request_hashes"]}) for rank in (0, 1)}
        identified = bool(digest and all(h == [digest] for h in per_rank.values()) and
                          delta["decode"].get("prompt_tokens_by_source_total/external_kv_transfer") == 2048 and
                          delta["prefill"].get("prompt_tokens_by_source_total/local_compute") == 2048)
        result.update(attribution=classify(delta, stable, restored, received, identified),
                      observation_complete=last_s >= 58 and all(not x["missing_metrics"] for x in last_good.values()),
                      first_observed_abort_s=first_abort, last_valid_observation_s=last_s,
                      request_matched=identified, sse_transfer_sha256=digest, rank_request_hashes=per_rank,
                      queues_at_baseline=restored, final_delta=delta,
                      delta_since_first_post_close_snapshot=deltas(first_after, last_good),
                      connector_events=events)
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
    finally:
        save(args.out / "status.json", result)
        if result.get("closed_mono_ns"):
            time.sleep(max(0, (result["closed_mono_ns"] + 60_000_000_000 - time.monotonic_ns()) / 1e9))
    body = {"model": args.model, "messages": [{"role": "user", "content":
            "What is 6 times 7? Respond with the number only."}], "max_tokens": 32,
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    try:
        with post(args.base + "/v1/chat/completions", body, 180) as response:
            reply = json.load(response)
        save(args.out / "recovery.json", reply)
        result["recovery_ok"] = bool(re.fullmatch(r"\s*42[.!]?\s*", reply["choices"][0]["message"].get("content") or ""))
    except Exception as error:
        result["recovery_error"] = f"{type(error).__name__}: {error}"
    save(args.out / "status.json", result)
    result["attribution_conclusive"] = result["attribution"] in {
        "abort_before_limit", "abort_before_limit_and_queues_restored", "generation_reached_length_after_client_close"}
    if args.decode_request_log:
        result["decode_abort_dispatch"] = decode_abort_dispatch(args.decode_request_log, result)
    save(args.out / "status.json", result)
    print(f"cancel={result['attribution']} observation_complete={result['observation_complete']} "
          f"recovery_ok={result['recovery_ok']}", flush=True)
    dispatch = result.get("decode_abort_dispatch", {}).get("confirmed_with_observation", False)
    return int(not (result["observation_complete"] and (result["attribution_conclusive"] or dispatch)
                    and result["recovery_ok"]))


if __name__ == "__main__":
    sys.exit(main())
