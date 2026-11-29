"""Run three four-request bursts with fixed token IDs and save stream-level timings."""
import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

from transformers import AutoTokenizer


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def make_prompts(path):
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    prompts = []
    for a, b in ((6, 7), (7, 8), (8, 9), (9, 5)):
        question = f"Answer with one number only. What is {a} times {b}?"
        text = tokenizer.apply_chat_template([{"role": "user", "content": question}],
                                             tokenize=False, add_generation_prompt=True, enable_thinking=False)
        pre, tail = text.split(question)
        head = tokenizer.encode(pre, add_special_tokens=False)
        suffix = tokenizer.encode(question + tail, add_special_tokens=False)
        padding = tokenizer.encode(" background", add_special_tokens=False)
        n = 128 - len(head) - len(suffix)
        assert n > 0 and padding
        ids = head + (padding * n)[:n] + suffix
        prompts.append(dict(question=question, expected=a*b, ids=ids))
    return prompts


def send(base, model, prompt, n, barrier=None):
    payload = {"model": model, "prompt": prompt["ids"], "max_tokens": 96, "ignore_eos": True,
               "temperature": 0, "stream": True, "return_token_ids": True,
               "stream_options": {"include_usage": True}}
    req = urllib.request.Request(base + "/v1/completions", json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    if barrier:
        barrier.wait(timeout=15)
    start = time.monotonic()
    ids, text, arrivals, usage = [], [], [], {}
    done = False
    with urllib.request.urlopen(req, timeout=150) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                done = True
                break
            event = json.loads(raw)
            rid = event["id"]
            usage = event.get("usage") or usage
            if event.get("choices"):
                choice = event["choices"][0]
                got = choice.get("token_ids") or []
                if got:
                    arrivals.append([(time.monotonic()-start)*1000, len(got)])
                ids.extend(got)
                text.append(choice.get("text", ""))
    duration = (time.monotonic()-start)*1000
    answer = "".join(text)
    first_integer = re.search(r"\b\d+\b", answer)
    correct = bool(first_integer and int(first_integer.group()) == prompt["expected"])
    return dict(index=n, response_id=rid, expected=prompt["expected"], answer=answer,
                first_integer_correct=correct, token_ids=ids, done=done, usage=usage,
                ttft_ms=arrivals[0][0], tpot_ms=(arrivals[-1][0]-arrivals[0][0])/(len(ids)-1),
                e2e_ms=duration, arrivals_ms_and_count=arrivals)


def metrics(base):
    with urllib.request.urlopen(base + "/metrics", timeout=5) as response:
        lines = response.read().decode().splitlines()
    names = ("vllm:num_preemptions_total", "vllm:kv_cache_usage_perc", "vllm:num_requests_running",
             "vllm:num_requests_waiting", "vllm:cache_config_info", "vllm:prompt_tokens_by_source_total")
    return [line for line in lines if line.startswith(names)]


def board_memory():
    used = {}
    for gpu in os.environ.get("C500_PREEMPT_GPUS", "2,3").split(","):
        text = subprocess.check_output(["mx-smi", "--show-memory", "-i", gpu], text=True)
        used[gpu] = int(re.search(r"^\s*vram used\s*:\s*(\d+) KB", text, re.M).group(1))
    return used


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("model_path", type=Path)
    parser.add_argument("port", type=int)
    args = parser.parse_args()
    prompts = make_prompts(args.model_path)
    base = f"http://127.0.0.1:{args.port}"
    model = args.model_path.name
    write(args.output/"prompts.json", prompts)
    write(args.output/"warmup.json", send(base, model, prompts[0], 0))
    for repeat in range(1, 4):
        before = metrics(base)
        memory_before = board_memory()
        samples = []
        stop = threading.Event()

        def sample():
            start = time.monotonic()
            while not stop.is_set():
                vals = [line for line in metrics(base) if line.startswith((
                    "vllm:kv_cache_usage_perc", "vllm:num_requests_running", "vllm:num_requests_waiting"))]
                samples.append([(time.monotonic()-start)*1000, vals])
                stop.wait(0.10)

        thread = threading.Thread(target=sample)
        thread.start()
        barrier = threading.Barrier(4)
        start = time.monotonic()
        try:
            with concurrent.futures.ThreadPoolExecutor(4) as pool:
                futures = [pool.submit(send, base, model, p, i, barrier) for i, p in enumerate(prompts)]
                records = [f.result() for f in futures]
            elapsed = (time.monotonic()-start)*1000
        finally:
            stop.set()
            thread.join()
        report = dict(repeat=repeat, burst_ms=elapsed, records=records, before=before,
                      board_vram_KiB_before=memory_before, board_vram_KiB_after=board_memory(),
                      after=metrics(base), samples=samples)
        write(args.output/f"round-{repeat}.json", report)
        assert all(r["done"] and len(r["token_ids"]) == 96 and r["usage"]["prompt_tokens"] == 128
                   and r["usage"]["completion_tokens"] == 96 for r in records)
