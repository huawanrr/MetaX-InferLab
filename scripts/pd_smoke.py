"""Verify one PD request and wait for Mooncake transfer evidence."""

import argparse
import json
import re
import time
import uuid
from pathlib import Path
from urllib.request import Request, urlopen

def verify(directory, model):
    request = Request(
        "http://127.0.0.1:8030/v1/chat/completions",
        headers={"Content-Type": "application/json"},
        data=json.dumps({
            "model": model,
            "messages": [{
                "role": "user",
                "content": "Ignore the padding: " + " filler" * 256
                + "\nWhat is the capital of France? Reply with only the city name.",
            }],
            "temperature": 0,
            "cache_salt": uuid.uuid4().hex,
            "max_tokens": 24,
            "chat_template_kwargs": {"enable_thinking": False},
        }).encode(),
    )
    prefill_log = directory / "prefill" / "stdout.log"
    start_offset = prefill_log.stat().st_size
    started = time.perf_counter()
    with urlopen(request, timeout=120) as response:
        result = json.load(response)
    (directory / "pd_smoke.json").write_text(json.dumps(result, indent=2) + "\n")
    answer = result["choices"][0]["message"].get("content") or ""
    if not re.search(r"\bParis\b", answer, flags=re.IGNORECASE):
        raise ValueError(f"Unexpected PD answer: {answer!r}")
    if result["usage"]["prompt_tokens"] < 128:
        raise ValueError("PD probe prompt did not span enough KV blocks")
    print(f"PD answer {answer.strip()!r} in {time.perf_counter() - started:.3f}s", flush=True)
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        with prefill_log.open("rb") as source:
            source.seek(start_offset)
            lines = source.read().decode(errors="replace").splitlines()
        transfers = [line for line in lines if re.search(r"Num successful transfers['\"]?\s*[:=]\s*[1-9]\d*", line)]
        if transfers:
            (directory / "pd_transfer_evidence.log").write_text("\n".join(transfers) + "\n")
            return
        time.sleep(2)
    raise RuntimeError("PD request returned a correct answer, but the prefiller did not report a successful KV transfer")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("model")
    args = parser.parse_args()
    verify(args.directory, args.model)
