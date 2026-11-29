"""Send four distinct arithmetic prompts concurrently through the Mooncake proxy."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8030")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pairs = [(13, 7), (12, 6), (11, 11), (12, 12)]

    def run(pair):
        left, right = pair
        body = {"model": args.model, "messages": [{"role": "user", "content":
                f"What is {left} times {right}? Respond with the number only."}],
                "temperature": 0, "max_tokens": 32, "chat_template_kwargs": {"enable_thinking": False}}
        request = Request(args.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                          headers={"Content-Type": "application/json"})
        row = {"body": body, "expected": left * right, "started_ns": time.monotonic_ns(), "ok": False}
        try:
            with urlopen(request, timeout=180) as response:
                reply = json.load(response)
            row["response"] = reply
            answer = reply["choices"][0]["message"]["content"]
            row["ok"] = bool(re.fullmatch(rf"\s*{row['expected']}[.!]?\s*", answer or ""))
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        row["completed_ns"] = time.monotonic_ns()
        return row

    with args.out.open("x", encoding="utf-8") as stream:
        with ThreadPoolExecutor(max_workers=len(pairs)) as pool:
            rows = list(pool.map(run, pairs))
        ids = [r.get("response", {}).get("id") for r in rows]
        completed = bool(all(r["ok"] for r in rows) and all(ids) and len(set(ids)) == len(ids))
        overlap = max(r["started_ns"] for r in rows) < min(r["completed_ns"] for r in rows)
        json.dump({"passed": completed and overlap, "overlapping": overlap, "requests": rows},
                  stream, indent=2)
        stream.write("\n")
    return int(not (completed and overlap))


if __name__ == "__main__":
    raise SystemExit(main())
