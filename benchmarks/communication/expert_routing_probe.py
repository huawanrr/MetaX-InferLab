"""Count returned Gemma 4 26B-A4B expert assignments for four fixed requests.

Start vLLM with --enable-return-routed-experts. The rank counts assume linear
placement of 128 experts on four EP ranks, with no replicas or reassignment.
"""

import argparse
import base64
import io
import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import uuid

import numpy as np


PROMPTS = {
    "arithmetic": "A box contains 24 pencils. How many pencils are in seven boxes? Show the multiplication.",
    "code": "Write a Python function that takes a list of integers and returns the even ones.",
    "geography": "Explain why coastal cities usually have milder winter temperatures than inland cities.",
    "language": "Translate this sentence into French and explain your word choice: The garden is quiet today.",
}
EXPERTS = 128
TOP_K = 8
OUTPUT_TOKENS = 32


def layer_counts(encoded, usage, layers):
    if usage["completion_tokens"] != OUTPUT_TOKENS:
        raise ValueError(f"Expected {OUTPUT_TOKENS} output tokens, got {usage}")
    forwarded = usage["prompt_tokens"] + OUTPUT_TOKENS - 1
    routes = np.load(io.BytesIO(base64.b64decode(encoded, validate=True)), allow_pickle=False)
    if routes.shape != (forwarded, layers, TOP_K) or routes.dtype.kind not in "ui":
        raise ValueError(f"Expected integer array {(forwarded, layers, TOP_K)}, got {routes.shape} {routes.dtype}")
    if int(routes.min()) < 0 or int(routes.max()) >= EXPERTS:
        raise ValueError(f"Expert IDs outside [0, 127]: min={routes.min()}, max={routes.max()}")
    duplicates = np.any(np.diff(np.sort(routes, axis=-1), axis=-1) == 0, axis=-1)
    if duplicates.any():
        token, layer = np.argwhere(duplicates)[0]
        raise ValueError(f"Repeated top-k expert ID at token={token}, layer={layer}: {routes[token, layer].tolist()}")
    return np.stack([np.bincount(routes[:, layer].ravel().astype(np.int64), minlength=EXPERTS)
                     for layer in range(layers)])


def rank_distribution(counts):
    ranks = counts.reshape(4, EXPERTS // 4).sum(axis=1)
    return {"counts": ranks.tolist(), "share": (ranks / ranks.sum()).tolist(),
            "peak_to_mean": float(ranks.max() / ranks.mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True, help="Base URL, e.g. http://127.0.0.1:8000")
    parser.add_argument("--model", default="gemma-4-26B-A4B-it")
    parser.add_argument("--config", type=Path, default=Path("/data/models/gemma-4-26B-A4B-it/config.json"))
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    layers = config.get("text_config", config)["num_hidden_layers"]
    directory = args.output_dir
    directory.mkdir(parents=True, exist_ok=True)
    url = args.endpoint.rstrip("/") + "/v1/completions"
    requests = {key: {"model": args.model, "prompt": prompt, "stream": False,
                       "max_tokens": OUTPUT_TOKENS, "temperature": 0, "ignore_eos": True,
                       "seed": 1234, "cache_salt": uuid.uuid4().hex} for key, prompt in PROMPTS.items()}
    with (directory / "requests.json").open("x", encoding="utf-8") as handle:
        json.dump({"url": url, "layers": layers, "requests": requests}, handle, indent=2)
    results = {}
    total = np.zeros((layers, EXPERTS), dtype=np.int64)
    for key, payload in requests.items():
        req = Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        response_file = directory / f"{key}.response.json"
        try:
            with urlopen(req, timeout=120) as response:
                body = response.read()
            response_file.write_bytes(body)
            reply = json.loads(body)
            encoded = reply["choices"][0].get("routed_experts")
            if not encoded:
                results[key] = {"status": "unavailable", "reason": "choices[0].routed_experts missing or empty"}
                continue
            counts = layer_counts(encoded, reply["usage"], layers)
            total += counts
            results[key] = {"status": "validated", "usage": reply["usage"],
                            "rank": rank_distribution(counts.sum(axis=0)),
                            "layer_expert_counts": counts.tolist()}
        except HTTPError as error:
            with error:
                response_file.write_bytes(error.read())
            results[key] = {"status": "unavailable", "reason": f"HTTP {error.code}"}
        except (URLError, TimeoutError, ConnectionError) as error:
            results[key] = {"status": "unavailable", "reason": str(error)}
        except (ValueError, KeyError, IndexError, AttributeError, TypeError, EOFError) as error:
            results[key] = {"status": "invalid", "reason": str(error)}
    valid = [key for key, result in results.items() if result["status"] == "validated"]
    summary = {"validated_requests": valid, "requests": results,
               "rank_assumption": "contiguous EP4 groups [0,31], [32,63], [64,95], [96,127]",
               "unit": "one selected expert for one forwarded token at one layer, including prompt tokens",
               "scope": "observed routing for validated probes only; no timing or network measurement"}
    if valid:
        summary["aggregate_rank"] = rank_distribution(total.sum(axis=0))
        summary["layers"] = [{"layer": i, "expert_counts": row.tolist(), "rank": rank_distribution(row)}
                             for i, row in enumerate(total)]
    (directory / "routing_summary.json").write_text(json.dumps(summary) + "\n", encoding="utf-8")
    print(f"Validated {len(valid)}/{len(requests)} responses; {directory / 'routing_summary.json'}")
    return 0 if len(valid) == len(requests) else 2


if __name__ == "__main__":
    raise SystemExit(main())
