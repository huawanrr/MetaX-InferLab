"""Fixed-answer KV-precision quality evaluation against one local vLLM endpoint.

Generation uses chat-template token IDs and greedy decoding. The independent
teacher-forced pass appends the canonical answer's standalone (no BOS/EOS)
tokenization, then scores only this suffix. No gold answer enters generation.
"""

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
import unicodedata
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


FIXTURE = Path(__file__).with_name("quality-cases.json")


def write(path, obj):
    with path.open("x", encoding="utf-8") as out:
        json.dump(obj, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")


def cases():
    dataset = json.loads(FIXTURE.read_text(encoding="utf-8"))
    rng = random.Random(dataset["seed"])
    n = dataset["ledger_rows"]
    numbers = rng.sample(range(100000, 999999), n)
    next_rows = rng.sample(range(n), n)
    table = "\n".join(f"{i:03d} | {numbers[i]} | {next_rows[i]:03d}" for i in range(n))
    result = []
    for case in dataset["cases"]:
        if not case.get("ledger"):
            result.append((case["id"], case["prompt"], case["answer"]))
            continue
        if "follow" in case:
            key = case["follow"]
            query = (f"Start at row {key:03d}. Read its NEXT value. Move to that row "
                     "and return the CODE stored there. Reply with only the six-digit CODE.")
            answer = str(numbers[next_rows[key]])
        else:
            keys = case["lookup"]
            ids = ", ".join(f"{i:03d}" for i in keys)
            query = (f"Return the CODE for each of these row IDs, in this exact order: {ids}. "
                     "Reply with only the six-digit code or codes, separated by commas.")
            answer = ", ".join(str(numbers[i]) for i in keys)
        prompt = "Use the following ledger. Its columns are ID | CODE | NEXT.\n" + table + "\n\n" + query
        result.append((case["id"], prompt, answer))
    return result


def post(endpoint, route, payload, timeout):
    req = Request(endpoint.rstrip("/") + route, data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as response:
        return json.load(response)


def finite(value):
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Invalid log probability {value!r}")
    return float(value)


def valid_ids(ids):
    if not isinstance(ids, list) or not ids or any(type(item) is not int or item < 0 for item in ids):
        raise ValueError("Expected non-empty integer token IDs")
    return ids


def slots(text):
    text = unicodedata.normalize("NFKC", text).strip().removesuffix(".")
    return [" ".join(part.casefold().split()) for part in text.split(",")]


def grade(text, answer):
    output, gold = slots(text), slots(answer)
    return {"strict_text_match": text == answer, "normalized_match": output == gold,
            "correct_slots": sum(a == b for a, b in zip(output, gold)),
            "gold_slots": len(gold), "output_slots": len(output)}


def teacher_score(args, case_id, prompt, target):
    ids = prompt + target
    payload = {"model": args.model, "prompt": ids, "temperature": 0, "max_tokens": 1,
               "seed": 1751, "return_token_ids": True, "prompt_logprobs": 1,
               "cache_salt": f"kv-quality-teacher-v1-{case_id}"}
    try:
        response = post(args.endpoint, "/v1/completions", payload, args.timeout)
    except HTTPError as error:
        reason = error.read().decode(errors="replace")
        if error.code not in (400, 422) or "logprob" not in reason.lower():
            raise RuntimeError(f"Teacher forcing returned HTTP {error.code}: {reason[:900]}") from error
        return {"available": False, "reason": reason[:900]}
    choice = response["choices"][0]
    if choice["prompt_token_ids"] != ids or response["usage"]["prompt_tokens"] != len(ids):
        raise ValueError("Teacher-forced prompt IDs or prompt length changed")
    if choice.get("prompt_logprobs") is None:
        return {"available": False, "reason": "Server omitted prompt_logprobs"}
    distributions = choice["prompt_logprobs"]
    if len(distributions) != len(ids):
        raise ValueError("Teacher-forced response has inconsistent number of log probabilities")
    scores = []
    for token, distribution in zip(target, distributions[len(prompt):], strict=True):
        item = distribution[str(token)]
        scores.append(finite(item["logprob"] if isinstance(item, dict) else item))
    return {"available": True, "answer_start_index": len(prompt), "target_logprobs": scores}


def one(args, case_id, prompt, answer):
    base = {"model": args.model}
    rendered = post(args.endpoint, "/tokenize", {**base,
        "messages": [{"role": "user", "content": prompt}], "add_generation_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False}}, args.timeout)
    prompt_ids = valid_ids(rendered["tokens"])
    target = valid_ids(post(args.endpoint, "/tokenize", {**base, "prompt": answer,
                       "add_special_tokens": False}, args.timeout)["tokens"])
    max_tokens = 224 if case_id.startswith("ordered_") else 64
    request = {**base, "prompt": prompt_ids, "temperature": 0, "seed": 1751,
               "max_tokens": max_tokens, "return_token_ids": True, "logprobs": 2,
               "return_tokens_as_token_ids": True, "cache_salt": f"kv-quality-gen-v1-{case_id}"}
    response = post(args.endpoint, "/v1/completions", request, args.timeout)
    choice = response["choices"][0]
    generated = valid_ids(choice["token_ids"])
    usage = response["usage"]
    if choice["prompt_token_ids"] != prompt_ids or usage["prompt_tokens"] != len(prompt_ids):
        raise ValueError(f"{case_id}: generation prompt IDs changed")
    if usage["completion_tokens"] != len(generated) or choice["finish_reason"] not in ("stop", "length"):
        raise ValueError(f"{case_id}: incomplete generation")
    logprobs = choice["logprobs"]
    scores = [finite(x) for x in logprobs["token_logprobs"]]
    if len(scores) != len(generated):
        raise ValueError(f"{case_id}: incomplete generated token probabilities")
    return {"id": case_id, "prompt": prompt, "answer": answer, "prompt_ids": prompt_ids,
            "target_ids": target, "max_tokens": max_tokens, "generated_ids": generated,
            "usage": usage, "text": choice["text"], "finish_reason": choice["finish_reason"],
            "stop_reason": choice.get("stop_reason"), "generation_logprobs": scores,
            "top_logprobs": logprobs["top_logprobs"], "grade": grade(choice["text"], answer),
            "teacher": teacher_score(args, case_id, prompt_ids, target)}


def run(args):
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write(args.output_dir / "manifest.json", {
        "model": args.model, "fixture_sha256": hashlib.sha256(FIXTURE.read_bytes()).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "case_ids": [key for key, _, _ in cases()], "temperature": 0, "seed": 1751,
        "max_tokens_short": 64, "max_tokens_ordered": 224,
        "teacher_target": "standalone canonical answer token IDs without added special tokens"
    })
    for case_id, prompt, answer in cases():
        row = one(args, case_id, prompt, answer)
        write(args.output_dir / f"{case_id}.json", row)
        print(case_id, row["usage"], row["grade"], flush=True)


def compare(args):
    roots = [args.baseline, args.candidate]
    read = lambda path: json.loads(path.read_text(encoding="utf-8"))
    manifests = [read(d / "manifest.json") for d in roots]
    if manifests[0] != manifests[1]:
        raise ValueError("The model, fixture, runner or sampling setup differs")
    rows = []
    total_teacher_nll = [0., 0.]
    total_teacher_tokens = 0
    for case_id in manifests[0]["case_ids"]:
        a, b = [read(root / f"{case_id}.json") for root in roots]
        for field in ("prompt", "answer", "prompt_ids", "target_ids", "id", "max_tokens"):
            if a[field] != b[field]:
                raise ValueError(f"{case_id}: mismatched {field}")
        if a["id"] != case_id:
            raise ValueError("Case ID mismatch")
        prefix = 0
        for left, right in zip(a["generated_ids"], b["generated_ids"]):
            if left != right:
                break
            prefix += 1
        deltas = [abs(x-y) for x, y in zip(a["generation_logprobs"][:prefix], b["generation_logprobs"][:prefix], strict=True)]
        result = {"id": case_id, "prompt_tokens": len(a["prompt_ids"]),
                  "grades": [grade(row["text"], row["answer"]) for row in (a, b)],
                  "finish_reasons": [row["finish_reason"] for row in (a, b)],
                  "output_lengths": [len(row["generated_ids"]) for row in (a, b)],
                  "identical_output_ids": a["generated_ids"] == b["generated_ids"],
                  "identical_leading_tokens": prefix,
                  "shared_prefix_mean_abs_logprob_change": statistics.mean(deltas) if deltas else None}
        if all(row["teacher"]["available"] for row in (a, b)):
            scores = [row["teacher"]["target_logprobs"] for row in (a, b)]
            count = len(a["target_ids"])
            if any(len(s) != count for s in scores):
                raise ValueError(f"{case_id}: incomplete teacher scores")
            result["teacher_mean_nll"] = [-math.fsum(s) / count for s in scores]
            total_teacher_tokens += count
            for i in (0, 1):
                total_teacher_nll[i] -= math.fsum(scores[i])
        rows.append(result)
    write(args.output, {"order": ["baseline", "candidate"], "n_cases": len(rows), "cases": rows,
        "normalized_correct": [sum(r["grades"][i]["normalized_match"] for r in rows) for i in (0, 1)],
        "identical_output_cases": sum(r["identical_output_ids"] for r in rows),
        "paired_teacher_cases": sum("teacher_mean_nll" in r for r in rows),
        "paired_teacher_target_tokens": total_teacher_tokens,
        "paired_teacher_nll_per_target_token": [v / total_teacher_tokens for v in total_teacher_nll]
            if total_teacher_tokens else None})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="mode", required=True)
    one_run = subs.add_parser("run")
    one_run.add_argument("--endpoint", required=True)
    one_run.add_argument("--model", required=True)
    one_run.add_argument("--output-dir", type=Path, required=True)
    one_run.add_argument("--timeout", type=int, default=180)
    pair = subs.add_parser("compare")
    pair.add_argument("--baseline", type=Path, required=True)
    pair.add_argument("--candidate", type=Path, required=True)
    pair.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        (run if args.mode == "run" else compare)(args)
    except HTTPError as error:
        print(f"HTTP {error.code}: {error.read().decode(errors='replace')[:1200]}", file=sys.stderr)
        sys.exit(1)
