"""Compare the installed Gemma model with a prefill-only input RMSNorm replacement."""

import argparse
import functools
import json
import os
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


def select(model, variant):
    from tilelang_rms import build_rms

    layers = [module for name, module in model.named_modules() if name.endswith(".input_layernorm")]
    assert len(layers) == 30
    if variant == "tilelang":
        compiled = build_rms(512, 2816, 128)
    for layer in layers:
        assert layer.has_weight and layer.hidden_size == 2816 and layer.variance_epsilon == 1e-6
        assert layer.variance_size_override is None and layer.weight.dtype == torch.bfloat16
        if not hasattr(layer, "_inferlab_original"):
            layer._inferlab_original = layer.forward
        layer._inferlab_hits = 0
        if variant == "stock":
            layer.forward = layer._inferlab_original
            continue

        def candidate(x, residual=None, *, mod=layer):
            if (residual is not None or x.shape != (512, 2816) or not x.is_contiguous()
                    or x.dtype != torch.bfloat16):
                return mod._inferlab_original(x, residual)
            output = torch.empty_like(x)
            compiled(x, mod.weight, output)
            mod._inferlab_hits += 1
            return output

        layer.forward = candidate
    return len(layers)


def counts(model):
    return [m._inferlab_hits for n, m in model.named_modules() if n.endswith(".input_layernorm")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") != "0":
        parser.error("Use an offline single-process engine for the in-memory callback.")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    text = "Answer with one city name only. What is the capital of France?"
    chat = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    prefix, suffix = chat.split(text)
    head = tokenizer.encode(prefix, add_special_tokens=False)
    tail = tokenizer.encode(text + suffix, add_special_tokens=False)
    filler = tokenizer.encode(" background", add_special_tokens=False)
    count = 512 - len(head) - len(tail)
    assert count > 0
    ids = head + (filler * count)[:count] + tail
    args.output.parent.mkdir(parents=True, exist_ok=True)
    config = dict(tensor_parallel_size=1, dtype="bfloat16", enforce_eager=True,
                  max_model_len=1024, max_num_seqs=1, max_num_batched_tokens=1024,
                  gpu_memory_utilization=0.92, attention_backend="TRITON_ATTN",
                  language_model_only=True, enable_prefix_caching=False, seed=20261128)
    llm = LLM(model=str(args.model), **config)
    params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)
    report = dict(model=args.model.name, config=config, input_ids=ids,
                  method="offline LLM.generate(), first warmup for each variant omitted",
                  requests=[])
    warm = set()
    for variant in ["stock", "tilelang", "stock", "tilelang", "tilelang", "stock",
                    "stock", "tilelang", "tilelang", "stock", "stock", "tilelang"]:
        llm.apply_model(functools.partial(select, variant=variant))
        start = time.perf_counter()
        result = llm.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)[0].outputs[0]
        elapsed_ms = (time.perf_counter() - start) * 1000
        hits = llm.apply_model(counts)[0]
        report["requests"].append(dict(variant=variant, warmup=variant not in warm,
                                       elapsed_ms=elapsed_ms, token_ids=list(result.token_ids),
                                       text=result.text, per_layer_hits=hits))
        warm.add(variant)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    measured = [r for r in report["requests"] if not r["warmup"]]
    report["median_ms"] = {v: statistics.median(r["elapsed_ms"] for r in measured if r["variant"] == v)
                           for v in ["stock", "tilelang"]}
    report["all_token_ids_equal"] = len({tuple(r["token_ids"]) for r in report["requests"]}) == 1
    report["all_answers_contain_paris"] = all("paris" in r["text"].lower() for r in report["requests"])
    report["all_outputs_eight_tokens"] = all(len(r["token_ids"]) == 8 for r in report["requests"])
    report["all_layer_hits_match"] = all(
        r["per_layer_hits"] == ([1] * 30 if r["variant"] == "tilelang" else [0] * 30)
        for r in report["requests"]
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for check in ("all_token_ids_equal", "all_answers_contain_paris",
                  "all_outputs_eight_tokens", "all_layer_hits_match"):
        if not report[check]:
            raise AssertionError(f"{check} failed. See the saved requests at {args.output}.")


if __name__ == "__main__":
    main()
