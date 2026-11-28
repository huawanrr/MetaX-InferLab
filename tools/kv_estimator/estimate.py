"""Gemma 4 text KV payload and vLLM 0.28 hybrid pool sizing (TP only)."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


def positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def local_heads(total, tp):
    positive(total, "head count")
    if max(total, tp) % min(total, tp):
        raise ValueError(f"{total} KV heads cannot be evenly partitioned/replicated across TP{tp}")
    return max(1, total // tp)


def estimate(config, *, tp, context, sequences=1, block=16, inflight=2048,
             pool_blocks=None, kv_dtype="bfloat16"):
    """Return per-rank byte counts for identical, independent sequences.

    The admission bound follows vLLM's ordinary multi-group hybrid allocator
    for the two pinned full/sliding Gemma 4 models. The budget assumes
    max_model_len=context, no speculative decoding, PP=DP=DCP=1.
    """
    for name, value in (("tp", tp), ("context", context), ("sequences", sequences),
                        ("block", block), ("inflight", inflight)):
        positive(value, name)
    if pool_blocks is not None:
        positive(pool_blocks, "pool_blocks")
    element_sizes = {"bfloat16": 2, "float16": 2, "fp8_e4m3_per_tensor": 1}
    if kv_dtype not in element_sizes:
        raise ValueError("unsupported KV cache storage format")
    cfg = config.get("text_config", config)
    if cfg.get("model_type") != "gemma4_text" or cfg.get("num_kv_shared_layers") != 0:
        raise ValueError("expected a Gemma 4 text config with no cross-layer KV sharing")
    if cfg.get("is_heterogeneous") or "per_layer_config" in cfg:
        raise ValueError("expected the flat text configuration used by the pinned revisions")
    layers = Counter(cfg["layer_types"])
    if set(layers) != {"full_attention", "sliding_attention"} or layers.total() != cfg["num_hidden_layers"]:
        raise ValueError("expected full and sliding layer types for every decoder layer")
    if cfg["num_attention_heads"] % tp:
        raise ValueError("query heads must be divisible by TP")
    if context > cfg["max_position_embeddings"]:
        raise ValueError("context exceeds the model position limit")
    window = positive(cfg["sliding_window"], "sliding_window")
    kv_heads = cfg["num_key_value_heads"]
    global_heads = (cfg.get("num_global_key_value_heads") or kv_heads) if cfg.get("attention_k_eq_v") else kv_heads
    dimensions = {
        "full_attention": (global_heads, cfg.get("global_head_dim") or cfg["head_dim"]),
        "sliding_attention": (kv_heads, cfg["head_dim"]),
    }
    bytes_per_token = {}
    for kind, (heads, dim) in dimensions.items():
        # K and V are stored separately, even when their projection weights are tied.
        bytes_per_token[kind] = 2 * local_heads(heads, tp) * positive(dim, "head_dim") * element_sizes[kv_dtype]

    page_bytes = max(bytes_per_token.values()) * block
    group_width = min(layers.values())
    if max(layers.values()) * 2 < group_width * 3:
        group_width = max(layers.values())

    groups = {}
    blocks_per_request = 0
    payload = 0
    for kind, (heads, dim) in dimensions.items():
        stride = bytes_per_token[kind]
        if page_bytes % (stride * block):
            raise ValueError("page-size padding is outside this estimator's model scope")
        block_tokens = page_bytes // stride
        retained_tokens = context
        admitted_blocks = ceil_div(context, block_tokens)
        if kind == "sliding_attention":
            retained_tokens = min(context, window)
            admission_tokens = min(context, window - 1 + inflight)
            admitted_blocks = ceil_div(admission_tokens, block_tokens) + 1
        group_count = ceil_div(layers[kind], group_width)
        group_payload = layers[kind] * retained_tokens * stride
        blocks_per_request += admitted_blocks * group_count
        payload += group_payload
        groups[kind] = {
            "layers": layers[kind], "kv_heads_total": heads,
            "kv_heads_per_rank": local_heads(heads, tp), "head_dim": dim,
            "bytes_per_token_per_layer": stride, "tokens_per_page": block_tokens,
            "groups": group_count, "retained_tokens_per_sequence": retained_tokens,
            "admission_blocks_per_group": admitted_blocks,
            "payload_bytes_per_sequence_per_rank": group_payload,
        }

    block_bytes = page_bytes * group_width
    output = {
        "tp": tp, "max_model_len": context, "sequences": sequences, "kv_dtype": kv_dtype,
        "base_block_size": block, "max_in_flight_tokens": inflight, "sliding_window": window,
        "groups": groups, "pool_bytes_per_block_per_rank": block_bytes,
        "admission_blocks_per_sequence": blocks_per_request,
        "payload_bytes_per_rank": payload * sequences,
        "admission_bytes_per_rank": blocks_per_request * block_bytes * sequences,
    }
    if pool_blocks is not None:
        output.update({
            "pool_blocks": pool_blocks, "pool_bytes_per_rank": pool_blocks * block_bytes,
            "max_concurrency_from_pool": pool_blocks / blocks_per_request,
            "token_capacity_from_pool": pool_blocks * context // blocks_per_request,
        })
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--tp", type=int, required=True)
    parser.add_argument("--context", type=int, required=True, help="request length and engine max_model_len")
    parser.add_argument("--sequences", type=int, default=1)
    parser.add_argument("--block", type=int, default=16)
    parser.add_argument("--inflight", type=int, default=2048, help="max in-flight tokens used in admission sizing")
    parser.add_argument("--pool-blocks", type=int, help="num_gpu_blocks from vllm:cache_config_info")
    parser.add_argument("--kv-dtype", choices=("bfloat16", "float16", "fp8_e4m3_per_tensor"),
                        default="bfloat16", help="K/V storage only; per-tensor scales are outside the pool")
    args = parser.parse_args()
    try:
        config_bytes = args.config.read_bytes()
        result = estimate(json.loads(config_bytes), tp=args.tp, context=args.context,
                          sequences=args.sequences, block=args.block, inflight=args.inflight,
                          pool_blocks=args.pool_blocks, kv_dtype=args.kv_dtype)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    result["config_sha256"] = hashlib.sha256(config_bytes).hexdigest()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
