"""Time the installed vLLM host-side block free list with a single KV group."""

import argparse
import hashlib
import json
import math
import random
import statistics
import time
from pathlib import Path

from vllm.v1.core import block_pool


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    sequence = 4097
    sizes = (16, 32, 64, 128)
    samples = {size: [] for size in sizes}
    pools = {size: block_pool.BlockPool(num_gpu_blocks=2048, enable_caching=False,
                                       hash_block_size=size) for size in sizes}
    initial = {size: pool.get_num_free_blocks() for size, pool in pools.items()}
    rng = random.Random(802)
    for repeat in range(-10, 100):
        order = list(sizes)
        rng.shuffle(order)
        for size in order:
            blocks = math.ceil(sequence / size)
            pool = pools[size]
            start = time.perf_counter_ns()
            allocated = pool.get_new_blocks(blocks)
            split = time.perf_counter_ns()
            pool.free_blocks(allocated)
            end = time.perf_counter_ns()
            if pool.get_num_free_blocks() != initial[size] or len(allocated) != blocks:
                raise RuntimeError(f"Incorrect pool size after release for block size {size}")
            if repeat >= 0:
                samples[size].append(((split - start) / 1000, (end - split) / 1000))
    result = {"sequence_tokens": sequence, "pool_blocks": 2048, "prefix_caching": False,
              "seed": 802, "warmups_per_configuration": 10, "samples_per_configuration": 100,
              "vllm_block_pool_sha256": hashlib.sha256(Path(block_pool.__file__).read_bytes()).hexdigest(),
              "unit": "CPU wall microseconds for one bulk allocation or free", "cases": []}
    for size, records in samples.items():
        blocks = math.ceil(sequence / size)
        result["cases"].append({
            "block_tokens": size, "allocated_blocks": blocks, "unused_token_slots": blocks * size - sequence,
            "allocation_p50_us": statistics.median(v[0] for v in records),
            "release_p50_us": statistics.median(v[1] for v in records),
            "allocation_release_samples_us": records,
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
