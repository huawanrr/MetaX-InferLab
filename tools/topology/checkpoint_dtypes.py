"""List stored tensor dtypes and explicit KV scales in a sharded safetensors checkpoint."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import struct


SCALE_NAME = re.compile(r"(?:^|\.)(?:[kv]_(?:cache_)?scale|kv_scale)(?:\.|$)", re.I)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    index = json.loads((args.model / "model.safetensors.index.json").read_bytes())["weight_map"]
    seen = set()
    counts, sizes = Counter(), Counter()
    shards, scales = {}, []
    for filename in sorted(set(index.values())):
        with (args.model / filename).open("rb") as stream:
            length, = struct.unpack("<Q", stream.read(8))
            header = json.loads(stream.read(length))
        header.pop("__metadata__", None)
        for key, tensor in header.items():
            if key in seen or index.get(key) != filename:
                raise ValueError(f"Tensor does not match the weight index: {key}")
            seen.add(key)
            counts[tensor["dtype"]] += 1
            start, end = tensor["data_offsets"]
            sizes[tensor["dtype"]] += end - start
            if SCALE_NAME.search(key):
                scales.append(key)
        shards[filename] = len(header)
    if seen != set(index):
        raise ValueError("The shard headers did not account for every indexed tensor")
    print(json.dumps({
        "model": args.model.name,
        "method": "safetensors headers cross-checked against the weight_map index",
        "tensor_count": len(seen), "shard_tensor_counts": shards,
        "tensor_counts_by_storage_dtype": counts, "payload_bytes_by_storage_dtype": sizes,
        "explicit_k_or_v_scale_tensor_names": scales,
        "scale_name_pattern": "component k_scale, v_scale, k_cache_scale, v_cache_scale or kv_scale",
    }, indent=2))


if __name__ == "__main__":
    main()
