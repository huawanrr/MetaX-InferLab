"""Measure unidirectional device-tensor copies across the visible C500 pairs."""

import argparse
import itertools
import json
import os
import random
import statistics
import time
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    devices = range(torch.cuda.device_count())
    if len(devices) != 4:
        raise ValueError("Expected four visible GPUs")
    sizes = [64 * 1024, 4 * 1024**2, 64 * 1024**2]
    cases = list(itertools.product(itertools.permutations(devices, 2), sizes))
    random.Random(201).shuffle(cases)
    collected = []
    for (source_id, dest_id), size in cases:
        source = torch.full((size,), source_id + 1, device=f"cuda:{source_id}", dtype=torch.uint8)
        output = torch.zeros_like(source, device=f"cuda:{dest_id}")
        times = []
        for sample in range(-3, 15):
            torch.cuda.synchronize(source_id)
            torch.cuda.synchronize(dest_id)
            start = time.perf_counter_ns()
            output.copy_(source, non_blocking=True)
            torch.cuda.synchronize(source_id)
            torch.cuda.synchronize(dest_id)
            duration = (time.perf_counter_ns() - start) / 1000
            if sample >= 0:
                times.append(duration)
        if not torch.all(output == source_id + 1).item():
            raise ValueError(f"Copy verification failed for {source_id} to {dest_id}")
        median = statistics.median(times)
        collected.append({"source": source_id, "destination": dest_id, "bytes": size,
                          "peer_access": torch.cuda.can_device_access_peer(source_id, dest_id),
                          "synchronized_us": times, "p50_us": median,
                          "effective_one_way_GB_s": size / (median * 1000)})
    report = {"torch": str(torch.__version__), "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "case_shuffle_seed": 201, "warmups": 3, "samples": 15,
              "timing": "one copy_ into a preallocated destination, wall time through synchronization on both devices",
              "cases": collected}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
