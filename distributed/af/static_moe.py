"""Static 2+2 attention/expert inference on four visible devices.

Two independent attention inputs use full hidden vectors. Each token is
dispatched once to its top-1 expert, and the indexed return restores its order.
Run with --device cpu for a small correctness rehearsal without CUDA.
"""

import argparse
import json
import os
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F


class Layer:
    def __init__(self, args, placement, dtype):
        self.cpu = args.device == "cpu"
        devices = ["cpu"] * 4 if self.cpu else [f"cuda:{number}" for number in placement]
        self.attention_devices, self.expert_devices = devices[:2], devices[2:]
        self.devices = sorted(set(devices))
        rng = torch.Generator().manual_seed(args.seed)

        def random(*shape, scale=1):
            return (torch.randn(shape, generator=rng) * scale).to(dtype)

        width = args.hidden
        self.heads = args.heads
        self.tokens = args.tokens
        self.inputs = [
            tuple(random(args.heads, args.tokens, width // args.heads).to(d) for _ in range(3))
            for d in self.attention_devices
        ]
        mask = torch.ones((args.tokens, args.tokens), dtype=torch.bool).triu(1)
        self.mask = [mask.to(d) for d in self.attention_devices]
        router = random(width, 2, scale=width**-0.5)
        self.routers = [router.to(d) for d in self.attention_devices]
        # Two distinct, reproducible expert MLPs. Distributed and colocated
        # paths receive copies of exactly the same weights.
        weights = [(random(width, args.ffn, scale=width**-0.5),
                    random(args.ffn, width, scale=args.ffn**-0.5)) for _ in range(2)]
        self.remote_weights = [tuple(w.to(d) for w in ws)
                               for ws, d in zip(weights, self.expert_devices)]
        self.local_weights = [[tuple(w.to(d) for w in ws) for ws in weights]
                              for d in self.attention_devices]

    def sync(self):
        if not self.cpu:
            for device in self.devices:
                torch.cuda.synchronize(device)

    def run(self, split, instrument=False):
        times = {}

        def step(label, operation):
            if not instrument:
                return operation()
            start = time.perf_counter_ns()
            value = operation()
            submitted = time.perf_counter_ns()
            self.sync()
            finished = time.perf_counter_ns()
            times[label] = {"wall_ms": (finished - start) / 1e6,
                            "submit_ms": (submitted - start) / 1e6,
                            "wait_ms": (finished - submitted) / 1e6}
            return value

        def attention():
            hidden = []
            for (q, k, v), mask in zip(self.inputs, self.mask):
                logits = (q @ k.transpose(-1, -2)) * (q.size(-1)**-0.5)
                probs = logits.float().masked_fill(mask, -torch.inf).softmax(-1).to(v.dtype)
                hidden.append((probs @ v).transpose(0, 1).reshape(self.tokens, -1))
            return hidden

        hidden = step("attention", attention)

        def route():
            indices, chunks = [], []
            for x, router in zip(hidden, self.routers):
                chosen = (x @ router).argmax(dim=-1)
                per_expert = [(chosen == e).nonzero().flatten() for e in range(2)]
                indices.append(per_expert)
                chunks.append([x.index_select(0, ix) for ix in per_expert])
            return indices, chunks

        indices, chunks = step("router_and_pack", route)
        if split:
            chunks = step("send_to_experts", lambda: [
                [buffer.to(device, non_blocking=True) for buffer, device in zip(row, self.expert_devices)]
                for row in chunks
            ])

        def experts():
            returns = [[], []]
            for e in range(2):
                if split:
                    x = torch.cat([chunks[0][e], chunks[1][e]])
                    up, down = self.remote_weights[e]
                    result = F.silu(x @ up) @ down
                    sizes = [row[e].size(0) for row in chunks]
                    for row, block in zip(returns, result.split(sizes)):
                        row.append(block)
                else:
                    for a, row in enumerate(returns):
                        up, down = self.local_weights[a][e]
                        row.append(F.silu(chunks[a][e] @ up) @ down)
            return returns

        returns = step("experts", experts)
        if split:
            returns = step("send_to_attention", lambda: [
                [block.to(d, non_blocking=True) for block in row]
                for d, row in zip(self.attention_devices, returns)
            ])

        def restore():
            outputs = [torch.empty_like(x) for x in hidden]
            for output, row, ix in zip(outputs, returns, indices):
                for block, positions in zip(row, ix):
                    output.index_copy_(0, positions, block)
            return outputs

        outputs = step("restore_token_order", restore)
        return outputs, [[ix.numel() for ix in row] for row in indices], times


@torch.inference_mode()
def benchmark(args, placement):
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    layer = Layer(args, placement, dtype)
    reference, counts, _ = layer.run(False)
    actual, split_counts, _ = layer.run(True)
    assert counts == split_counts and all(sum(row) == args.tokens for row in counts)
    if not all(sum(row[e] for row in counts) > 0 for e in range(2)):
        raise ValueError(f"Both experts must receive tokens: {counts}")
    maximum = []
    tolerances = (0.015625, 0.00390625) if dtype == torch.bfloat16 else (1e-4, 1e-5)
    for x, y in zip(actual, reference):
        torch.testing.assert_close(x, y, rtol=tolerances[0], atol=tolerances[1])
        maximum.append(float((x.float() - y.float()).abs().max()))
    samples = {"colocated": [], "split": []}
    profiles = {key: [] for key in samples}
    # Alternate order in each pair to distribute warm-up/clock drift.
    for i in range(-args.warmup, args.samples):
        order = [False, True] if i % 2 == 0 else [True, False]
        for split in order:
            key = "split" if split else "colocated"
            layer.sync()
            start = time.perf_counter_ns()
            outputs, _, _ = layer.run(split)
            layer.sync()
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if i >= 0:
                samples[key].append(elapsed)
            del outputs
    for i in range(args.profile_samples):
        for split in ([False, True] if i % 2 == 0 else [True, False]):
            layer.sync()
            _, _, timings = layer.run(split, instrument=True)
            profiles["split" if split else "colocated"].append(timings)
    return {
        "placement_attention_then_experts": placement, "routes_by_attention_and_expert": counts,
        "correct": True, "max_abs_errors_by_attention": maximum,
        "validation_rtol": tolerances[0], "validation_atol": tolerances[1],
        "bytes_each_direction_all_tokens": 2 * args.tokens * args.hidden * torch.empty((), dtype=dtype).element_size(),
        "end_to_end_ms": samples, "end_to_end_median_ms": {k: statistics.median(v) for k, v in samples.items()},
        "synchronously_profiled_stages": profiles,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="bf16")
    parser.add_argument("--tokens", type=int, default=128, help="tokens in each attention sequence")
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--ffn", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--profile-samples", type=int, default=7)
    parser.add_argument("--placements", nargs="+", default=["0,1,2,3", "0,2,1,3"])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if min(args.tokens, args.hidden, args.heads, args.ffn, args.samples, args.profile_samples) < 1:
        parser.error("dimensions and sample counts must be positive")
    if args.hidden % args.heads or args.warmup < 0:
        parser.error("hidden must be divisible by heads, and warmups must be non-negative")
    if args.output.exists():
        parser.error("choose an unused output filename")
    placements = [list(map(int, p.split(","))) for p in args.placements]
    if any(sorted(p) != [0, 1, 2, 3] for p in placements):
        parser.error("every placement must be a permutation of 0,1,2,3")
    if args.device == "cuda" and torch.cuda.device_count() != 4:
        parser.error("expose exactly four devices")
    report = {
        "started_utc": datetime.now(timezone.utc).isoformat(), "torch": torch.__version__,
        "device_names": [torch.cuda.get_device_name(i) for i in range(4)] if args.device == "cuda" else ["cpu"],
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "args": {k: v for k, v in vars(args).items() if k != "output"},
        "cases": [benchmark(args, p) for p in placements],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
    for case in report["cases"]:
        print(case["placement_attention_then_experts"], case["end_to_end_median_ms"], flush=True)


if __name__ == "__main__":
    main()
