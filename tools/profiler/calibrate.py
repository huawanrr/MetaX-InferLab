"""Empirical reference rates on one C500. Outputs decimal units."""
import json
import statistics
import sys
from pathlib import Path
import torch


def measure(operation):
    for _ in range(10):
        operation()
    torch.cuda.synchronize()
    samples = []
    for _ in range(12):
        a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record()
        for _ in range(8):
            operation()
        b.record()
        b.synchronize()
        samples.append(a.elapsed_time(b) * 1000 / 8)
    return samples


def main():
    assert torch.cuda.device_count() == 1 and "C500" in torch.cuda.get_device_name()
    # No device is left with uninitialized inputs in these timing references.
    n = 8192
    left = torch.ones((n, n), device="cuda", dtype=torch.bfloat16)
    right = torch.ones_like(left)
    out = torch.empty_like(right)
    mm = measure(lambda: torch.mm(left, right, out=out))
    assert out[0, 0].item() == n
    copied = measure(lambda: out.copy_(left))
    assert out[0, 0].item() == 1
    data = dict(n=n, dtype="bfloat16", input="ones", warmups=10, inner=8,
                mm_us=mm, copy_us=copied,
                dense_reference_TFLOP_s=2 * n**3 / statistics.median(mm) / 1e6,
                copy_reference_GB_s=4 * n**2 / statistics.median(copied) / 1e3)
    Path(sys.argv[1]).write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
