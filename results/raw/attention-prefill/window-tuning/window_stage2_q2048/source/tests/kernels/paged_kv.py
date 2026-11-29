"""C500 paged Attention checks for non-contiguous BF16 and FP8 KV storage."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import tempfile

import torch
from vllm.platforms import current_platform
from vllm.v1.attention.ops import triton_unified_attention as attn
from vllm.v1.kv_cache_interface import KVQuantMode


def reference(q, k, v, window):
    seq, kv_heads, dim = k.shape
    copies = q.shape[1] // kv_heads
    q = q.float().transpose(0, 1)
    k = k.repeat_interleave(copies, dim=1).transpose(0, 1)
    v = v.repeat_interleave(copies, dim=1).transpose(0, 1)
    gap = torch.arange(seq - q.shape[1], seq)[:, None] - torch.arange(seq)[None, :]
    mask = gap < 0
    if window:
        mask |= gap >= window
    scores = q @ k.transpose(1, 2) / math.sqrt(dim)
    return (scores.masked_fill(mask, -float("inf")).softmax(-1) @ v).transpose(0, 1)


def timed_attention(kwargs):
    calls = 24
    for _ in range(8):
        attn.unified_attention(**kwargs)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    batches = []
    for _ in range(10):
        start.record()
        for _ in range(calls):
            attn.unified_attention(**kwargs)
        end.record()
        end.synchronize()
        batches.append(start.elapsed_time(end) * 1000 / calls)

    with torch.profiler.profile(activities=[
        torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA
    ]) as profile:
        for _ in range(calls):
            attn.unified_attention(**kwargs)
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "attention-trace.json"
        profile.export_chrome_trace(str(path))
        trace = json.loads(path.read_bytes())
    kernels = [{"name": ev["name"], "start_us": ev["ts"], "duration_us": ev["dur"]}
               for ev in trace["traceEvents"] if ev.get("cat") == "kernel" and ev.get("ph") == "X"]
    if not kernels or any(kernel["duration_us"] <= 0 for kernel in kernels):
        raise RuntimeError("Missing timed device kernels in Kineto trace")
    return {"calls_per_batch": calls, "profiled_calls": calls,
            "stream_us_per_call": batches, "stream_p50_us_per_call": statistics.median(batches),
            "kernel_events": kernels,
            "summed_kernel_us_per_call": sum(k["duration_us"] for k in kernels) / calls,
            "kv_storage_bytes": {key: kwargs[key].untyped_storage().nbytes() for key in ("k", "v")},
            "descale_storage_bytes": {key: kwargs[key].untyped_storage().nbytes()
                                      for key in ("k_descale", "v_descale")}}


def check(block, dim, kv_heads, q_len, window, dtype, measure=False):
    seq = 257
    g = torch.Generator().manual_seed(481)
    q, k, v = [torch.randn(shape, generator=g).bfloat16() for shape in
               ((q_len, 8, dim), (seq, kv_heads, dim), (seq, kv_heads, dim))]
    pages = math.ceil(seq / block)
    # Reverse page order, leave unused physical pages, and end with a partial page.
    table = [2 * n + 1 for n in reversed(range(pages))]
    fp8 = dtype != torch.bfloat16
    scales = (0.125, 0.25) if fp8 else (1.0, 1.0)
    physical = []
    dequant = []
    for logical, scale in zip((k, v), scales):
        store = torch.full((2 * pages, block, kv_heads, dim), 17., dtype=torch.float32)
        for n, page in enumerate(table):
            piece = logical[n * block:(n + 1) * block]
            store[page, :len(piece)] = piece.float() / scale
        physical.append(store.to(dtype).to("cuda"))
        dequant.append((logical.float() / scale).to(dtype).float() * scale)
    expected = reference(q, *dequant, window)
    original = reference(q, k.float(), v.float(), window)
    q = q.to("cuda")
    actual = torch.empty_like(q)
    def index(data):
        return torch.tensor(data, device="cuda", dtype=torch.int32)
    def descale(scale):
        return torch.full((1, kv_heads), scale, device="cuda", dtype=torch.float32)
    kwargs = dict(
        q=q, k=physical[0], v=physical[1], out=actual, cu_seqlens_q=index([0, q_len]),
        max_seqlen_q=q_len, seqused_k=index([seq]), max_seqlen_k=seq, softmax_scale=dim**-0.5,
        causal=True, window_size=(window - 1, 0) if window else (-1, -1),
        block_table=index([table]), softcap=0.0, q_descale=None,
        k_descale=descale(scales[0]), v_descale=descale(scales[1]),
        kv_quant_mode=KVQuantMode.FP8_PER_TENSOR if fp8 else KVQuantMode.NONE)
    attn.unified_attention(**kwargs)
    result = actual.cpu().float()
    torch.testing.assert_close(result, expected, atol=0.025, rtol=0.03)
    return {"max_abs_error_vs_stored_kv": (result - expected).abs().max().item(),
            "max_abs_error_vs_unquantized_kv": (result - original).abs().max().item(),
            "physical_pages": 2 * pages, "logical_pages": pages,
            "final_page_unused_slots": pages * block - seq, "key_scale": scales[0], "value_scale": scales[1],
            **({"timing": timed_attention(kwargs)} if measure else {})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--measure-block16", action="store_true",
                        help="Measure only block 16 using device events and a separate Kineto capture")
    args = parser.parse_args()
    torch.set_num_threads(1)
    fp8 = current_platform.fp8_dtype()
    records = []
    report = {"device": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
              "module_sha256": hashlib.sha256(Path(attn.__file__).read_bytes()).hexdigest(),
              "seed": 481, "sequence_tokens": 257, "query_heads": 8, "rtol": 0.03, "atol": 0.025,
              "records": records}
    if args.measure_block16:
        report["probe_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream)
    for dtype in (torch.bfloat16, fp8):
        for block in ((16,) if args.measure_block16 else (16, 32, 64, 128)):
            for dim, heads, tokens, window in [(256, 2, 17, 48), (512, 1, 1, 0)]:
                row = {"dtype": str(dtype), "block_size": block, "head_dim": dim, "kv_heads": heads,
                       "query_tokens": tokens, "window": window}
                try:
                    row.update(check(block, dim, heads, tokens, window, dtype, args.measure_block16), status="pass")
                except Exception as e:
                    row.update(status="error", error=f"{type(e).__name__}: {e}")
                records.append(row)
                tmp = args.output.with_suffix(".tmp")
                tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                tmp.replace(args.output)
                print(row, flush=True)
    return 0 if all(r["status"] == "pass" for r in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
