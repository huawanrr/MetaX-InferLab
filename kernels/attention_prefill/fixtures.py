"""31B TP4 text-attention inputs and a CPU FP32 reference in bounded chunks."""
from itertools import accumulate
import math
from pathlib import Path
import sys

import torch


def reference(q, k, v, window, chunk=32):
    """Compute every output with the suffix-aligned causal mask and Gemma scale 1."""
    n, kv_heads, dim = k.shape
    count, heads, _ = q.shape
    group = heads // kv_heads
    result = torch.empty(q.shape, dtype=torch.float32)
    k, v = k.float(), v.float()
    for start in range(0, count, chunk):
        stop = min(start + chunk, count)
        query_positions = torch.arange(n - count + start, n - count + stop)
        begin = max(0, int(query_positions[0]) - window + 1) if window else 0
        end = int(query_positions[-1]) + 1
        gap = query_positions[:, None] - torch.arange(begin, end)[None, :]
        masked = (gap < 0) | ((gap >= window) if window else False)
        for head in range(kv_heads):
            slab = slice(head * group, (head + 1) * group)
            scores = q[start:stop, slab].float() @ k[begin:end, head].T
            weights = scores.masked_fill(masked[:, None, :], -float("inf")).softmax(-1)
            result[start:stop, slab] = weights @ v[begin:end, head]
    return result


def cache_views(backend, blocks, block, heads, dim):
    shape = tuple(backend.get_kv_cache_shape(blocks, block, heads, dim, "auto"))
    try:
        order = tuple(backend.get_kv_cache_stride_order())
    except (AttributeError, NotImplementedError):
        order = tuple(range(len(shape)))
    layout = torch.full([shape[i] for i in order], 17, device="cuda", dtype=torch.bfloat16)
    kv = layout.permute([order.index(i) for i in range(len(shape))])
    if shape != (blocks, heads, block, 2 * dim):
        raise ValueError(f"Unexpected MetaX backend KV shape {shape}")
    return kv.transpose(1, 2).split(dim, dim=-1)


def make_inputs(lengths, queries, dim, heads, window, block, backend, segmented=False, *, query_heads=8):
    support = str(Path(__file__).resolve().parents[2] / "tests/kernels")
    if support not in sys.path:
        sys.path.insert(0, support)
    from paged_kv import reference as small_reference
    from vllm.v1.kv_cache_interface import KVQuantMode

    seed = torch.Generator().manual_seed(481)
    pages = [math.ceil(n / block) for n in lengths]
    total_pages = sum(pages)
    # As in the original paged KV test, valid physical pages are shuffled and separated
    # by sentinel pages. The extra page 0 is never valid; padding uses it.
    labels = [2*i+1 for i in reversed(range(total_pages))]
    shape = (2 * total_pages + 1, block, heads, dim)
    key_cpu = torch.full(shape, 17, dtype=torch.bfloat16)
    val_cpu = torch.full_like(key_cpu, -19)
    tables, q_rows, expected = [], [], []
    for n, nq, npages in zip(lengths, queries, pages):
        table, labels = labels[:npages], labels[npages:]
        tables.append(table + [0] * (max(pages) - npages))
        # Synthetic post-projection activations. Moderate Q/K magnitudes exercise
        # softmax across many tokens even with the actual service's scale of 1.
        q = (torch.randn((nq, query_heads, dim), generator=seed) * 0.25).bfloat16()
        k = (torch.randn((n, heads, dim), generator=seed) * 0.25).bfloat16()
        v = torch.randn((n, heads, dim), generator=seed).bfloat16()
        for page_no, phys in enumerate(table):
            start = page_no * block
            end = min(start + block, n)
            key_cpu[phys, :end-start] = k[start:end]
            val_cpu[phys, :end-start] = v[start:end]
        gold = reference(q, k, v, window)
        if n <= 512:
            # The reusable oracle divides by sqrt(dim). Scale Q in FP32 to
            # compare it at Gemma's scale of 1, without requantizing the input.
            independent = small_reference(q.float() * math.sqrt(dim), k.float(), v.float(), window)
            torch.testing.assert_close(gold, independent, atol=2e-5, rtol=2e-5)
        q_rows.append(q)
        expected.append(gold)
    key, val = cache_views(backend, shape[0], block, heads, dim)
    key.copy_(key_cpu)
    val.copy_(val_cpu)
    query = torch.cat(q_rows).cuda()
    def index(data):
        return torch.tensor(data, device="cuda", dtype=torch.int32)
    scale = torch.ones((len(lengths), heads), dtype=torch.float32, device="cuda")
    kwargs = dict(q=query, k=key, v=val, out=torch.empty_like(query),
                  cu_seqlens_q=index([0, *accumulate(queries)]), max_seqlen_q=max(queries),
                  seqused_k=index(lengths), max_seqlen_k=max(lengths), softmax_scale=1.0,
                  causal=True, window_size=(window-1, 0) if window else (-1, -1), block_table=index(tables),
                  softcap=0.0, q_descale=None, k_descale=scale, v_descale=scale, kv_quant_mode=KVQuantMode.NONE)
    if segmented:
        segments = 4
        dims = (sum(queries), query_heads, segments)
        kwargs.update(seq_threshold_3D=16, num_par_softmax_segments=segments,
                      softmax_segm_output=torch.empty((*dims, dim), device="cuda", dtype=torch.float32),
                      softmax_segm_max=torch.empty(dims, device="cuda", dtype=torch.float32),
                      softmax_segm_expsum=torch.empty(dims, device="cuda", dtype=torch.float32))
    return kwargs, torch.cat(expected)
