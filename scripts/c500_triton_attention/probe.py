"""Compare MetaX Triton attention with a float32 causal GQA reference."""
import sys

import torch
from vllm.v1.attention.ops import triton_unified_attention as attn

def check(head_size, kv_heads, q_len, block_size, window):
    seq_len = 96
    heads = 8
    torch.manual_seed(31)
    device = "cuda:0"
    q = torch.randn(q_len, heads, head_size, dtype=torch.bfloat16, device=device)
    k = torch.randn(seq_len, kv_heads, head_size, dtype=torch.bfloat16, device=device)
    v = torch.randn_like(k)
    out = torch.empty_like(q)
    kv_shape = (-1, block_size, kv_heads, head_size)
    scale = head_size**-0.5
    int_tensor = lambda values: torch.tensor(values, dtype=torch.int32, device=device)
    descale = torch.ones((1, kv_heads), dtype=torch.float32, device=device)
    attn.unified_attention(
        q=q, k=k.reshape(kv_shape), v=v.reshape(kv_shape), out=out,
        cu_seqlens_q=int_tensor([0, q_len]), max_seqlen_q=q_len,
        seqused_k=int_tensor([seq_len]), max_seqlen_k=seq_len,
        softmax_scale=scale, causal=True, window_size=(window - 1, 0) if window else (-1, -1),
        block_table=int_tensor([list(range(seq_len // block_size))]),
        softcap=0.0, q_descale=None, k_descale=descale, v_descale=descale,
    )
    q_ref = q.cpu().float().transpose(0, 1)
    k_ref = k.cpu().float().repeat_interleave(heads // kv_heads, dim=1).transpose(0, 1)
    v_ref = v.cpu().float().repeat_interleave(heads // kv_heads, dim=1).transpose(0, 1)
    distance = torch.arange(seq_len - q_len, seq_len)[:, None] - torch.arange(seq_len)[None, :]
    masked = distance < 0
    if window:
        masked |= distance >= window
    scores = ((q_ref @ k_ref.transpose(1, 2)) * scale).masked_fill(masked, -float("inf"))
    expected = (scores.softmax(-1) @ v_ref).transpose(0, 1)
    actual = out.cpu().float()
    torch.testing.assert_close(actual, expected, atol=0.025, rtol=0.03)
    return (actual - expected).abs().max().item()

print(f"Attention module: {attn.__file__}", flush=True)
failed = False
for case in ((256,4,32,16,48), (512,1,32,16,0), (512,1,1,16,0), (512,1,32,32,0)):
    try:
        error = check(*case)
        print(f"PASS {case}: max_abs_error={error:.6f}", flush=True)
    except Exception as exc:
        print(f"FAIL {case}: {exc}", flush=True)
        failed = True
sys.exit(failed)
