"""Directed causal Prefill input for the Q2048 PV accumulation comparison."""
import torch


def cancellation_input(inputs):
    q, k, v = (inputs[name] for name in ("q", "k", "v"))
    n, heads, dim = q.shape
    if (n, heads, dim) != (2048, 8, 512) or k.shape[1:3] != (32, 1):
        raise ValueError("The directed input requires the 31B global Q2048 view")
    rows = torch.arange(n)
    tiles = rows // 16
    # Adjacent tiles often share their maximum. The jump at position 1024
    # rescales the old accumulator by exp(-32.5) when that tile becomes visible.
    scores = (tiles // 2).float() * 0.5 + (rows >= 1024).float() * 32
    channel = torch.arange(dim)
    amplitude = (1 + (channel % 8).float() / 8) * (1 - 2 * (channel % 2))
    signal = (1 - 2 * (rows % 2)).float() + ((tiles % 5) - 2).float() / 64
    values = (signal[:, None] * amplitude[None, :]).bfloat16()
    keys = torch.zeros((n, dim), dtype=torch.bfloat16)
    keys[:, 0] = scores
    q.zero_()
    q[:, :, 0] = 1
    pages = inputs["block_table"][0, :n // 32].long()
    k[pages, :, 0, :] = keys.reshape(-1, 32, dim).to(k.device)
    v[pages, :, 0, :] = values.reshape(-1, 32, dim).to(v.device)
    # All heads select K[:,0]. With a causal prefix the FP32 reference is a
    # pair of prefix sums. Subtract one common maximum before taking exp.
    weights = (keys[:, 0].float() - keys[:, 0].float().max()).exp()
    gold = (weights[:, None] * values.float()).cumsum(0) / weights.cumsum(0)[:, None]
    return gold[:, None, :].expand(n, heads, dim)
