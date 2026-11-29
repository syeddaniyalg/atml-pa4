import math

import torch
import torch.nn.functional as F


def dense_attention(q, k, v, mask=None, causal=True):
    L, S = q.shape[-2], k.shape[-2]
    s = (q @ k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)
    allowed = torch.ones(L, S, dtype=torch.bool, device=q.device)
    if causal:
        allowed = torch.tril(allowed, diagonal=S - L)
    if mask is not None:
        allowed = allowed & mask
    s = s.float().masked_fill(~allowed, float("-inf"))
    m = s.amax(-1, keepdim=True)
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    p = torch.exp(s - m)
    p = p / p.sum(-1, keepdim=True).clamp(min=1e-30)
    return p.to(v.dtype) @ v


def _tile_mask(qs, qe, ks, ke, device):
    i = torch.arange(qs, qe, device=device)[:, None]
    j = torch.arange(ks, ke, device=device)[None, :]
    return j <= i


class TiledAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, tile):
        B, H, L, D = q.shape
        scale = D ** -0.5
        o = torch.empty(B, H, L, D, device=q.device, dtype=torch.float32)
        lse = torch.empty(B, H, L, device=q.device, dtype=torch.float32)
        for qs in range(0, L, tile):
            qe = min(L, qs + tile)
            qi = q[:, :, qs:qe].float()
            m = torch.full((B, H, qe - qs), float("-inf"), device=q.device)
            l = torch.zeros(B, H, qe - qs, device=q.device)
            acc = torch.zeros(B, H, qe - qs, D, device=q.device)
            for ks in range(0, qe, tile):
                ke = min(qe, ks + tile)
                s = (qi @ k[:, :, ks:ke].float().transpose(-1, -2)) * scale
                if ke > qs:
                    s = s.masked_fill(~_tile_mask(qs, qe, ks, ke, q.device), float("-inf"))
                m_new = torch.maximum(m, s.amax(-1))
                m_safe = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
                alpha = torch.exp(m - m_safe)
                p = torch.exp(s - m_safe[..., None])
                l = alpha * l + p.sum(-1)
                acc = alpha[..., None] * acc + p @ v[:, :, ks:ke].float()
                m = m_new
            o[:, :, qs:qe] = acc / l.clamp(min=1e-30)[..., None]
            lse[:, :, qs:qe] = m + torch.log(l.clamp(min=1e-30))
        out = o.to(q.dtype)
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.tile = tile
        return out

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse = ctx.saved_tensors
        tile = ctx.tile
        B, H, L, D = q.shape
        scale = D ** -0.5
        dq = torch.zeros(B, H, L, D, device=q.device)
        dk = torch.zeros(B, H, L, D, device=q.device)
        dv = torch.zeros(B, H, L, D, device=q.device)
        for qs in range(0, L, tile):
            qe = min(L, qs + tile)
            qi, doi, oi = q[:, :, qs:qe].float(), do[:, :, qs:qe].float(), o[:, :, qs:qe].float()
            Di = (doi * oi).sum(-1)
            li = lse[:, :, qs:qe]
            for ks in range(0, qe, tile):
                ke = min(qe, ks + tile)
                kj, vj = k[:, :, ks:ke].float(), v[:, :, ks:ke].float()
                s = (qi @ kj.transpose(-1, -2)) * scale
                p = torch.exp(s - li[..., None])
                if ke > qs:
                    p = p.masked_fill(~_tile_mask(qs, qe, ks, ke, q.device), 0.0)
                dv[:, :, ks:ke] += p.transpose(-1, -2) @ doi
                dp = doi @ vj.transpose(-1, -2)
                ds = p * (dp - Di[..., None])
                dq[:, :, qs:qe] += (ds @ kj) * scale
                dk[:, :, ks:ke] += (ds.transpose(-1, -2) @ qi) * scale
        return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), None


def tiled_attention(q, k, v, tile=128):
    return TiledAttention.apply(q, k, v, tile)


BACKENDS = ["FLASH_ATTENTION", "EFFICIENT_ATTENTION", "MATH", "CUDNN_ATTENTION"]


def sdpa(q, k, v, backend=None):
    if backend is None:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    from torch.nn.attention import SDPBackend, sdpa_kernel
    with sdpa_kernel(getattr(SDPBackend, backend)):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)


def dispatched_backend(q, k, v):
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        F.scaled_dot_product_attention(q, k, v, is_causal=True)
    names = " ".join(e.key for e in prof.key_averages())
    for key, label in [("flash", "FLASH_ATTENTION"), ("efficient", "EFFICIENT_ATTENTION"), ("cudnn", "CUDNN_ATTENTION"), ("math", "MATH")]:
        if f"_scaled_dot_product_{key}" in names:
            return label
    return "MATH" if "bmm" in names or "softmax" in names else "unknown"


def score_bytes(B, H, L, itemsize):
    return B * H * L * L * itemsize


def tile_bytes(B, H, tile, D):
    return B * H * (tile * tile + 2 * tile * D + 2 * tile) * 4


def pair_count_causal(L):
    return L * (L + 1) // 2


def math_ok(x):
    return bool(torch.isfinite(x).all().item()) if x is not None else None


def errs(x, ref):
    d = (x.double() - ref.double())
    return dict(max_abs=d.abs().max().item(), mean_abs=d.abs().mean().item(), rel_fro=(d.norm() / ref.double().norm().clamp(min=1e-30)).item())


def ceil_div(a, b):
    return math.ceil(a / b)
