import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal(T, d):
    pos = torch.arange(T)[:, None].float()
    div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
    pe = torch.zeros(T, d)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


def window_mask(T, W, device):
    i = torch.arange(T, device=device)[:, None]
    j = torch.arange(T, device=device)[None, :]
    return (j <= i) & (i - j < W)


def dilated_mask(T, W, dil, heads, device):
    i = torch.arange(T, device=device)[:, None]
    j = torch.arange(T, device=device)[None, :]
    local = (j <= i) & (i - j < W)
    dl = (j <= i) & ((i - j) % dil == 0) & ((i - j) <= dil * (W - 1))
    half = heads // 2
    return torch.stack([local] * half + [dl] * (heads - half))


def causal_linear(q, k, v, chunk=64, eps=1e-6):
    q, k, v = F.elu(q.float()) + 1, F.elu(k.float()) + 1, v.float()
    B, H, T, D = q.shape
    pad = (-T) % chunk
    if pad:
        q, k, v = [F.pad(x, (0, 0, 0, pad)) for x in (q, k, v)]
    n = q.shape[2] // chunk
    qc, kc, vc = [x.view(B, H, n, chunk, -1) for x in (q, k, v)]
    kv = torch.einsum("bhncd,bhnce->bhnde", kc, vc)
    kv_prev = torch.cumsum(kv, dim=2) - kv
    z = kc.sum(3)
    z_prev = torch.cumsum(z, dim=2) - z
    tri = torch.tril(torch.ones(chunk, chunk, device=q.device))
    sc = torch.einsum("bhncd,bhnmd->bhncm", qc, kc) * tri
    num = torch.einsum("bhncd,bhnde->bhnce", qc, kv_prev) + torch.einsum("bhncm,bhnme->bhnce", sc, vc)
    den = torch.einsum("bhncd,bhnd->bhnc", qc, z_prev) + sc.sum(-1)
    out = num / (den[..., None] + eps)
    return out.reshape(B, H, n * chunk, -1)[:, :, :T]


def linear_reference(q, k, v, eps=1e-6):
    q, k, v = F.elu(q.float()) + 1, F.elu(k.float()) + 1, v.float()
    T = q.shape[2]
    s = (q @ k.transpose(-1, -2)) * torch.tril(torch.ones(T, T, device=q.device))
    return (s @ v) / (s.sum(-1, keepdim=True) + eps)


def topk_attention(q, k, v, kk):
    T = q.shape[2]
    s = (q @ k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=q.device))
    s = s.masked_fill(~causal, float("-inf"))
    if T > kk:
        thr = s.topk(kk, dim=-1).values[..., -1:]
        s = s.masked_fill(s < thr, float("-inf"))
    return torch.softmax(s.float(), dim=-1).to(v.dtype) @ v


class Attention(nn.Module):
    def __init__(self, d, heads, kind, cfg):
        super().__init__()
        self.h, self.kind, self.cfg = heads, kind, cfg
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self._masks = {}

    def mask(self, kind, T, device):
        key = (kind, T, str(device))
        if key not in self._masks:
            c = self.cfg
            self._masks[key] = window_mask(T, c["window"], device) if kind == "window" else dilated_mask(T, c["window"], c["dilation"], self.h, device)
        return self._masks[key]

    def op(self, q, k, v, kind):
        if kind == "dense":
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if kind in ("window", "dilated"):
            return F.scaled_dot_product_attention(q, k, v, attn_mask=self.mask(kind, q.shape[2], q.device))
        if kind == "linear":
            return causal_linear(q, k, v, self.cfg["linear_chunk"]).to(q.dtype)
        if kind == "topk":
            return topk_attention(q, k, v, self.cfg["topk"])
        raise ValueError(kind)

    def forward(self, x, kind=None):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        o = self.op(q, k, v, kind or self.kind)
        return self.out(o.transpose(1, 2).reshape(B, T, D))


class Block(nn.Module):
    def __init__(self, d, heads, mult, kind, cfg):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attention(d, heads, kind, cfg)
        self.mlp = nn.Sequential(nn.Linear(d, mult * d), nn.GELU(), nn.Linear(mult * d, d))

    def forward(self, x, kind=None):
        x = x + self.attn(self.ln1(x), kind)
        return x + self.mlp(self.ln2(x))


class TinyLM(nn.Module):
    def __init__(self, cfg, kind, max_len=8192):
        super().__init__()
        d = cfg["d_model"]
        self.kind = kind
        self.emb = nn.Embedding(cfg["vocab"], d)
        self.register_buffer("pe", sinusoidal(max_len, d), persistent=False)
        self.blocks = nn.ModuleList([Block(d, cfg["heads"], cfg["mlp_mult"], kind, cfg) for _ in range(cfg["layers"])])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, 64)

    def forward(self, tokens, kind=None):
        x = self.emb(tokens) + self.pe[: tokens.shape[1]]
        for b in self.blocks:
            x = b(x, kind)
        return self.head(self.ln(x))


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
