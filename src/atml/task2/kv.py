import torch

from ..task1.quant import pack


def layer_kv(cache, i):
    if hasattr(cache, "layers"):
        return cache.layers[i].keys, cache.layers[i].values
    return cache.key_cache[i], cache.value_cache[i]


def set_layer_kv(cache, i, k, v):
    if hasattr(cache, "layers"):
        cache.layers[i].keys, cache.layers[i].values = k, v
    else:
        cache.key_cache[i], cache.value_cache[i] = k, v


def n_layers(cache):
    return len(cache.layers) if hasattr(cache, "layers") else len(cache.key_cache)


def clone(cache):
    from transformers import DynamicCache
    c = DynamicCache()
    for i in range(n_layers(cache)):
        k, v = layer_kv(cache, i)
        c.update(k.clone(), v.clone(), i)
    return c


def from_tensors(kvs):
    from transformers import DynamicCache
    c = DynamicCache()
    for i, (k, v) in enumerate(kvs):
        c.update(k, v, i)
    return c


def gather_positions(cache, idx):
    for i in range(n_layers(cache)):
        k, v = layer_kv(cache, i)
        ix = idx[i] if isinstance(idx, (list, tuple)) else idx
        if ix.dim() == 1:
            set_layer_kv(cache, i, k[:, :, ix].contiguous(), v[:, :, ix].contiguous())
        else:
            g = ix[None, :, :, None].expand(k.shape[0], -1, -1, k.shape[-1])
            set_layer_kv(cache, i, torch.gather(k, 2, g).contiguous(), torch.gather(v, 2, g).contiguous())


def channels(cfg):
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    return cfg.num_hidden_layers, cfg.num_key_value_heads, hd


def m_bits(L, b, cfg, g=64):
    nl, H, d = channels(cfg)
    C = 2 * nl * H * d
    return C * ((L // g) * (g * b // 8 + 4) + 2 * (L % g))


def m16(L, cfg):
    nl, H, d = channels(cfg)
    return 4 * nl * H * d * L


def evict_bytes(P, cfg, index_bytes, independent):
    nl, H, d = channels(cfg)
    payload = 2 * (2 * nl * H * d) * P
    idx = nl * H * P * index_bytes if independent else 0
    return payload + idx


def max_evict_positions(L, budget, cfg, index_bytes, independent):
    P = L
    while P > 0 and evict_bytes(P, cfg, index_bytes, independent) > budget:
        P -= 1
    return P


def hybrid_bytes(L, F_extra, cfg, keep, bits, g, index_bytes):
    nl, H, d = channels(cfg)
    F0 = min(L, keep + F_extra)
    rest = L - F0
    Q = (rest // g) * g
    Fp = L - Q
    per = 2 * (2 * d) * Fp + (2 * d) * (Q // g) * (g * bits // 8 + 4) + Fp * index_bytes
    return nl * H * per, Fp, Q


def max_hybrid_extra(L, budget, cfg, keep, bits, g, index_bytes):
    best = None
    for E in range(0, max(0, L - keep) + 1):
        b, Fp, Q = hybrid_bytes(L, E, cfg, keep, bits, g, index_bytes)
        if b <= budget:
            best = (E, b, Fp, Q)
        else:
            break
    return best


def quant_groups(x, bits):
    qmax = 2 ** bits - 1
    mn = x.amin(-1, keepdim=True)
    mx = x.amax(-1, keepdim=True)
    scale = ((mx - mn) / qmax).half().float()
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    mn = mn.half().float()
    q = torch.clamp(torch.round((x - mn) / scale), 0, qmax)
    return q, scale, mn


def dequant_groups(q, scale, mn):
    return q * scale + mn


def fq_tokenwise(x, bits, g):
    B, H, T, D = x.shape
    q, s, m = quant_groups(x.float().reshape(B, H, T, D // g, g), bits)
    return dequant_groups(q, s, m).reshape(B, H, T, D).to(x.dtype), q, s, m


def fq_channelwise(x, bits, g):
    B, H, T, D = x.shape
    y = x.float().reshape(B, H, T // g, g, D).transpose(-1, -2)
    q, s, m = quant_groups(y, bits)
    return dequant_groups(q, s, m).transpose(-1, -2).reshape(B, H, T, D).to(x.dtype), q, s, m


def packed_bytes(q, s, m, bits):
    return int(pack(q.to(torch.uint8).reshape(-1), bits).numel()) + s.numel() * 2 + m.numel() * 2


class QuantTail:
    def __init__(self, layout, bits, g):
        self.layout, self.bits, self.g, self.done = layout, bits, g, 0
        self.packed = 0

    def step(self, cache, upto=None):
        T = layer_kv(cache, 0)[0].shape[2] if upto is None else upto
        while T - self.done >= self.g:
            a, b = self.done, self.done + self.g
            for i in range(n_layers(cache)):
                k, v = layer_kv(cache, i)
                if self.layout == "channel_k":
                    kq, *qk = fq_channelwise(k[:, :, a:b], self.bits, self.g)
                else:
                    kq, *qk = fq_tokenwise(k[:, :, a:b], self.bits, self.g)
                vq, *qv = fq_tokenwise(v[:, :, a:b], self.bits, self.g)
                k[:, :, a:b] = kq
                v[:, :, a:b] = vq
                self.packed += packed_bytes(*qk, self.bits) + packed_bytes(*qv, self.bits)
            self.done = b
        return self.packed


def recon_error(before, cache):
    ek, ev = [], []
    for i in range(n_layers(cache)):
        k0, v0 = before[i]
        k1, v1 = layer_kv(cache, i)
        n = min(k0.shape[2], k1.shape[2])
        ek.append(((k1[:, :, :n].float() - k0[:, :, :n].float()).norm() / k0[:, :, :n].float().norm()).item())
        ev.append(((v1[:, :, :n].float() - v0[:, :, :n].float()).norm() / v0[:, :, :n].float().norm()).item())
    return ek, ev


def hybrid_apply(cache, keep_idx, L, bits, g):
    packed = 0
    for i in range(n_layers(cache)):
        k, v = layer_kv(cache, i)
        B, H, T, D = k.shape
        for h in range(H):
            mask = torch.zeros(L, dtype=torch.bool, device=k.device)
            mask[keep_idx[i][h]] = True
            low = torch.nonzero(~mask).squeeze(-1)
            nq = (low.numel() // g) * g
            low = low[:nq]
            if nq == 0:
                continue
            kh = k[:, h:h + 1, low]
            vh = v[:, h:h + 1, low]
            kq, *qk = fq_channelwise(kh, bits, g)
            vq, *qv = fq_tokenwise(vh, bits, g)
            k[:, h:h + 1, low] = kq
            v[:, h:h + 1, low] = vq
            packed += packed_bytes(*qk, bits) + packed_bytes(*qv, bits)
    return packed
