import math
import os

import numpy as np
import torch

CONVENTION = dict(
    quantizer="asymmetric uniform, per output row, groups of `group` consecutive input columns",
    range="wmin=min(min(group),0), wmax=max(max(group),0)",
    scale="s=(wmax-wmin)/(2^b-1) stored as FP16 (s=1 when range is 0); the stored FP16 value is used for rounding",
    zero_point="z=clamp(round(-wmin/s),0,2^b-1) stored as uint8",
    rounding="round half to even (torch.round), q=clamp(round(w/s)+z,0,2^b-1)",
    dequant="w_hat=s*(q-z) in FP32, cast to FP16",
    padding="input columns zero-padded to a multiple of the group size (no padding needed for Qwen2.5-1.5B)",
    packing="little-endian bit packing of 8 consecutive codes into b bytes along each row; b=8 stored as raw uint8",
    metadata="FP16 scale (2 bytes) + uint8 zero-point (1 byte) per group",
)


def _pad(W, group):
    d_in = W.shape[1]
    pad = (-d_in) % group
    if pad:
        W = torch.nn.functional.pad(W, (0, pad))
    return W, pad


def quantize(W, bits, group):
    d_out, d_in = W.shape
    Wp, pad = _pad(W.float(), group)
    g = Wp.reshape(d_out, -1, group)
    qmax = 2 ** bits - 1
    wmin = g.amin(-1).clamp(max=0)
    wmax = g.amax(-1).clamp(min=0)
    scale = (wmax - wmin) / qmax
    scale = torch.where(scale > 0, scale, torch.ones_like(scale)).half().float()
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    zero = torch.clamp(torch.round(-wmin / scale), 0, qmax)
    q = torch.clamp(torch.round(g / scale[..., None]) + zero[..., None], 0, qmax)
    return q.to(torch.uint8).reshape(d_out, -1), scale.half(), zero.to(torch.uint8), pad


def dequantize(q, scale, zero, group, d_in):
    d_out = q.shape[0]
    g = q.float().reshape(d_out, -1, group)
    w = (g - zero.float()[..., None]) * scale.float()[..., None]
    return w.reshape(d_out, -1)[:, :d_in].half()


def fake_quant(W, bits, group):
    q, s, z, _ = quantize(W, bits, group)
    return dequantize(q, s, z, group, W.shape[1])


def pack(q, bits):
    flat = q.reshape(-1).to(torch.int64)
    if bits == 8:
        return q.reshape(-1).to(torch.uint8)
    assert flat.numel() % 8 == 0
    v = flat.view(-1, 8)
    word = (v << (torch.arange(8, device=q.device) * bits)).sum(1)
    out = torch.stack([(word >> (8 * j)) & 0xFF for j in range(bits)], 1)
    return out.to(torch.uint8).reshape(-1)


def unpack(buf, bits, n):
    if bits == 8:
        return buf[:n].clone()
    b = buf.view(-1, bits).to(torch.int64)
    word = torch.zeros(b.shape[0], dtype=torch.int64, device=buf.device)
    for j in range(bits):
        word |= b[:, j] << (8 * j)
    vals = (word[:, None] >> (torch.arange(8, device=buf.device) * bits)) & (2 ** bits - 1)
    return vals.reshape(-1)[:n].to(torch.uint8)


def matrix_bytes(d_out, d_in, bits, group, meta_bytes):
    groups = d_out * math.ceil(d_in / group)
    return dict(payload=groups * group * bits // 8, meta=groups * meta_bytes, groups=groups)


class PackedWriter:
    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "wb")
        self.n = 0

    def write(self, t):
        a = t.detach().contiguous().cpu().numpy()
        self.f.write(a.tobytes())
        self.n += a.nbytes

    def quant(self, q, scale, zero, bits):
        self.write(pack(q, bits))
        self.write(scale)
        self.write(zero)

    def sparse(self, W):
        nzmask = (W != 0).cpu().numpy()
        self.f.write(np.packbits(nzmask, axis=None).tobytes())
        self.n += (nzmask.size + 7) // 8
        self.write(W[W != 0].half())

    def close(self, delete=True):
        self.f.close()
        size = os.path.getsize(self.path)
        if delete:
            os.remove(self.path)
        return size
