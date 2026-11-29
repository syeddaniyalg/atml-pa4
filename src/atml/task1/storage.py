import math

from .eligible import eligible, inventory
from .quant import matrix_bytes


def dense_fp16(model):
    inv = inventory(model)
    return dict(kind="dense_fp16", eligible_bytes=2 * inv["eligible"], uncompressed_bytes=2 * inv["uncompressed"],
                total_bytes=2 * inv["total"], nominal_bits_per_eligible=16.0)


def sparse16(model):
    inv = inventory(model)
    mask, nnz = 0, 0
    for _, m in eligible(model):
        mask += math.ceil(m.weight.numel() / 8)
        nnz += int((m.weight != 0).sum().item())
    elig = mask + 2 * nnz
    return dict(kind="sparse16_mask_bitmap", mask_bytes=mask, value_bytes=2 * nnz, nonzero=nnz, eligible_bytes=elig,
                uncompressed_bytes=2 * inv["uncompressed"], total_bytes=elig + 2 * inv["uncompressed"],
                nominal_bits_per_eligible=8 * elig / inv["eligible"], dense_fp16_total=2 * inv["total"])


def quantized(model, bits_of, group, meta_bytes, extra_fp16=0):
    inv = inventory(model)
    payload, meta, per = 0, 0, {}
    for n, m in eligible(model):
        b = matrix_bytes(m.weight.shape[0], m.weight.shape[1], bits_of(n), group, meta_bytes)
        per[n] = dict(bits=bits_of(n), **b)
        payload += b["payload"]
        meta += b["meta"]
    elig = payload + meta
    return dict(kind="packed_groupwise", payload_bytes=payload, meta_bytes=meta, extra_fp16_bytes=extra_fp16, eligible_bytes=elig,
                uncompressed_bytes=2 * inv["uncompressed"], total_bytes=elig + 2 * inv["uncompressed"] + extra_fp16,
                nominal_bits_per_eligible=8 * payload / inv["eligible"], effective_bits_per_eligible=8 * elig / inv["eligible"],
                dense_fp16_total=2 * inv["total"], per_unit=per)
