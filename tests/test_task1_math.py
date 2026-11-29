import numpy as np
import torch

from atml.task1.allocate import bit_allocation, sparsity_allocation
from atml.task1.prune import exact_zero_counts, nm_mask, row_counts, row_mask
from atml.task1.quant import dequantize, matrix_bytes, pack, quantize, unpack


def test_quant_roundtrip_error():
    torch.manual_seed(0)
    W = torch.randn(64, 256).half()
    for b in [2, 3, 4, 8]:
        q, s, z, pad = quantize(W, b, 128)
        assert pad == 0 and q.max() <= 2 ** b - 1
        Wh = dequantize(q, s, z, 128, 256)
        err = (Wh.float() - W.float()).abs()
        bound = s.float().repeat_interleave(128, 1) * 0.5 + 1e-3
        assert (err <= bound).all(), b


def test_quant_zero_in_range():
    W = torch.rand(8, 128).half() + 1.0
    q, s, z, _ = quantize(W, 4, 128)
    assert (z == 0).all()
    Wh = dequantize(q, s, z, 128, 128)
    assert (Wh.float() - W.float()).abs().max() < s.float().max()


def test_pack_unpack():
    for b in [2, 3, 4, 8]:
        q = torch.randint(0, 2 ** b, (16, 128), dtype=torch.uint8)
        buf = pack(q, b)
        assert buf.numel() == q.numel() * b // 8
        assert torch.equal(unpack(buf, b, q.numel()), q.reshape(-1))


def test_matrix_bytes_qwen():
    total = 0
    for d_out, d_in in [(1536, 1536), (256, 1536), (256, 1536), (1536, 1536), (8960, 1536), (8960, 1536), (1536, 8960)]:
        total += matrix_bytes(d_out, d_in, 4, 128, 3)["payload"]
    assert total * 28 == 655_097_856


def test_row_mask_exact_counts():
    s = torch.rand(10, 37)
    c = row_counts(10, 123, "cpu")
    m = row_mask(s, c)
    assert m.sum().item() == 123
    assert (m.sum(1) == c).all()
    for i in range(10):
        assert s[i][m[i]].max() <= s[i][~m[i]].min()


def test_nm_mask():
    s = torch.rand(6, 32)
    m = nm_mask(s)
    assert (m.view(6, 8, 4).sum(-1) == 2).all()


def test_exact_zero_counts_and_allocation():
    sizes = np.array([1000, 4000, 250, 7000, 333])
    z = exact_zero_counts(sizes, np.array([0.3, 0.6, 0.2, 0.7, 0.5]), int(0.5 * sizes.sum()), 0.1, 0.85)
    assert z.sum() == int(0.5 * sizes.sum())
    for lam in [0.0, 0.08, 0.2]:
        for target in [0.5, 0.75]:
            zeros, fr = sparsity_allocation(sizes, np.random.rand(5), target, lam, 0.1, 0.85)
            assert zeros.sum() == int(round(target * sizes.sum()))
            assert (fr >= 0.1 - 1e-9).all() and (fr <= 0.85 + 1e-9).all()


def test_bit_allocation_budget():
    sizes = {f"u{i}": int(n) for i, n in enumerate([100, 400, 800, 50, 1200])}
    delta = {u: {"2": 5.0 + i, "3": 1.0 + i / 2, "4": 0.2, "8": 0.0} for i, u in enumerate(sizes)}
    for b0 in [3, 4]:
        budget = b0 * sum(sizes.values())
        bits, used = bit_allocation(sizes, delta, budget, [2, 3, 4, 8])
        assert used <= budget and used == sum(sizes[u] * bits[u] for u in sizes)
