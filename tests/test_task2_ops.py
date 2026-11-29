import torch

from atml.task2 import mqar
from atml.task2.attention import dense_attention, tiled_attention
from atml.task2.kv import fq_channelwise, fq_tokenwise, hybrid_bytes, m16, m_bits, max_evict_positions, max_hybrid_extra
from atml.task2.tiny import TinyLM, causal_linear, dilated_mask, linear_reference, topk_attention, window_mask

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _qkv(L, dtype=torch.float32, grad=True):
    g = torch.Generator(device=DEV).manual_seed(0)
    return [torch.randn(2, 3, L, 16, device=DEV, generator=g, dtype=dtype).requires_grad_(grad) for _ in range(3)]


def test_tiled_matches_dense_forward_backward():
    for tile in [8, 16, 32]:
        q, k, v = _qkv(70)
        do = torch.randn_like(q)
        a = dense_attention(q, k, v)
        ga = torch.autograd.grad(a, (q, k, v), do)
        b = tiled_attention(q, k, v, tile)
        gb = torch.autograd.grad(b, (q, k, v), do)
        assert (a - b).abs().max() < 1e-4
        for x, y in zip(ga, gb):
            assert (x - y).abs().max() < 1e-4


def test_sdpa_matches_dense():
    q, k, v = _qkv(64, grad=False)
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert (dense_attention(q, k, v) - ref).abs().max() < 1e-4


def test_causality():
    q, k, v = _qkv(40, grad=False)
    k2, v2 = k.clone(), v.clone()
    k2[:, :, 21:] += 5
    v2[:, :, 21:] -= 5
    for fn in [dense_attention, lambda a, b, c: tiled_attention(a, b, c, 8)]:
        assert (fn(q, k, v)[:, :, :21] - fn(q, k2, v2)[:, :, :21]).abs().max() < 1e-5


def test_all_masked_row_is_zero():
    q, k, v = _qkv(8, grad=False)
    mask = torch.ones(8, 8, dtype=torch.bool, device=DEV)
    mask[3] = False
    o = dense_attention(q, k, v, mask=mask)
    assert torch.isfinite(o).all() and o[:, :, 3].abs().max() == 0


def test_mqar_course_data():
    for K in [4, 8, 16]:
        for reg in mqar.REGIMES:
            s = mqar.frozen("test", K, reg, 50)
            d = s["dist"]
            assert (s["labels"] >= 0).sum(1).eq(K).all()
            if reg == "near":
                assert d.max() <= 63
            if reg == "far":
                assert d.min() >= 128 and d.max() <= 250
    a = mqar.train_batch(8, "mixed", 6304, 3, 4)[0]
    b = mqar.train_batch(8, "mixed", 6304, 3, 4)[0]
    c = mqar.train_batch(8, "mixed", 6305, 3, 4)[0]
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_linear_attention_chunked_matches_reference():
    q, k, v = _qkv(100, grad=False)
    assert (causal_linear(q, k, v, 16) - linear_reference(q, k, v)).abs().max() < 1e-4


def test_masks_counts():
    assert int(window_mask(256, 64, "cpu")[200].sum()) == 64
    dm = dilated_mask(256, 64, 4, 4, "cpu")
    assert int(dm[2, 255].sum()) == 64 and int(dm[0, 255].sum()) == 64
    assert dm[2, 255, 255 - 252] and not dm[2, 255, 255 - 256 + 1]


def test_topk_keeps_k():
    q, k, v = _qkv(80, grad=False)
    o = topk_attention(q, k, v, 16)
    assert torch.isfinite(o).all()


def test_tiny_forward():
    cfg = dict(vocab=256, d_model=32, heads=4, layers=2, mlp_mult=4, window=64, dilation=4, topk=64, linear_chunk=64)
    for kind in ["dense", "window", "dilated", "linear", "topk"]:
        m = TinyLM(cfg, kind).to(DEV)
        assert m(torch.randint(0, 256, (2, 256), device=DEV)).shape == (2, 256, 64)


class _Cfg:
    num_hidden_layers, num_key_value_heads, hidden_size, num_attention_heads, head_dim = 28, 2, 1536, 12, 128


def test_kv_bytes():
    c = _Cfg()
    L = 4096
    assert m16(L, c) == 4 * 28 * 2 * 128 * L
    assert m_bits(L, 4, c) == 2 * 28 * 2 * 128 * (64 * 36)
    assert m_bits(4100, 4, c) == 2 * 28 * 2 * 128 * (64 * 36 + 2 * 4)
    budget = m_bits(L, 4, c)
    P = max_evict_positions(L, budget, c, 2, True)
    assert 1000 < P < 1200
    E, b, Fp, Q = max_hybrid_extra(L, budget, c, 72, 2, 64, 2)
    assert b <= budget and Q % 64 == 0 and E > 0
    assert hybrid_bytes(L, E + 64, c, 72, 2, 64, 2)[0] > budget


def test_kv_quant_layouts():
    x = torch.randn(1, 2, 128, 128)
    for fn in [fq_tokenwise, fq_channelwise]:
        y = fn(x, 4, 64)[0]
        assert y.shape == x.shape and ((y - x).norm() / x.norm()) < 0.15
