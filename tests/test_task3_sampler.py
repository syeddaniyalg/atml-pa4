import torch

from atml.common.stats import paired_mean_diff, paired_ppl_diff
from atml.task3.sampler import verify
from atml.task3.toy import run


def test_verify_one_step_marginal():
    g = torch.Generator().manual_seed(0)
    p = torch.tensor([0.6, 0.3, 0.1])
    q = torch.tensor([0.1, 0.3, 0.6])
    n = 200000
    d = torch.multinomial(q.expand(n, 3), 1, replacement=True, generator=g)
    P = torch.stack([p, p], 0).expand(n, 2, 3)
    n_acc, nxt = verify(P, q.expand(n, 1, 3), d, g)
    first = torch.where(n_acc == 1, d.squeeze(-1), nxt)
    freq = torch.bincount(first, minlength=3).float() / n
    assert (freq - p).abs().max() < 0.01


def test_toy_chi_square():
    r = run(100000, 2, 3, 6304, 0.01)
    assert r["correct"]["min_expected"] >= 10
    assert r["correct"]["p_value"] >= 0.01
    assert r["incorrect_residual_is_p"]["p_value"] < 0.01
    assert r["passed"]


def test_bootstrap():
    a = [0, 1, 1, 0, 1] * 40
    b = [1, 1, 1, 0, 1] * 40
    r = paired_mean_diff(a, b, 2000)
    assert r["lo"] > 0
    d = paired_ppl_diff([10.0] * 50, [5] * 50, [11.0] * 50, [5] * 50, 500)
    assert d["ppl"]["point"] > 0
