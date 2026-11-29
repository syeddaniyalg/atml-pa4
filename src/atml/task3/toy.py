import itertools

import numpy as np
import torch
from scipy.stats import chi2

from .sampler import verify

P0 = [0.5, 0.3, 0.2]
P = [[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.3, 0.2, 0.5]]
Q0 = [0.2, 0.3, 0.5]
Q = [[0.2, 0.3, 0.5], [0.5, 0.2, 0.3], [0.3, 0.5, 0.2]]


def cond(prev, init, trans):
    init, trans = torch.tensor(init, dtype=torch.float64), torch.tensor(trans, dtype=torch.float64)
    out = trans[prev.clamp(min=0)]
    out[prev < 0] = init
    return out


def exact_joint(length=3):
    seqs = list(itertools.product(range(3), repeat=length))
    pr = []
    for s in seqs:
        p = P0[s[0]]
        for a, b in zip(s, s[1:]):
            p *= P[a][b]
        pr.append(p)
    return seqs, np.array(pr)


def sample(n, gamma, length, seed, residual="positive"):
    gen = torch.Generator().manual_seed(seed)
    seqs = torch.full((n, length), -1, dtype=torch.long)
    ln = torch.zeros(n, dtype=torch.long)
    rounds = acc_total = prop_total = 0
    while (ln < length).any():
        for cur in range(length):
            idx = torch.nonzero(ln == cur).squeeze(-1)
            if idx.numel() == 0:
                continue
            g = min(gamma, length - cur)
            prev = seqs[idx, cur - 1] if cur > 0 else torch.full((idx.numel(),), -1)
            ds, qs, ps = [], [], []
            p_prev = prev
            for j in range(g):
                qj = cond(p_prev, Q0, Q)
                pj = cond(p_prev, P0, P)
                d = torch.multinomial(qj.float(), 1, generator=gen).squeeze(-1)
                ds.append(d)
                qs.append(qj)
                ps.append(pj)
                p_prev = d
            ps.append(cond(p_prev, P0, P))
            n_acc, nxt = verify(torch.stack(ps, 1).float(), torch.stack(qs, 1).float(), torch.stack(ds, 1), gen, residual)
            em = torch.cat([torch.stack(ds, 1), torch.zeros(idx.numel(), 1, dtype=torch.long)], 1)
            em[torch.arange(idx.numel()), n_acc] = nxt
            for t in range(min(g + 1, length - cur)):
                ok = t <= n_acc
                rows = idx[ok]
                seqs[rows, cur + t] = em[ok, t]
            ln[idx] = torch.clamp(cur + n_acc + 1, max=length)
            rounds += idx.numel()
            acc_total += int(n_acc.sum())
            prop_total += g * idx.numel()
    return seqs, dict(rounds=rounds, accepted=acc_total, proposed=prop_total)


def chi_square(seqs, length=3):
    keys, pr = exact_joint(length)
    code = (seqs * torch.tensor([3 ** (length - 1 - i) for i in range(length)])).sum(1).numpy()
    obs = np.bincount(code, minlength=3 ** length)
    exp = pr * len(code)
    stat = float(((obs - exp) ** 2 / exp).sum())
    df = len(keys) - 1
    return dict(statistic=stat, df=df, p_value=float(chi2.sf(stat, df)), min_expected=float(exp.min()),
                sequences=["".join(map(str, k)) for k in keys], exact=pr.tolist(), empirical=(obs / len(code)).tolist())


def run(n, gamma, length, seed, alpha):
    good, gs = sample(n, gamma, length, seed, "positive")
    bad, bs = sample(n, gamma, length, seed + 1, "target")
    g, b = chi_square(good, length), chi_square(bad, length)
    return dict(n=n, gamma=gamma, length=length, alpha=alpha, correct=dict(**g, **gs, rejected=g["p_value"] < alpha),
                incorrect_residual_is_p=dict(**b, **bs, rejected=b["p_value"] < alpha),
                passed=(g["p_value"] >= alpha) and (b["p_value"] < alpha) and g["min_expected"] >= 10,
                target=dict(P0=P0, P=P), draft=dict(Q0=Q0, Q=Q))
