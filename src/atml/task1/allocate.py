import hashlib
import json

import numpy as np

from .prune import exact_zero_counts


def rank01(x):
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    return r / max(len(x) - 1, 1)


def sparsity_allocation(sizes, sens, target, lam, lo, hi):
    sizes = np.asarray(sizes, dtype=np.float64)
    base = target + lam * (1 - 2 * rank01(sens))
    N, goal = sizes.sum(), target * sizes.sum()

    def total(c):
        return (np.clip(base + c, lo, hi) * sizes).sum()

    a, b = -1.0, 1.0
    for _ in range(200):
        c = (a + b) / 2
        if total(c) < goal:
            a = c
        else:
            b = c
    fr = np.clip(base + (a + b) / 2, lo, hi)
    zeros = exact_zero_counts(sizes.astype(np.int64), fr, int(round(target * N)), lo, hi)
    return zeros, zeros / sizes


def monotone(delta, bits):
    out = {}
    for u, d in delta.items():
        cur, out[u] = float("inf"), {}
        for b in sorted(bits):
            cur = min(cur, d[str(b)] if str(b) in d else d[b])
            out[u][b] = cur
    return out


def bit_allocation(sizes, delta, budget_bits, bits):
    bits = sorted(bits)
    names = list(sizes)
    d = monotone(delta, bits)
    cur = {u: bits[0] for u in names}
    used = sum(sizes[u] * bits[0] for u in names)
    if used > budget_bits:
        raise ValueError("budget below minimum bit width")
    while True:
        best = None
        for u in names:
            for b in bits:
                if b <= cur[u]:
                    continue
                cost = sizes[u] * (b - cur[u])
                if used + cost > budget_bits:
                    continue
                gain = d[u][cur[u]] - d[u][b]
                ratio = gain / cost
                if best is None or ratio > best[0] or (ratio == best[0] and cost < best[3]):
                    best = (ratio, u, b, cost)
        if best is None:
            break
        _, u, b, cost = best
        cur[u] = b
        used += cost
    return cur, used


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]
