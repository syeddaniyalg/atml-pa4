import numpy as np


def _indices(n, n_boot, seed, chunk=1000):
    r = np.random.default_rng(seed)
    done = 0
    while done < n_boot:
        m = min(chunk, n_boot - done)
        yield r.integers(0, n, size=(m, n), dtype=np.int32)
        done += m


def _summary(point, boots, alpha=0.05):
    boots = np.asarray(boots)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return dict(point=float(point), lo=float(lo), hi=float(hi), se=float(boots.std(ddof=1)), p_two_sided=float(min(1.0, p)), n_boot=int(boots.size))


def paired_mean_diff(a, b, n_boot=10000, seed=6304):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    d = b - a
    boots = []
    for idx in _indices(len(d), n_boot, seed):
        boots.append(d[idx].mean(1))
    out = _summary(d.mean(), np.concatenate(boots))
    out["n_items"] = int(len(d))
    return out


def paired_ratio_mean(a, b, n_boot=10000, seed=6304):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    boots = []
    for idx in _indices(len(a), n_boot, seed):
        boots.append(b[idx].mean(1) / a[idx].mean(1))
    out = _summary(b.mean() / a.mean(), np.concatenate(boots) - 1.0)
    out["point"] = float(b.mean() / a.mean())
    out["lo"] += 1.0
    out["hi"] += 1.0
    out["n_items"] = int(len(a))
    return out


def ppl(nll, cnt):
    return float(np.exp(np.sum(nll) / np.sum(cnt)))


def paired_ppl_diff(nll_a, cnt_a, nll_b, cnt_b, n_boot=10000, seed=6304):
    nll_a, cnt_a = np.asarray(nll_a, np.float64), np.asarray(cnt_a, np.float64)
    nll_b, cnt_b = np.asarray(nll_b, np.float64), np.asarray(cnt_b, np.float64)
    boots_ppl, boots_nll = [], []
    for idx in _indices(len(nll_a), n_boot, seed):
        ma = nll_a[idx].sum(1) / cnt_a[idx].sum(1)
        mb = nll_b[idx].sum(1) / cnt_b[idx].sum(1)
        boots_ppl.append(np.exp(mb) - np.exp(ma))
        boots_nll.append(mb - ma)
    pa, pb = nll_a.sum() / cnt_a.sum(), nll_b.sum() / cnt_b.sum()
    out = dict(
        ppl=_summary(np.exp(pb) - np.exp(pa), np.concatenate(boots_ppl)),
        nll=_summary(pb - pa, np.concatenate(boots_nll)),
        ppl_a=float(np.exp(pa)), ppl_b=float(np.exp(pb)), n_windows=int(len(nll_a)),
    )
    return out
