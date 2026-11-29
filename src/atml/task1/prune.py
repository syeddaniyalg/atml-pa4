import numpy as np
import torch

from ..common.progress import bar
from .eligible import eligible
from .layerwise import Hooks, block_forward, full, linears


def row_counts(d_out, zeros, device):
    k, r = divmod(int(zeros), d_out)
    c = torch.full((d_out,), k, dtype=torch.long, device=device)
    c[:r] += 1
    return c


def row_mask(scores, counts):
    idx = torch.argsort(scores, dim=1, stable=True)
    keep = torch.arange(scores.shape[1], device=scores.device)[None, :] < counts[:, None]
    mask = torch.zeros_like(scores, dtype=torch.bool)
    mask.scatter_(1, idx, keep)
    return mask


def nm_mask(scores, n=2, m=4):
    d_out, d_in = scores.shape
    s = scores.reshape(d_out, d_in // m, m)
    idx = torch.argsort(s, dim=-1, stable=True)[..., : m - n]
    mask = torch.zeros_like(s, dtype=torch.bool)
    mask.scatter_(-1, idx, True)
    return mask.reshape(d_out, d_in)


def wanda_scores(W, sqnorm):
    return W.abs().float() * sqnorm.float().sqrt()[None, :]


def uniform_counts(model, s):
    return {n: int(round(s * m.weight.numel())) for n, m in eligible(model)}


def _jaccard(a, b):
    inter = (a & b).sum().item()
    uni = (a | b).sum().item()
    return inter / max(uni, 1)


def _score_stats(W, sc, mask, mag_mask):
    keep = ~mask
    return dict(
        pruned=int(mask.sum().item()), jaccard_magnitude=_jaccard(mask, mag_mask) if mag_mask is not None else None,
        score_kept_median=float(sc[keep].median().item()) if keep.any() else None,
        score_pruned_median=float(sc[mask].median().item()) if mask.any() else None,
        absw_pruned_mean=float(W.abs().float()[mask].mean().item()) if mask.any() else None,
        absw_kept_mean=float(W.abs().float()[keep].mean().item()) if keep.any() else None,
    )


@torch.no_grad()
def magnitude(model, counts):
    stats = {}
    for name, m in bar(eligible(model), desc="magnitude prune"):
        W = m.weight.data
        mask = row_mask(W.abs().float(), row_counts(W.shape[0], counts[name], W.device))
        W[mask] = 0
        stats[name] = dict(pruned=int(mask.sum().item()))
    return stats


@torch.no_grad()
def wanda(model, inps, kwargs, bs, counts=None, nm=False):
    x = inps.clone()
    stats = {}
    pb = bar(list(enumerate(model.model.layers)), desc="wanda prune (sequential)")
    for i, layer in pb:
        mods = linears(layer)
        sq = {k: torch.zeros(m.weight.shape[1], device=x.device, dtype=torch.float32) for k, m in mods.items()}
        hooks = Hooks(mods, lambda k, a: sq[k].add_(a.float().pow(2).sum(0)))
        block_forward(layer, x, kwargs, bs)
        hooks.remove()
        for k, m in mods.items():
            W = m.weight.data
            sc = wanda_scores(W, sq[k])
            name = full(i, k)
            mask = nm_mask(sc) if nm else row_mask(sc, row_counts(W.shape[0], counts[name], W.device))
            mag = row_mask(W.abs().float(), mask.sum(1)) if not nm else nm_mask(W.abs().float())
            stats[name] = _score_stats(W, sc, mask, mag)
            stats[name]["act_norm_max_over_median"] = float((sq[k].sqrt().max() / sq[k].sqrt().median().clamp(min=1e-12)).item())
            W[mask] = 0
        x = block_forward(layer, x, kwargs, bs)
        pb.set_postfix(layer=i)
    return stats


def nonzero_stats(model):
    per, nz, tot = {}, 0, 0
    for n, m in eligible(model):
        k = int((m.weight != 0).sum().item())
        per[n] = dict(nonzero=k, numel=m.weight.numel(), sparsity=1 - k / m.weight.numel())
        nz += k
        tot += m.weight.numel()
    return dict(nonzero=nz, numel=tot, sparsity=1 - nz / tot, per_unit=per)


def exact_zero_counts(sizes, fracs, target_zeros, lo, hi):
    sizes = np.asarray(sizes, dtype=np.int64)
    raw = np.asarray(fracs, dtype=np.float64) * sizes
    z = np.floor(raw).astype(np.int64)
    zmin = np.ceil(lo * sizes).astype(np.int64)
    zmax = np.floor(hi * sizes).astype(np.int64)
    z = np.clip(z, zmin, zmax)
    rem = int(target_zeros - z.sum())
    order = np.argsort(-(raw - np.floor(raw)), kind="stable")
    step = 1 if rem > 0 else -1
    while rem != 0:
        moved = False
        for i in order:
            if rem == 0:
                break
            if (step > 0 and z[i] < zmax[i]) or (step < 0 and z[i] > zmin[i]):
                z[i] += step
                rem -= step
                moved = True
        if not moved:
            raise ValueError("target sparsity infeasible under bounds")
    return z
