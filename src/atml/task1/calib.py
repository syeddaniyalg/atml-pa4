import copy

import numpy as np
import torch

from ..common.progress import bar, fmt
from .eligible import block_param_names
from .layerwise import Hooks, block_forward, full, linears
from .prune import row_counts, row_mask, wanda_scores

REP = {
    "self_attn.q_proj": "self_attn.q_proj", "self_attn.k_proj": "self_attn.q_proj", "self_attn.v_proj": "self_attn.q_proj",
    "self_attn.o_proj": "self_attn.o_proj", "mlp.gate_proj": "mlp.gate_proj", "mlp.up_proj": "mlp.gate_proj", "mlp.down_proj": "mlp.down_proj",
}
REPS = ["self_attn.q_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.down_proj"]


def _rep_modules(layer):
    mods = linears(layer)
    return {k: mods[k] for k in REPS}


def gram_err(dW, G):
    return float(((dW.float() @ G) * dW.float()).sum().item())


def _spearman(a, b, n=200000, seed=0):
    r = np.random.default_rng(seed)
    a, b = a.reshape(-1), b.reshape(-1)
    idx = torch.as_tensor(r.choice(a.numel(), size=min(n, a.numel()), replace=False), device=a.device)
    x, y = a[idx].float(), b[idx].float()
    rx = torch.argsort(torch.argsort(x)).float()
    ry = torch.argsort(torch.argsort(y)).float()
    return float(torch.corrcoef(torch.stack([rx, ry]))[0, 1].item())


@torch.no_grad()
def dense_stats(model, inps, kwargs, bs, sparsities, owl_m):
    x = inps.clone()
    units, sq_all, abs_all = {}, {}, {}
    pb = bar(list(enumerate(model.model.layers)), desc="dense calibration statistics")
    for i, layer in pb:
        reps = _rep_modules(layer)
        d = {k: m.weight.shape[1] for k, m in reps.items()}
        G = {k: torch.zeros(d[k], d[k], device=x.device) for k in reps}
        sq = {k: torch.zeros(d[k], device=x.device) for k in reps}
        ab = {k: torch.zeros(d[k], device=x.device) for k in reps}
        cnt = {k: 0 for k in reps}

        def acc(k, a):
            a = a.float()
            G[k].addmm_(a.t(), a)
            sq[k].add_(a.pow(2).sum(0))
            ab[k].add_(a.abs().sum(0))
            cnt[k] += a.shape[0]

        hooks = Hooks(reps, acc)
        outs = block_forward(layer, x, kwargs, bs)
        hooks.remove()
        for short, m in linears(layer).items():
            k = REP[short]
            W = m.weight.data
            sc = wanda_scores(W, sq[k])
            base = gram_err(W, G[k])
            u = dict(
                act_norm_max_over_median=float((sq[k].sqrt().max() / sq[k].sqrt().median().clamp(min=1e-12)).item()),
                act_top1pct_energy=float(torch.topk(sq[k], max(1, d[k] // 100)).values.sum().item() / sq[k].sum().item()),
                owl_outlier=float((sc > owl_m * sc.mean()).float().mean().item()),
                spearman_absw_score=_spearman(W.abs(), sc), output_energy=base / cnt[k], tokens=cnt[k], by_sparsity={},
            )
            for s in sparsities:
                c = row_counts(W.shape[0], int(round(s * W.numel())), W.device)
                mm = row_mask(W.abs().float(), c)
                wm = row_mask(sc, c)
                em = gram_err(W * mm, G[k])
                ew = gram_err(W * wm, G[k])
                inter = (mm & wm).sum().item()
                u["by_sparsity"][str(s)] = dict(
                    mag_err=em / cnt[k], wanda_err=ew / cnt[k], mag_rel=em / base, wanda_rel=ew / base,
                    jaccard=inter / max((mm | wm).sum().item(), 1), wanda_pruned_absw_mean=float(W.abs().float()[wm].mean().item()),
                    mag_pruned_absw_mean=float(W.abs().float()[mm].mean().item()),
                )
            units[full(i, short)] = u
            sq_all[full(i, short)] = sq[k].cpu()
            abs_all[full(i, short)] = (ab[k] / cnt[k]).cpu()
        x = outs
        pb.set_postfix(fmt(layer=i, owl_down=units[full(i, "mlp.down_proj")]["owl_outlier"]))
    return units, sq_all, abs_all


@torch.no_grad()
def calib_error(model, snap, inps, kwargs, bs, col=None, row=None):
    col, row = col or {}, row or {}
    x = inps.clone()
    scratch = copy.deepcopy(model.model.layers[0])
    per_unit, per_block = {}, []
    pb = bar(list(enumerate(model.model.layers)), desc="calibration output error")
    for i, layer in pb:
        pre = f"model.layers.{i}."
        sd = {n[len(pre):]: snap[n] for n in block_param_names(model, i)}
        scratch.load_state_dict(sd, strict=True)
        comp = linears(layer)
        weff = {}
        for short, m in comp.items():
            W = m.weight.data.float()
            name = full(i, short)
            if name in row:
                W = W * row[name].to(W.device)[:, None]
            if name in col:
                W = W / col[name].to(W.device)[None, :]
            weff[short] = W
        num = {k: 0.0 for k in comp}
        den = {k: 0.0 for k in comp}
        dmods = linears(scratch)

        def acc(k, a):
            a = a.float()
            Wd = dmods[k].weight.data.float()
            y = a @ Wd.t()
            num[k] += (a @ weff[k].t() - y).pow(2).sum().item()
            den[k] += y.pow(2).sum().item()

        hooks = Hooks(dmods, acc)
        dense_out = block_forward(scratch, x, kwargs, bs)
        hooks.remove()
        comp_out = block_forward(layer, x, kwargs, bs)
        be = ((comp_out.float() - dense_out.float()).pow(2).sum() / dense_out.float().pow(2).sum()).item()
        per_block.append(be)
        for k in comp:
            per_unit[full(i, k)] = num[k] / max(den[k], 1e-30)
        x = dense_out
        pb.set_postfix(fmt(layer=i, block_rel_err=be))
    del scratch
    return dict(per_unit=per_unit, per_block=per_block, mean_unit=float(np.mean(list(per_unit.values()))), mean_block=float(np.mean(per_block)))
