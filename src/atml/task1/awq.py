import copy

import torch

from ..common.progress import bar, fmt
from .layerwise import _out, block_forward, full
from .quant import fake_quant

GROUPS = [
    ("qkv", "input_layernorm", ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], "self_attn"),
    ("o", "self_attn.v_proj", ["self_attn.o_proj"], "self_attn.o_proj"),
    ("mlp", "post_attention_layernorm", ["mlp.gate_proj", "mlp.up_proj"], "mlp"),
    ("down", "mlp.up_proj", ["mlp.down_proj"], "mlp.down_proj"),
]

REPRODUCED = dict(
    reproduced=[
        "activation-aware per-input-channel scales s = mean|x|^alpha normalised by sqrt(max(s)*min(s)) (llm-awq auto_scale)",
        "grid search over alpha in {0, 1/n, ..., (n-1)/n} minimising MSE of the inspected module output on the 128 calibration sequences",
        "AutoAWQ Qwen2 scaling groups: (input_layernorm -> q,k,v), (v_proj -> o_proj), (post_attention_layernorm -> gate,up), (up_proj -> down_proj)",
        "inverse scales folded into the preceding RMSNorm weight or linear rows, so no extra tensors are stored",
        "block inputs taken from the full-precision (scaled, unquantized) model, block by block",
    ],
    not_reproduced=[
        "weight clipping search (auto_clip): omitted so the quantizer, including clipping, is identical across Q1/Q2/Q3",
        "TinyChat / packed INT4 GEMM kernels and the published inference engine: weights are dequantized to FP16 for evaluation",
    ],
    deviation="v_proj -> o_proj scales are tied across the query heads sharing a KV head (GQA), which makes the fold into v_proj rows and bias exact; AutoAWQ skips this group when v and o shapes differ",
)


def _get(layer, path):
    m = layer
    for p in path.split("."):
        m = getattr(m, p)
    return m


def _tie(v, cfg):
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    nkv, rep = cfg.num_key_value_heads, cfg.num_attention_heads // cfg.num_key_value_heads
    t = v.view(nkv, rep, hd).mean(1, keepdim=True).expand(nkv, rep, hd)
    return t.reshape(-1)


def _kv_part(s, cfg):
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    nkv, rep = cfg.num_key_value_heads, cfg.num_attention_heads // cfg.num_key_value_heads
    return s.view(nkv, rep, hd)[:, 0, :].reshape(-1)


def _run(mod, gname, x, kwargs, bs):
    outs = []
    for s in range(0, x.shape[0], bs):
        xb = x[s:s + bs]
        if gname == "qkv":
            outs.append(_out(mod(hidden_states=xb, position_embeddings=kwargs["position_embeddings"], attention_mask=kwargs.get("attention_mask"))))
        else:
            outs.append(mod(xb))
    return torch.cat(outs)


def _mse(mod, gname, x, kwargs, bs, ref):
    tot, n = 0.0, 0
    for s in range(0, x.shape[0], bs):
        xb = x[s:s + bs]
        if gname == "qkv":
            o = _out(mod(hidden_states=xb, position_embeddings=kwargs["position_embeddings"], attention_mask=kwargs.get("attention_mask")))
        else:
            o = mod(xb)
        tot += (o.float() - ref[s:s + bs].float()).pow(2).sum().item()
        n += o.numel()
    return tot / n


@torch.no_grad()
def fold(layer, gname, prev, lins, s, cfg):
    p = _get(layer, prev)
    if gname in ("qkv", "mlp"):
        p.weight.data = (p.weight.data.float() / s).half()
    elif gname == "o":
        t = _kv_part(s, cfg)
        p.weight.data = (p.weight.data.float() / t[:, None]).half()
        if p.bias is not None:
            p.bias.data = (p.bias.data.float() / t).half()
    else:
        p.weight.data = (p.weight.data.float() / s[:, None]).half()
    for l in lins:
        m = _get(layer, l)
        m.weight.data = (m.weight.data.float() * s[None, :]).half()


def effective_scales(i, scales, cfg):
    col, row = {}, {}
    for gname, prev, lins, _ in GROUPS:
        s = scales[i][gname]["scale"].float()
        for l in lins:
            col[full(i, l)] = s
        if gname == "o":
            row[full(i, prev)] = _kv_part(s, cfg)
        elif gname == "down":
            row[full(i, prev)] = s
    return col, row


@torch.no_grad()
def search(model, inps, kwargs, bs, bits_of, group, grid, desc="awq search"):
    cfg = model.config
    x = inps.clone()
    result = []
    pb = bar(list(enumerate(model.model.layers)), desc=desc)
    for i, layer in pb:
        feats = {g: [] for g, *_ in GROUPS}
        first = {g: _get(layer, lins[0]) for g, _, lins, _ in GROUPS}
        hs = [first[g].register_forward_pre_hook(lambda m, a, g=g: feats[g].append(a[0].detach())) for g in feats]
        outs = block_forward(layer, x, kwargs, bs)
        for h in hs:
            h.remove()
        feats = {g: torch.cat(v) for g, v in feats.items()}
        res = {}
        for gname, prev, lins, insp in GROUPS:
            X = feats[gname]
            mod = _get(layer, insp)
            mean_abs = X.abs().float().mean(dim=(0, 1))
            if gname == "o":
                mean_abs = _tie(mean_abs, cfg)
            ref = _run(mod, gname, X, kwargs, bs)
            W0 = {l: _get(layer, l).weight.data.clone() for l in lins}
            losses, best = [], (float("inf"), 0.0, None)
            for k in range(grid):
                ratio = k / grid
                s = mean_abs.pow(ratio).clamp(min=1e-4)
                s = s / (s.max() * s.min()).sqrt()
                for l in lins:
                    m = _get(layer, l)
                    m.weight.data = (fake_quant((W0[l].float() * s[None, :]).half(), bits_of(full(i, l)), group).float() / s[None, :]).half()
                loss = _mse(mod, gname, X, kwargs, bs, ref)
                losses.append(loss)
                if loss < best[0]:
                    best = (loss, ratio, s.clone())
            for l in lins:
                _get(layer, l).weight.data = W0[l]
            fold(layer, gname, prev, lins, best[2], cfg)
            res[gname] = dict(ratio=best[1], loss=best[0], loss_rtn=losses[0], losses=losses, scale=best[2].half().cpu())
            del ref
        result.append(res)
        x = outs
        pb.set_postfix(fmt(layer=i, ratio_qkv=res["qkv"]["ratio"], ratio_down=res["down"]["ratio"]))
    return result


@torch.no_grad()
def apply(model, scales):
    for i, layer in enumerate(model.model.layers):
        for gname, prev, lins, _ in GROUPS:
            fold(layer, gname, prev, lins, scales[i][gname]["scale"].to(layer.mlp.up_proj.weight.device).float(), model.config)


@torch.no_grad()
def fold_check(model, scales, ids, chunk=256):
    from ..common.lm import hidden_states, token_logprobs
    ids = ids.to(next(model.parameters()).device)
    out = {}
    for dtype in ("float32", "float16"):
        m = copy.deepcopy(model).float() if dtype == "float32" else model
        h0 = hidden_states(m, ids).float()
        n0 = -token_logprobs(m, ids, None, chunk)[:, 1:].double().mean().item()
        snap = {k: v.clone() for k, v in m.state_dict().items()} if dtype == "float16" else None
        apply(m, scales) if dtype == "float16" else _apply_fp32(m, scales)
        h1 = hidden_states(m, ids).float()
        n1 = -token_logprobs(m, ids, None, chunk)[:, 1:].double().mean().item()
        out[dtype] = dict(max_abs_hidden=(h1 - h0).abs().max().item(), rel_hidden=((h1 - h0).norm() / h0.norm()).item(), nll_before=n0, nll_after=n1,
                          nll_diff=n1 - n0, finite=bool(torch.isfinite(h1).all().item()))
        if dtype == "float16":
            m.load_state_dict(snap)
        else:
            del m
            torch.cuda.empty_cache()
    return out


@torch.no_grad()
def _apply_fp32(model, scales):
    cfg = model.config
    for i, layer in enumerate(model.model.layers):
        for gname, prev, lins, _ in GROUPS:
            s = scales[i][gname]["scale"].to(layer.mlp.up_proj.weight.device).float()
            p = _get(layer, prev)
            if gname in ("qkv", "mlp"):
                p.weight.data /= s
            elif gname == "o":
                t = _kv_part(s, cfg)
                p.weight.data /= t[:, None]
                if p.bias is not None:
                    p.bias.data /= t
            else:
                p.weight.data /= s[:, None]
            for l in lins:
                _get(layer, l).weight.data *= s[None, :]
