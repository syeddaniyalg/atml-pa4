import argparse
import copy
import glob
import time

import torch

from ..common.config import load_config
from ..common.env import env_report
from ..common.io import append_jsonl, exists, load_json, load_jsonl, load_torch, save_json, save_jsonl, save_torch
from ..common.lm import token_logprobs
from ..common.models import load_tokenizer, model_meta
from ..common.paths import smoke
from ..common.progress import bar, fmt, log
from ..common.seed import set_seed
from . import awq, data, evaluate, prune, storage
from .allocate import bit_allocation, digest, sparsity_allocation
from .calib import REP, calib_error, dense_stats, gram_err
from .conditions import CONDS, PRUNE_KINDS, QUANT_KINDS, T1f, Ctx, awq_scales, build, p3_alloc_path, q3_alloc_path
from .eligible import checks, eligible, inventory, units
from .layerwise import Hooks, block_forward, full, linears
from .quant import fake_quant


def cmd_data(cfg, a):
    if smoke():
        from ..common.smoke import model_path
        model_path(cfg["model"]["name"])
        data.build_smoke(cfg, load_tokenizer(cfg["model"]["name"]))
    else:
        data.build_course(cfg)


def _eval_parts(ctx, cond, d):
    cfg, model, tok = ctx.cfg, ctx.model, ctx.tok
    e = cfg["eval"]
    if not exists(d / "dev.json"):
        save_json(d / "dev.json", dict(dev_nll=evaluate.mean_nll(model, ctx.dev, e["calib_batch"], e["logit_chunk"], "dev nll"),
                                       calib_nll=evaluate.mean_nll(model, ctx.calib, e["calib_batch"], e["logit_chunk"], "calib nll")))
    for key, nm in [("wikitext", "ppl_wikitext"), ("c4val", "ppl_c4")]:
        if not exists(d / f"{nm}.json"):
            rows, summ = evaluate.ppl(model, data.windows(cfg, key), tok.pad_token_id, e["ppl_batch"], e["logit_chunk"], f"{cond} {key} ppl")
            save_jsonl(d / f"{nm}.jsonl", rows)
            save_json(d / f"{nm}.json", summ)
    n = cfg["data"]["hellaswag_n"] if cond in cfg["full_hellaswag"] else cfg["data"]["hellaswag_diag_n"]
    if not exists(d / "hellaswag.json"):
        rows, summ = evaluate.hellaswag(model, tok, data.hellaswag(cfg, n), e["hs_batch"], e["logit_chunk"], f"{cond} hellaswag n={n}")
        save_jsonl(d / "hellaswag.jsonl", rows)
        save_json(d / "hellaswag.json", summ)
    if not exists(d / "continuations.json"):
        save_json(d / "continuations.json", evaluate.continuations(model, tok, data.windows(cfg, "wikitext"), e["continuation_prompts"],
                                                                    e["continuation_prompt_tokens"], e["continuation_new_tokens"]))


def baseline_checks(ctx):
    model = ctx.model
    out = checks(model)
    ids = ctx.dev[:2].to(next(model.parameters()).device)
    lp16 = token_logprobs(model, ids, None, 256)
    m32 = copy.deepcopy(model).float()
    lp32 = token_logprobs(m32, ids, None, 256)
    del m32
    torch.cuda.empty_cache()
    logits = model(ids[:, :64]).logits
    out["fp16_vs_fp32"] = dict(nll_fp16=-lp16[:, 1:].mean().item(), nll_fp32=-lp32[:, 1:].mean().item(),
                               max_abs_token_logprob_diff=(lp16 - lp32).abs().max().item(), logits_finite=bool(torch.isfinite(logits).all().item()))
    out["model"] = model_meta(model, ctx.tok)
    out["units"] = units(model)
    return out


def cmd_quality(cfg, a):
    cond = a.cond
    d = T1f("conditions", cond, "x").parent
    if exists(d / "summary.json"):
        log(f"{cond} already complete")
        return
    set_seed(cfg["seed"])
    ctx = Ctx(cfg)
    save_json(d / "env.json", env_report())
    if cond == "baseline" and not exists(T1f("checks", "baseline_checks.json")):
        save_json(T1f("checks", "baseline_checks.json"), baseline_checks(ctx))
    meta, col, row = build(cond, ctx)
    spec = CONDS[cond]
    meta["nonzero"] = prune.nonzero_stats(ctx.model)
    meta["storage_dense"] = storage.dense_fp16(ctx.model)
    if spec["kind"] in PRUNE_KINDS:
        meta["storage"] = storage.sparse16(ctx.model)
    elif spec["kind"] in QUANT_KINDS:
        from .conditions import bits_fn
        bits_of, _ = bits_fn(cond, ctx)
        meta["storage"] = storage.quantized(ctx.model, bits_of, cfg["quant"]["group"], cfg["quant"]["meta_bytes_per_group"])
    else:
        meta["storage"] = meta["storage_dense"]
    if "serialized_bytes" in meta:
        meta["serialized_matches_analytic"] = meta["serialized_bytes"] == meta["storage"]["total_bytes"]
    save_json(d / "meta.json", meta)
    if not exists(d / "calib_error.json"):
        inps, kw = ctx.inputs()
        save_json(d / "calib_error.json", calib_error(ctx.model, ctx.snap, inps, kw, ctx.bs, col, row))
    _eval_parts(ctx, cond, d)
    summ = dict(cond=cond, **spec, compression_seconds=meta["compression_seconds"], sparsity=meta["nonzero"]["sparsity"],
                total_bytes=meta["storage"]["total_bytes"], eligible_bytes=meta["storage"]["eligible_bytes"],
                nominal_bits=meta["storage"]["nominal_bits_per_eligible"], calib_error=load_json(d / "calib_error.json")["mean_unit"],
                calib_block_error=load_json(d / "calib_error.json")["mean_block"], **load_json(d / "dev.json"),
                ppl_wikitext=load_json(d / "ppl_wikitext.json")["ppl"], ppl_c4=load_json(d / "ppl_c4.json")["ppl"],
                nll_wikitext=load_json(d / "ppl_wikitext.json")["mean_nll"], nll_c4=load_json(d / "ppl_c4.json")["mean_nll"],
                n_wikitext=load_json(d / "ppl_wikitext.json")["n_tokens"], n_c4=load_json(d / "ppl_c4.json")["n_tokens"],
                hs_n=load_json(d / "hellaswag.json")["n"], hs_acc=load_json(d / "hellaswag.json")["acc"], hs_acc_norm=load_json(d / "hellaswag.json")["acc_norm"])
    save_json(d / "summary.json", summ)
    log(f"{cond} done: {fmt(**{k: summ[k] for k in ['ppl_wikitext', 'ppl_c4', 'hs_acc_norm', 'sparsity']})}")


def cmd_stats(cfg, a):
    if exists(T1f("stats", "dense_stats.json")):
        return
    ctx = Ctx(cfg)
    inps, kw = ctx.inputs()
    t0 = time.time()
    u, sq, ab = dense_stats(ctx.model, inps, kw, ctx.bs, cfg["prune"]["sparsities"], cfg["prune"]["owl_m"])
    save_torch(T1f("stats", "sqnorm.pt"), sq)
    save_torch(T1f("stats", "meanabs.pt"), ab)
    save_json(T1f("stats", "dense_stats.json"), dict(units=u, seconds=time.time() - t0, inventory=inventory(ctx.model)))


def cmd_awq(cfg, a):
    ctx = Ctx(cfg)
    b = int(a.bits)
    awq_scales(ctx, lambda n: b, f"b{b}")


def _calib_nll(ctx):
    e = ctx.cfg["eval"]
    return evaluate.mean_nll(ctx.model, ctx.calib, e["calib_batch"], e["logit_chunk"])


def _done(path, key):
    return {r[key] if not isinstance(key, tuple) else tuple(r[k] for k in key) for r in (load_jsonl(path) if exists(path) else [])}


def cmd_probe_prune(cfg, a):
    s = float(a.sparsity)
    ctx = Ctx(cfg)
    sq = load_torch(T1f("stats", "sqnorm.pt"))
    out = T1f("probes", f"prune_s{int(round(s * 100))}_shard{a.shard}.jsonl")
    done = _done(out, "unit")
    base_path = T1f("probes", "calib_base.json")
    if not exists(base_path):
        save_json(base_path, dict(calib_nll=_calib_nll(ctx)))
    base = load_json(base_path)["calib_nll"]
    todo = [(n, m) for k, (n, m) in enumerate(eligible(ctx.model)) if k % a.nshards == a.shard and n not in done]
    pb = bar(todo, desc=f"prune probes s={s} shard {a.shard}")
    for n, m in pb:
        W = m.weight.data
        sc = prune.wanda_scores(W, sq[n].to(W.device))
        mask = prune.row_mask(sc, prune.row_counts(W.shape[0], int(round(s * W.numel())), W.device))
        W[mask] = 0
        nll = _calib_nll(ctx)
        W.copy_(ctx.snap[n + ".weight"])
        append_jsonl(out, dict(unit=n, sparsity=s, nll=nll, delta=nll - base))
        pb.set_postfix(fmt(delta=nll - base))


def _group_of(short):
    return {"self_attn.q_proj": "qkv", "self_attn.k_proj": "qkv", "self_attn.v_proj": "qkv", "self_attn.o_proj": "o",
            "mlp.gate_proj": "mlp", "mlp.up_proj": "mlp", "mlp.down_proj": "down"}[short]


def _group_names(i, gname):
    for g, prev, lins, _ in awq.GROUPS:
        if g == gname:
            names = [full(i, l) + ".weight" for l in lins] + [full(i, prev) + ".weight"]
            if g == "o":
                names.append(full(i, prev) + ".bias")
            return names, prev, lins


def cmd_probe_quant(cfg, a):
    ctx = Ctx(cfg)
    bits = cfg["quant"]["probe_bits"]
    scales = {b: awq_scales(ctx, lambda n, b=b: b, f"b{b}")[0] for b in bits}
    out = T1f("probes", f"quant_shard{a.shard}.jsonl")
    done = _done(out, ("unit", "bits"))
    base_path = T1f("probes", "calib_base.json")
    if not exists(base_path):
        save_json(base_path, dict(calib_nll=_calib_nll(ctx)))
    base = load_json(base_path)["calib_nll"]
    todo = [(k, n, b) for k, (n, _) in enumerate(eligible(ctx.model)) for b in bits if k % a.nshards == a.shard and (n, b) not in done]
    pb = bar(todo, desc=f"quant probes shard {a.shard}")
    group = cfg["quant"]["group"]
    for _, n, b in pb:
        i = int(n.split(".")[2])
        short = ".".join(n.split(".")[3:])
        g = _group_of(short)
        names, prev, lins = _group_names(i, g)
        layer = ctx.model.model.layers[i]
        awq.fold(layer, g, prev, lins, scales[b][i][g]["scale"].to(layer.mlp.up_proj.weight.device).float(), ctx.model.config)
        m = linears(layer)[short]
        m.weight.data = fake_quant(m.weight.data, b, group)
        nll = _calib_nll(ctx)
        from .eligible import restore
        restore(ctx.model, ctx.snap, [x for x in names if x in ctx.snap])
        append_jsonl(out, dict(unit=n, bits=b, nll=nll, delta=nll - base))
        pb.set_postfix(fmt(bits=b, delta=nll - base))


@torch.no_grad()
def cmd_qgram(cfg, a):
    if exists(T1f("probes", "qgram.json")):
        return
    ctx = Ctx(cfg)
    bits = cfg["quant"]["probe_bits"]
    group = cfg["quant"]["group"]
    scales = {b: awq_scales(ctx, lambda n, b=b: b, f"b{b}")[0] for b in bits}
    ctx.restore()
    inps, kw = ctx.inputs()
    x = inps.clone()
    res = {}
    for i, layer in bar(list(enumerate(ctx.model.model.layers)), desc="quant gram sensitivity"):
        reps = {k: linears(layer)[k] for k in set(REP.values())}
        G = {k: torch.zeros(m.weight.shape[1], m.weight.shape[1], device=x.device) for k, m in reps.items()}
        hooks = Hooks(reps, lambda k, v: G[k].addmm_(v.float().t(), v.float()))
        outs = block_forward(layer, x, kw, ctx.bs)
        hooks.remove()
        for short, m in linears(layer).items():
            W = m.weight.data.float()
            n = full(i, short)
            res[n] = {}
            for b in bits:
                col, row = awq.effective_scales(i, scales[b], ctx.model.config)
                c = col[n].to(W.device)
                r = row[n].to(W.device) if n in row else torch.ones(W.shape[0], device=W.device)
                Wq = fake_quant((W / r[:, None] * c[None, :]).half(), b, group).float()
                Weff = Wq * r[:, None] / c[None, :]
                res[n][str(b)] = gram_err(Weff - W, G[REP[short]]) / (x.shape[0] * x.shape[1])
        x = outs
    save_json(T1f("probes", "qgram.json"), res)


def _sens_prune(cfg, s, measure, names):
    if measure == "delta_nll":
        rows = [r for f in glob.glob(str(T1f("probes", f"prune_s{int(round(s * 100))}_shard*.jsonl"))) for r in load_jsonl(f)]
        d = {r["unit"]: r["delta"] for r in rows}
        return [d[n] for n in names]
    st = load_json(T1f("stats", "dense_stats.json"))["units"]
    if measure == "gram_error":
        return [st[n]["by_sparsity"][str(s)]["wanda_err"] for n in names]
    return [st[n]["owl_outlier"] for n in names]


def cmd_p3cand(cfg, a):
    s, lam, measure = float(a.sparsity), float(a.lam), a.measure
    tag = f"p3_s{int(round(s * 100))}_{measure if lam > 0 else 'uniform'}_l{lam:g}"
    out = T1f("alloc", "candidates", f"{tag}.json")
    if exists(out):
        return
    ctx = Ctx(cfg)
    names = [n for n, _ in eligible(ctx.model)]
    sizes = [m.weight.numel() for _, m in eligible(ctx.model)]
    sens = _sens_prune(cfg, s, measure, names) if lam > 0 else [0.0] * len(names)
    lo, hi = cfg["prune"]["bounds"]
    zeros, fr = sparsity_allocation(sizes, sens, s, lam, lo, hi)
    counts = {n: int(z) for n, z in zip(names, zeros)}
    inps, kw = ctx.inputs()
    ctx.restore()
    prune.wanda(ctx.model, inps, kw, ctx.bs, counts)
    dev = evaluate.mean_nll(ctx.model, ctx.dev, cfg["eval"]["calib_batch"], cfg["eval"]["logit_chunk"], f"dev nll {tag}")
    alloc = dict(zeros=counts, fracs=dict(zip(names, fr.tolist())), sensitivity=dict(zip(names, sens)))
    save_json(out, dict(tag=tag, sparsity=s, measure=measure if lam > 0 else "uniform", lam=lam, dev_nll=dev, total_zeros=int(sum(zeros)),
                        target_zeros=int(round(s * sum(sizes))), digest=digest(counts), **alloc))
    log(f"{tag}: dev nll {dev:.4f}")


def _sens_quant(cfg, measure, names):
    bits = cfg["quant"]["probe_bits"]
    if measure == "delta_nll":
        rows = [r for f in glob.glob(str(T1f("probes", "quant_shard*.jsonl"))) for r in load_jsonl(f)]
        d = {}
        for r in rows:
            d.setdefault(r["unit"], {})[str(r["bits"])] = r["delta"]
    else:
        d = load_json(T1f("probes", "qgram.json"))
    full_bits = cfg["quant"]["mixed_bits"]
    out = {}
    for n in names:
        row = {str(b): d[n][str(b)] for b in bits if str(b) in d[n]}
        for b in full_bits:
            if str(b) not in row:
                row[str(b)] = 0.0 if b == max(full_bits) else row[str(min([x for x in bits if x > b], default=max(bits)))]
        out[n] = row
    return out


def cmd_q3cand(cfg, a):
    budget, measure = a.budget, a.measure
    tag = f"q3_{budget}_{measure}"
    out = T1f("alloc", "candidates", f"{tag}.json")
    if exists(out):
        return
    ctx = Ctx(cfg)
    names = [n for n, _ in eligible(ctx.model)]
    sizes = {n: m.weight.numel() for n, m in eligible(ctx.model)}
    b0 = cfg["quant"]["q3_budgets"][budget]
    delta = _sens_quant(cfg, measure, names)
    bits, used = bit_allocation(sizes, delta, b0 * sum(sizes.values()), cfg["quant"]["mixed_bits"])
    dg = digest(bits)
    group = cfg["quant"]["group"]
    scales, sec, _ = awq_scales(ctx, lambda n: bits[n], f"mixed_{dg}")
    ctx.restore()
    awq.apply(ctx.model, scales)
    from .conditions import quantize_all
    quantize_all(ctx.model, lambda n: bits[n], group)
    dev = evaluate.mean_nll(ctx.model, ctx.dev, cfg["eval"]["calib_batch"], cfg["eval"]["logit_chunk"], f"dev nll {tag}")
    st = storage.quantized(ctx.model, lambda n: bits[n], group, cfg["quant"]["meta_bytes_per_group"])
    ref = storage.quantized(ctx.model, lambda n: b0, group, cfg["quant"]["meta_bytes_per_group"])
    hist = {str(b): sum(1 for v in bits.values() if v == b) for b in cfg["quant"]["mixed_bits"]}
    save_json(out, dict(tag=tag, budget=budget, measure=measure, dev_nll=dev, bits=bits, digest=dg, payload_bits=used,
                        budget_bits=b0 * sum(sizes.values()), total_bytes=st["total_bytes"], budget_total_bytes=ref["total_bytes"],
                        within_budget=st["total_bytes"] <= ref["total_bytes"], histogram=hist, awq_seconds=sec, sensitivity=delta))
    log(f"{tag}: dev nll {dev:.4f} bytes {st['total_bytes']} / {ref['total_bytes']}")


def cmd_q2dev(cfg, a):
    out = T1f("alloc", "candidates", f"q2_b{a.bits}_uniform.json")
    if exists(out):
        return
    ctx = Ctx(cfg)
    b = int(a.bits)
    scales, _, _ = awq_scales(ctx, lambda n: b, f"b{b}")
    ctx.restore()
    awq.apply(ctx.model, scales)
    from .conditions import quantize_all
    quantize_all(ctx.model, lambda n: b, cfg["quant"]["group"])
    dev = evaluate.mean_nll(ctx.model, ctx.dev, cfg["eval"]["calib_batch"], cfg["eval"]["logit_chunk"], f"dev nll q2 b{b}")
    save_json(out, dict(tag=f"q2_b{b}_uniform", bits=b, dev_nll=dev))


def cmd_freeze(cfg, a):
    sel = {}
    for s in cfg["prune"]["p3_sparsities"]:
        cands = [load_json(f) for f in glob.glob(str(T1f("alloc", "candidates", f"p3_s{int(round(s * 100))}_*.json")))]
        adaptive = [c for c in cands if c["measure"] != "uniform"]
        best = min(adaptive, key=lambda c: c["dev_nll"])
        assert best["total_zeros"] == best["target_zeros"]
        record = dict(best, selection=dict(rule="minimum dev NLL (32-sequence C4 train dev manifest) over adaptive candidates",
                                           candidates=[{k: c[k] for k in ["tag", "measure", "lam", "dev_nll"]} for c in cands], frozen_at=time.time()))
        save_json(p3_alloc_path(s), record)
        sel[f"p3_s{int(round(s * 100))}"] = best["tag"]
    for budget in cfg["quant"]["q3_budgets"]:
        cands = [load_json(f) for f in glob.glob(str(T1f("alloc", "candidates", f"q3_{budget}_*.json")))]
        best = min([c for c in cands if c["within_budget"]], key=lambda c: c["dev_nll"])
        b0 = cfg["quant"]["q3_budgets"][budget]
        ref = T1f("alloc", "candidates", f"q2_b{b0}_uniform.json")
        record = dict(best, selection=dict(rule="minimum dev NLL over sensitivity measures, budget-feasible only",
                                           candidates=[{k: c[k] for k in ["tag", "measure", "dev_nll", "total_bytes", "budget_total_bytes"]} for c in cands],
                                           uniform_reference=load_json(ref) if exists(ref) else None, frozen_at=time.time()))
        save_json(q3_alloc_path(budget), record)
        sel[f"q3_{budget}"] = best["tag"]
    save_json(T1f("alloc", "selection.json"), sel)
    log(f"frozen allocations: {sel}")


def cmd_resources(cfg, a):
    from .resources import measure
    ctx = None
    conds = a.conds.split(",") if a.conds else list(CONDS)
    for cond in conds:
        out = T1f("conditions", cond, "resources.json")
        if exists(out):
            continue
        if ctx is None:
            ctx = Ctx(cfg)
        meta, _, _ = build(cond, ctx, serialize=False)
        r = measure(ctx.model, cfg, len(ctx.tok), cfg["seed"])
        r["compression_seconds_rebuild"] = meta["compression_seconds"]
        save_json(out, r)
        log(f"{cond} resources: prefill512 {r['prefill_512']['latency']['median'] if 'prefill_512' in r else ''}")


def cmd_report(cfg, a):
    from .report import report
    report(cfg)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd")
    p.add_argument("--cond")
    p.add_argument("--conds", default="")
    p.add_argument("--bits")
    p.add_argument("--sparsity")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshards", type=int, default=1)
    p.add_argument("--measure")
    p.add_argument("--lam", default="0")
    p.add_argument("--budget")
    a = p.parse_args()
    cfg = load_config("task1")
    fn = {
        "data": cmd_data, "quality": cmd_quality, "stats": cmd_stats, "awq": cmd_awq, "probe-prune": cmd_probe_prune,
        "probe-quant": cmd_probe_quant, "qgram": cmd_qgram, "p3cand": cmd_p3cand, "q3cand": cmd_q3cand, "q2dev": cmd_q2dev,
        "freeze": cmd_freeze, "resources": cmd_resources, "report": cmd_report,
    }[a.cmd]
    fn(cfg, a)


if __name__ == "__main__":
    main()
