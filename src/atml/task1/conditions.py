import time

import torch

from ..common.io import exists, load_json, load_torch, save_torch
from ..common.models import load_lm, load_tokenizer
from ..common.paths import out_dir, out_file
from ..common.progress import bar
from . import awq, prune
from .data import token_matrix
from .eligible import eligible, restore, snapshot
from .layerwise import batch_size, capture
from .quant import PackedWriter, dequantize, quantize

CONDS = {
    "baseline": dict(kind="dense"),
    "p1_s25": dict(kind="magnitude", s=0.25), "p1_s50": dict(kind="magnitude", s=0.5), "p1_s75": dict(kind="magnitude", s=0.75),
    "p2_s25": dict(kind="wanda", s=0.25), "p2_s50": dict(kind="wanda", s=0.5), "p2_s75": dict(kind="wanda", s=0.75),
    "p2_nm24": dict(kind="wanda_nm", s=0.5),
    "p3_s50": dict(kind="nonuniform", s=0.5), "p3_s75": dict(kind="nonuniform", s=0.75),
    "q1_b8": dict(kind="rtn", bits=8), "q1_b4": dict(kind="rtn", bits=4), "q1_b3": dict(kind="rtn", bits=3),
    "q2_b8": dict(kind="awq", bits=8), "q2_b4": dict(kind="awq", bits=4), "q2_b3": dict(kind="awq", bits=3),
    "q3_int4": dict(kind="mixed", budget="int4"), "q3_int3": dict(kind="mixed", budget="int3"),
}
PRUNE_KINDS = {"magnitude", "wanda", "wanda_nm", "nonuniform"}
QUANT_KINDS = {"rtn", "awq", "mixed"}


def T1(*p):
    return out_dir("task1", *p)


def T1f(*p):
    return out_file("task1", *p)


def p3_alloc_path(s):
    return T1f("alloc", f"p3_s{int(round(s * 100))}.json")


def q3_alloc_path(budget):
    return T1f("alloc", f"q3_{budget}.json")


def awq_path(tag):
    return T1f("awq", f"scales_{tag}.pt")


class Ctx:
    def __init__(self, cfg):
        self.cfg = cfg
        m = cfg["model"]
        self.tok = load_tokenizer(m["name"], m["revision"])
        self.model = load_lm(m["name"], m["revision"], m["dtype"], attn=m["attn"])
        self.snap = snapshot(self.model)
        self._inps = None
        self._calib = None
        self._dev = None
        self.bs = batch_size(cfg["data"]["calib_n"], cfg["eval"]["calib_batch"])

    @property
    def calib(self):
        if self._calib is None:
            self._calib = token_matrix(self.cfg, "calib")
        return self._calib

    @property
    def dev(self):
        if self._dev is None:
            self._dev = token_matrix(self.cfg, "dev")
        return self._dev

    def inputs(self):
        if self._inps is None:
            self._inps = capture(self.model, self.calib, self.bs)
        return self._inps

    def restore(self):
        restore(self.model, self.snap)


def awq_scales(ctx, bits_of, tag):
    p = awq_path(tag)
    if exists(p):
        d = load_torch(p)
        return d["scales"], d["seconds"], True
    ctx.restore()
    inps, kw = ctx.inputs()
    t0 = time.time()
    scales = awq.search(ctx.model, inps, kw, ctx.bs, bits_of, ctx.cfg["quant"]["group"], ctx.cfg["quant"]["awq_grid"], desc=f"awq search {tag}")
    sec = time.time() - t0
    save_torch(p, dict(scales=scales, seconds=sec, tag=tag, grid=ctx.cfg["quant"]["awq_grid"]))
    ctx.restore()
    return scales, sec, False


@torch.no_grad()
def quantize_all(model, bits_of, group, writer=None):
    stats = {}
    for n, m in bar(eligible(model), desc="quantize"):
        W = m.weight.data
        q, s, z, pad = quantize(W, bits_of(n), group)
        if writer is not None:
            writer.quant(q, s, z, bits_of(n))
        m.weight.data = dequantize(q, s, z, group, W.shape[1])
        stats[n] = dict(bits=bits_of(n), pad=pad)
    return stats


def write_uncompressed(model, writer):
    names = {n + ".weight" for n, _ in eligible(model)}
    from ..common.models import unique_params
    for n, p in unique_params(model):
        if n not in names:
            writer.write(p.data.half())


def bits_fn(cond, ctx):
    spec = CONDS[cond]
    if spec["kind"] == "mixed":
        a = load_json(q3_alloc_path(spec["budget"]))
        return lambda n: a["bits"][n], a
    return lambda n: spec["bits"], None


def build(cond, ctx, serialize=True):
    spec, cfg = CONDS[cond], ctx.cfg
    ctx.restore()
    model = ctx.model
    meta = dict(cond=cond, **spec)
    col, row = {}, {}
    t0 = time.time()
    kind = spec["kind"]
    if kind == "magnitude":
        meta["unit_stats"] = prune.magnitude(model, prune.uniform_counts(model, spec["s"]))
    elif kind in ("wanda", "wanda_nm", "nonuniform"):
        inps, kw = ctx.inputs()
        if kind == "nonuniform":
            a = load_json(p3_alloc_path(spec["s"]))
            counts = {n: int(z) for n, z in a["zeros"].items()}
            meta["allocation"] = dict(digest=a["digest"], measure=a["measure"], lam=a["lam"])
        else:
            counts = prune.uniform_counts(model, spec["s"])
        meta["unit_stats"] = prune.wanda(model, inps, kw, ctx.bs, counts, nm=(kind == "wanda_nm"))
    elif kind in QUANT_KINDS:
        bits_of, alloc = bits_fn(cond, ctx)
        if alloc is not None:
            meta["allocation"] = dict(digest=alloc["digest"], measure=alloc["measure"])
        writer = PackedWriter(str(T1f("tmp", f"{cond}.bin"))) if serialize else None
        if kind in ("awq", "mixed"):
            tag = f"b{spec['bits']}" if kind == "awq" else f"mixed_{alloc['digest']}"
            scales, sec, cached = awq_scales(ctx, bits_of, tag)
            meta["awq"] = dict(tag=tag, search_seconds=sec, cached=cached, ratios=[{g: r[g]["ratio"] for g in r} for r in scales],
                               loss=[{g: r[g]["loss"] for g in r} for r in scales], loss_rtn=[{g: r[g]["loss_rtn"] for g in r} for r in scales],
                               procedure=awq.REPRODUCED)
            meta["awq"]["fold_check"] = awq.fold_check(model, scales, ctx.dev[:2])
            awq.apply(model, scales)
            for i in range(len(model.model.layers)):
                c, r = awq.effective_scales(i, scales, model.config)
                col.update(c)
                row.update(r)
        meta["unit_stats"] = quantize_all(model, bits_of, cfg["quant"]["group"], writer)
        if writer is not None:
            write_uncompressed(model, writer)
            meta["serialized_bytes"] = writer.close()
    meta["compression_seconds"] = time.time() - t0
    if kind in PRUNE_KINDS and serialize:
        writer = PackedWriter(str(T1f("tmp", f"{cond}.bin")))
        for _, m in eligible(model):
            writer.sparse(m.weight.data)
        write_uncompressed(model, writer)
        meta["serialized_bytes"] = writer.close()
    return meta, col, row
