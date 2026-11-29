import torch

from ..common.env import env_report
from ..common.io import append_jsonl, exists, load_jsonl, save_json
from ..common.paths import out_file
from ..common.progress import bar, fmt, log
from ..common.timing import bench, free, is_oom, peak, reset_peak, summarize, sync
from .attention import BACKENDS, dense_attention, dispatched_backend, errs, score_bytes, sdpa, tile_bytes, tiled_attention

DT = dict(float16=torch.float16, float32=torch.float32, float64=torch.float64)


def A(*p):
    return out_file("task2", "part_a", *p)


def inputs(cfg, L, dtype, seed=6304, grad=False):
    a = cfg["part_a"]
    g = torch.Generator(device="cuda").manual_seed(seed + L)
    shp = (a["batch"], a["heads"], L, a["head_dim"])
    q, k, v, do = [torch.randn(shp, device="cuda", generator=g, dtype=torch.float32) for _ in range(4)]
    out = [t.to(DT[dtype]).requires_grad_(grad) for t in (q, k, v)]
    return out + [do.to(DT[dtype])]


def methods(cfg):
    a = cfg["part_a"]
    m = {"dense": lambda q, k, v: dense_attention(q, k, v), f"tiled_{a['bench_tile']}": lambda q, k, v: tiled_attention(q, k, v, a["bench_tile"]),
         "sdpa_default": lambda q, k, v: sdpa(q, k, v)}
    for b in BACKENDS:
        m[f"sdpa_{b.lower()}"] = lambda q, k, v, b=b: sdpa(q, k, v, b)
    return m


def _run(fn, q, k, v, do, grad):
    out = fn(q, k, v)
    if not grad:
        return out.detach(), None
    gq, gk, gv = torch.autograd.grad(out, (q, k, v), do)
    return out.detach(), (gq, gk, gv)


def _reference(cfg, L, grad, src, ref_dtype=torch.float32):
    q, k, v, do = inputs(cfg, L, src)
    q, k, v = [t.detach().to(ref_dtype).requires_grad_(grad) for t in (q, k, v)]
    return _run(lambda a, b, c: dense_attention(a, b, c), q, k, v, do.to(ref_dtype), grad)


def correctness(cfg):
    a = cfg["part_a"]
    path = A("correctness.jsonl")
    done = {(r["dtype"], r["L"], r["method"]) for r in (load_jsonl(path) if exists(path) else [])}
    for L, dtype in bar([(L, d) for L in a["lengths"] for d in a["dtypes"]], desc="part A correctness"):
        if all((dtype, L, n) in done for n in methods(cfg)):
            continue
        grad = L <= a["grad_max_len"]
        try:
            ref_o, ref_g = _reference(cfg, L, grad, dtype)
        except Exception as e:
            if not is_oom(e):
                raise
            free()
            for name in methods(cfg):
                append_jsonl(path, dict(dtype=dtype, L=L, method=name, status="reference_oom"))
            continue
        ref64 = _reference(cfg, L, grad, dtype, torch.float64) if L <= a["fp64_max_len"] else None
        for name, fn in methods(cfg).items():
            if (dtype, L, name) not in done:
                append_jsonl(path, _check(cfg, fn, name, L, dtype, grad, ref_o, ref_g, ref64))
        del ref_o, ref_g, ref64
        free()


def _check(cfg, fn, name, L, dtype, grad, ref_o, ref_g, ref64):
    row = dict(dtype=dtype, L=L, method=name, reference="dense FP32 on the same rounded inputs")
    try:
        q, k, v, do = inputs(cfg, L, dtype, grad=grad)
        o, g = _run(fn, q, k, v, do, grad)
        row.update(status="ok", out=errs(o, ref_o), finite=bool(torch.isfinite(o).all().item()))
        if ref64 is not None:
            row["out_vs_fp64"] = errs(o, ref64[0])
        if grad:
            row["grad"] = {n: errs(x, r) for n, x, r in zip("qkv", g, ref_g)}
            if ref64 is not None:
                row["grad_vs_fp64"] = {n: errs(x, r) for n, x, r in zip("qkv", g, ref64[1])}
        k2, v2 = k.detach().clone(), v.detach().clone()
        i = L // 2
        k2[:, :, i + 1:] = torch.randn_like(k2[:, :, i + 1:])
        v2[:, :, i + 1:] = torch.randn_like(v2[:, :, i + 1:])
        with torch.no_grad():
            o1 = fn(q.detach(), k.detach(), v.detach())
            o2 = fn(q.detach(), k2, v2)
        row["causality_max_abs"] = (o1[:, :, :i + 1].float() - o2[:, :, :i + 1].float()).abs().max().item()
    except Exception as e:
        row.update(status="oom" if is_oom(e) else "unsupported", error=str(e)[:300])
        free()
    return row


def tiles_and_edges(cfg):
    a = cfg["part_a"]
    path = A("tiles_edges.json")
    if exists(path):
        return
    out = dict(tiles=[], edges=[])
    L = min(1024, max(a["lengths"]))
    L = [x for x in a["lengths"] if x <= L][-1]
    for dtype in a["dtypes"]:
        ref_o, ref_g = _reference(cfg, L, True, dtype, torch.float64)
        for t in a["tiles"]:
            q, k, v, do = inputs(cfg, L, dtype, grad=True)
            o, g = _run(lambda x, y, z: tiled_attention(x, y, z, t), q, k, v, do, True)
            reset_peak()
            out["tiles"].append(dict(dtype=dtype, L=L, tile=t, out=errs(o, ref_o), grad={n: errs(x, r) for n, x, r in zip("qkv", g, ref_g)},
                                     tile_bytes=tile_bytes(a["batch"], a["heads"], t, a["head_dim"]),
                                     dense_score_bytes=score_bytes(a["batch"], a["heads"], L, 4)))
    for dtype in a["dtypes"]:
        for scale in [1.0, 30.0, 100.0]:
            q, k, v, do = inputs(cfg, L, dtype)
            q64, k64, v64 = (q.double() * scale, k.double(), v.double())
            ref = dense_attention(q64, k64, v64)
            qs = (q.float() * scale).to(q.dtype)
            row = dict(case=f"extreme_scores_x{scale}", dtype=dtype, L=L)
            for name, fn in methods(cfg).items():
                try:
                    with torch.no_grad():
                        o = fn(qs, k, v)
                    row[name] = dict(finite=bool(torch.isfinite(o).all().item()), **errs(o, ref))
                except Exception as e:
                    row[name] = dict(status="unsupported", error=str(e)[:200])
            out["edges"].append(row)
        q, k, v, do = inputs(cfg, 64, dtype)
        mask = torch.ones(64, 64, dtype=torch.bool, device="cuda")
        mask[5, :] = False
        with torch.no_grad():
            od = dense_attention(q, k, v, mask=mask)
            try:
                os_ = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=torch.tril(mask))
                sd = dict(row_finite=bool(torch.isfinite(os_[:, :, 5]).all().item()), row_max_abs=os_[:, :, 5].float().abs().max().item())
            except Exception as e:
                sd = dict(status="error", error=str(e)[:200])
        out["edges"].append(dict(case="all_masked_row", dtype=dtype, dense=dict(row_finite=bool(torch.isfinite(od[:, :, 5]).all().item()),
                                 row_max_abs=od[:, :, 5].float().abs().max().item()), sdpa_bool_mask=sd,
                                 tiled="not applicable: causal tiling never produces a fully masked row"))
    save_json(path, out)


def benchmark(cfg):
    a = cfg["part_a"]
    path = A("bench.jsonl")
    done = {(r["dtype"], r["L"], r["method"], r["mode"]) for r in (load_jsonl(path) if exists(path) else [])}
    save_json(A("env.json"), env_report())
    combos = [(d, L, m, mode) for d in a["dtypes"] for L in a["lengths"] for m in methods(cfg) for mode in ["forward", "forward_backward"]]
    pb = bar(combos, desc="part A benchmark")
    for dtype, L, name, mode in pb:
        if (dtype, L, name, mode) in done:
            continue
        fn = methods(cfg)[name]
        row = dict(dtype=dtype, L=L, method=name, mode=mode, warmup=a["warmup"], reps=a["reps"], unit="ms")
        try:
            q, k, v, do = inputs(cfg, L, dtype, grad=(mode == "forward_backward"))
            if name == "sdpa_default":
                row["dispatched"] = dispatched_backend(q.detach(), k.detach(), v.detach())
            if mode == "forward":
                def step():
                    with torch.no_grad():
                        fn(q, k, v)
            else:
                def step():
                    o = fn(q, k, v)
                    torch.autograd.grad(o, (q, k, v), do)
            step()
            sync()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            step()
            pk = peak()
            row["peak_allocated_incremental"] = pk["peak_allocated"] - base
            row["peak_reserved"] = pk["peak_reserved"]
            row["latency"] = summarize(bench(step, a["warmup"], a["reps"]))
            row["status"] = "ok"
            pb.set_postfix(fmt(L=L, m=name[:12], ms=row["latency"]["median"]))
        except Exception as e:
            row.update(status="oom" if is_oom(e) else "unsupported", error=str(e)[:300])
        free()
        append_jsonl(path, row)
    log("part A benchmark complete")
