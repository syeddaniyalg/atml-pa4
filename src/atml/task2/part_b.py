import time

import numpy as np
import torch
import torch.nn.functional as F

from ..common.env import env_report
from ..common.io import append_jsonl, exists, load_jsonl, load_torch, save_json, save_torch
from ..common.paths import out_file
from ..common.progress import bar, fmt, log
from ..common.seed import set_seed
from ..common.timing import bench, free, is_oom, peak, summarize, sync
from . import mqar
from .tiny import TinyLM, causal_linear, dilated_mask, n_params, topk_attention, window_mask

KS = [4, 8, 16]


def B_(*p):
    return out_file("task2", "part_b", *p)


def build_sets(cfg):
    b = cfg["part_b"]
    n_valid = mqar.validate_all()
    hashes = {}
    for stream, n in [("dev", b["dev_n"]), ("test", b["test_n"])]:
        for K in KS:
            for reg in mqar.REGIMES:
                p = B_("sets", f"{stream}_k{K}_{reg}.pt")
                if not exists(p):
                    save_torch(p, mqar.frozen(stream, K, reg, n))
                s = load_torch(p)
                hashes[(stream, K, reg)] = {mqar.seq_hash(t) for t in s["tokens"].numpy()}
    train_h = set()
    for K in KS:
        for reg in mqar.REGIMES:
            for sd in b["seeds"]:
                tok, _ = mqar.train_batch(K, reg, sd, 0, b["batch"])
                train_h |= {mqar.seq_hash(t) for t in tok.numpy()}
    test_h = set().union(*[v for k, v in hashes.items() if k[0] == "test"])
    dev_h = set().union(*[v for k, v in hashes.items() if k[0] == "dev"])
    stats = {}
    for K in KS:
        for reg in mqar.REGIMES:
            s = load_torch(B_("sets", f"test_k{K}_{reg}.pt"))
            d = s["dist"].numpy().reshape(-1)
            stats[f"k{K}_{reg}"] = dict(n_seq=int(s["tokens"].shape[0]), n_queries=int(d.size), dist_min=int(d.min()), dist_max=int(d.max()),
                                        dist_mean=float(d.mean()), bins=[int(((d >= lo) & (d < hi)).sum()) for lo, hi in mqar.BINS],
                                        dist_mod4_nonzero=int((d % 4 != 0).sum()))
    save_json(B_("sets", "checks.json"), dict(
        source="course atml-pa4-datasets frozen MQAR development/test files; training stream from scripts/mqar_generator.make_example('train', K, regime, index)",
        validated_records=n_valid, test_dev_overlap=len(test_h & dev_h), test_train_sample_overlap=len(test_h & train_h), train_sample_size=len(train_h),
        train_index_rule="index = (seed - 6304) * 10^7 + step * batch + j", receptive_field_window_two_layers=2 * (b["window"] - 1), stats=stats,
        source_position="key position; distance = query position - key position",
    ))


def schedule(step, b):
    if step < b["warmup"]:
        return (step + 1) / b["warmup"]
    frac = (step - b["warmup"]) / max(1, b["updates"] - b["warmup"])
    return 1.0 - (1.0 - b["final_lr_frac"]) * min(1.0, frac)


def loss_acc(logits, labels):
    m = labels >= 0
    lg = logits[m]
    lb = labels[m]
    return F.cross_entropy(lg.float(), lb), (lg.argmax(-1) == lb).float().mean()


@torch.no_grad()
def evaluate(model, s, batch, kind=None):
    model.eval()
    dev = next(model.parameters()).device
    corr, tot_loss, n = [], 0.0, 0
    for i in range(0, s["tokens"].shape[0], batch):
        tok = s["tokens"][i:i + batch].to(dev)
        lab = s["labels"][i:i + batch].to(dev)
        lg = model(tok, kind)
        q = s["qpos"][i:i + batch].to(dev)
        pred = lg.gather(1, q[..., None].expand(-1, -1, lg.shape[-1])).argmax(-1)
        ans = s["answer"][i:i + batch].to(dev) - mqar.VALUES[0]
        corr.append((pred == ans).cpu())
        l, _ = loss_acc(lg, lab)
        tot_loss += l.item() * tok.shape[0]
        n += tok.shape[0]
    model.train()
    c = torch.cat(corr).numpy()
    d = s["dist"].numpy()
    bins = {f"[{lo},{hi})": float(c[(d >= lo) & (d < hi)].mean()) if ((d >= lo) & (d < hi)).any() else None for lo, hi in mqar.BINS}
    return dict(acc=float(c.mean()), loss=tot_loss / n, bins=bins, n_queries=int(c.size)), c


def run_dir(name, seed):
    return B_("runs", f"{name}_s{seed}", "x").parent


def train(cfg, run, seed):
    b = cfg["part_b"]
    d = run_dir(run["name"], seed)
    if exists(d / "test.json"):
        log(f"{run['name']} seed {seed} complete")
        return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(seed)
    model = TinyLM(b, run["attn"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=b["lr"], weight_decay=b["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: schedule(s, b))
    start = 0
    if exists(d / "state.pt"):
        st = load_torch(d / "state.pt")
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start = st["step"]
        torch.set_rng_state(st["rng"])
        log(f"resumed {run['name']} seed {seed} at step {start}")
    save_json(d / "config.json", dict(run=run, seed=seed, params=n_params(model), env=env_report(), train_cfg=b))
    devsets = {reg: load_torch(B_("sets", f"dev_k{run['k']}_{reg}.pt")) for reg in mqar.REGIMES}
    pb = bar(range(start, b["updates"]), desc=f"{run['name']} s{seed}", initial=start, total=b["updates"])
    t_last, steps_t = time.time(), 0
    for step in pb:
        tok, lab = mqar.train_batch(run["k"], run["regime"], seed, step, b["batch"])
        tok, lab = tok.to(dev), lab.to(dev)
        loss, acc = loss_acc(model(tok), lab)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), b["clip"])
        opt.step()
        sched.step()
        steps_t += 1
        if (step + 1) % b["log_every"] == 0:
            sync()
            el = time.time() - t_last
            append_jsonl(d / "curve.jsonl", dict(step=step + 1, loss=loss.item(), acc=acc.item(), lr=sched.get_last_lr()[0],
                                                 grad_norm=gn.item(), ms_per_step=1000 * el / steps_t))
            t_last, steps_t = time.time(), 0
            pb.set_postfix(fmt(loss=loss.item(), acc=acc.item(), lr=sched.get_last_lr()[0]))
        if step + 1 in b["eval_steps"]:
            row = dict(step=step + 1)
            for reg, s in devsets.items():
                row[reg] = evaluate(model, s, b["eval_batch"])[0]
            append_jsonl(d / "dev_evals.jsonl", row)
            save_torch(d / f"ckpt_{step + 1}.pt", model.state_dict())
            pb.write(f"{run['name']} s{seed} step {step + 1} dev acc " + " ".join(f"{r}={row[r]['acc']:.3f}" for r in devsets))
        if (step + 1) % b["save_every"] == 0 or step + 1 == b["updates"]:
            save_torch(d / "state.pt", dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step + 1, rng=torch.get_rng_state()))
    save_torch(d / "final.pt", model.state_dict())
    test(cfg, run, seed, model)


def test(cfg, run, seed, model):
    b = cfg["part_b"]
    d = run_dir(run["name"], seed)
    out, arrays = {}, {}
    kinds = [None] + (["window"] if run["attn"] == "dense" else [])
    for kind in kinds:
        tag = "trained" if kind is None else "test_time_window"
        out[tag] = {}
        for K in KS:
            for reg in mqar.REGIMES:
                s = load_torch(B_("sets", f"test_k{K}_{reg}.pt"))
                r, c = evaluate(model, s, b["eval_batch"], kind)
                r["chance_label"] = 1 / 64
                r["chance_in_example"] = 1 / K
                out[tag][f"k{K}_{reg}"] = r
                arrays[f"{tag}_k{K}_{reg}_correct"] = c
                arrays[f"{tag}_k{K}_{reg}_dist"] = s["dist"].numpy()
    np.savez_compressed(d / "test_queries.npz", **arrays)
    save_json(d / "test.json", dict(run=run, seed=seed, params=n_params(model), **out))
    log(f"{run['name']} s{seed} test: " + " ".join(f"{k}={v['acc']:.3f}" for k, v in out["trained"].items()))


def pair_counts(cfg):
    b = cfg["part_b"]
    T, W, dil, H, dh = b["seq_len"], b["window"], b["dilation"], b["heads"], b["d_model"] // b["heads"]
    causal = T * (T + 1) // 2
    win = int(window_mask(T, W, "cpu").sum())
    dl = dilated_mask(T, W, dil, H, "cpu").sum((1, 2)).tolist()
    rows = dict(
        T=T, dense=dict(pairs_per_head=causal, scored_pairs_per_head=causal, positions_per_query_max=T, kv_cache_bytes_fp32=2 * T * b["d_model"] * 4),
        window=dict(pairs_per_head=win, positions_per_query_max=W, mask_bytes_bool=T * T, kv_buffer_bytes_fp32=2 * W * b["d_model"] * 4),
        dilated=dict(pairs_per_head=dl, total_pairs=int(sum(dl)), positions_per_query_max=W, mask_bytes_bool=H * T * T,
                     reachable_offsets_dilated=f"0..{dil * (W - 1)} step {dil}"),
        linear=dict(pairs_per_head=causal, state_floats_per_head=dh * dh + dh, state_bytes_per_layer_fp32=H * (dh * dh + dh) * 4,
                    note="state replaces the KV cache; chunked training materialises per-chunk prefix states (T/chunk x d x d per head)"),
        topk=dict(attended_pairs_per_head=win, scored_pairs_per_head=causal, positions_per_query_max=b["topk"],
                  note="all causal scores are computed before selection; cost stays quadratic"),
    )
    save_json(B_("pair_counts.json"), rows)
    return rows


def sweep(cfg):
    b = cfg["part_b"]
    path = B_("sweep.jsonl")
    done = {(r["kind"], r["T"]) for r in (load_jsonl(path) if exists(path) else [])}
    H, dh, Bt = b["heads"], b["d_model"] // b["heads"], b["sweep_batch"]
    dev = "cuda"
    ops = {
        "dense": lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=True),
        "window_mask": lambda q, k, v: F.scaled_dot_product_attention(q, k, v, attn_mask=window_mask(q.shape[2], b["window"], dev)),
        "dilated_mask": lambda q, k, v: F.scaled_dot_product_attention(q, k, v, attn_mask=dilated_mask(q.shape[2], b["window"], b["dilation"], H, dev)),
        "linear_chunked": lambda q, k, v: causal_linear(q, k, v, b["linear_chunk"]),
        "topk": lambda q, k, v: topk_attention(q, k, v, b["topk"]),
    }
    save_json(B_("sweep_env.json"), env_report())
    for T in bar(b["sweep_lengths"], desc="inference sweep"):
        g = torch.Generator(device=dev).manual_seed(T)
        q, k, v = [torch.randn(Bt, H, T, dh, device=dev, generator=g) for _ in range(3)]
        for kind, fn in ops.items():
            if (kind, T) in done:
                continue
            row = dict(kind=kind, T=T, B=Bt, H=H, d=dh, dtype="float32", unit="ms")
            try:
                with torch.no_grad():
                    fn(q, k, v)
                    sync()
                    torch.cuda.reset_peak_memory_stats()
                    base = torch.cuda.memory_allocated()
                    fn(q, k, v)
                    row["peak_allocated_incremental"] = peak()["peak_allocated"] - base
                    row["latency"] = summarize(bench(lambda: fn(q, k, v), b["sweep_warmup"], b["sweep_reps"]))
                row["materialized"] = {"window_mask": f"dense bool mask {T}x{T}", "dilated_mask": f"dense bool mask {H}x{T}x{T}",
                                       "linear_chunked": f"chunk prefix states {T // b['linear_chunk']}x{dh}x{dh} per head",
                                       "topk": f"full score matrix {T}x{T} per head before selection"}.get(kind, "fused SDPA causal")
                row["status"] = "ok"
            except Exception as e:
                row.update(status="oom" if is_oom(e) else "error", error=str(e)[:200])
            free()
            append_jsonl(path, row)


@torch.no_grad()
def train_throughput(cfg):
    b = cfg["part_b"]
    out = {}
    dev = "cuda"
    for kind in ["dense", "window", "dilated", "linear", "topk"]:
        torch.manual_seed(0)
        model = TinyLM(b, kind).to(dev)
        tok, lab = mqar.train_batch(16, "mixed", 6304, 0, b["batch"])
        tok, lab = tok.to(dev), lab.to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

        def step():
            with torch.enable_grad():
                loss, _ = loss_acc(model(tok), lab)
                opt.zero_grad()
                loss.backward()
                opt.step()
        torch.cuda.reset_peak_memory_stats()
        t = bench(step, 3, 20)
        out[kind] = dict(train_step=summarize(t), peak_allocated=peak()["peak_allocated"], params=n_params(model),
                         forward=summarize(bench(lambda: model(tok), 3, 20)))
    save_json(B_("train_throughput.json"), out)
