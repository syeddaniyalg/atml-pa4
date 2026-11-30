import numpy as np
import torch

from ..common.env import env_report, gpu_snapshot
from ..common.io import append_jsonl, exists, load_jsonl, load_torch, save_json
from ..common.models import eos_ids
from ..common.paths import out_file
from ..common.progress import bar, fmt, log
from ..common.seed import generator
from ..common.timing import bench, peak, reset_peak, summarize
from . import data, lora
from .models import load_draft, load_target
from .sampler import autoregressive, cache_consistency, speculative


def S_(*p):
    return out_file("task3", "spec", *p)


def _row(kind, draft, gamma, rep, it, r, peak_mem):
    keep = {k: r[k] for k in r if k != "tokens"}
    return dict(kind=kind, draft=draft, gamma=gamma, rep=rep, prompt_id=it["id"], workload=data.workload(it), n_tokens=len(r["tokens"]),
                tokens_per_s=len(r["tokens"]) / (r["total_ms"] / 1000), peak_allocated=peak_mem, **keep)


def run(cfg, draft_name):
    sp = cfg["spec"]
    target, tok = load_target(cfg)
    draft = load_draft(cfg, draft_name)
    eos = eos_ids(tok, cfg["eos_tokens"])
    items = data.test_set(cfg)
    path = S_(f"{draft_name}.jsonl")
    done = {(r["kind"], r["gamma"], r["rep"], r["prompt_id"]) for r in (load_jsonl(path) if exists(path) else [])}
    save_json(S_(f"{draft_name}_env.json"), dict(env=env_report(), gpu=gpu_snapshot(), eos=eos))
    combos = [(gm, rep, k, it) for gm in sp["gammas"] for rep in range(sp["reps"]) for k, it in enumerate(items)]
    pb = bar(combos, desc=f"speculative {draft_name}")
    ratios = []
    for gm, rep, k, it in pb:
        if ("spec", gm, rep, it["id"]) in done:
            continue
        ids = torch.tensor([data.prompt_ids(cfg, tok, it)], device=target.device)
        seed = 6304 * 1000 + rep * 997 + k
        order = ["target", "spec"] if (k + rep + gm) % 2 == 0 else ["spec", "target"]
        res = {}
        for kind in order:
            reset_peak()
            g = generator(seed, target.device)
            r = autoregressive(target, ids, sp["cap"], eos, g, sp["temperature"]) if kind == "target" else speculative(target, draft, ids, gm, sp["cap"], eos, g, sp["temperature"])
            res[kind] = _row(kind, draft_name, gm, rep, it, r, peak()["peak_allocated"])
            res[kind]["order"] = order.index(kind)
        res["spec"]["speedup_vs_adjacent_target"] = res["target"]["total_ms"] / res["spec"]["total_ms"]
        append_jsonl(path, res["target"])
        append_jsonl(path, res["spec"])
        ratios.append(res["spec"]["speedup_vs_adjacent_target"])
        pb.set_postfix(fmt(g=gm, acc=res["spec"]["accepted"] / max(res["spec"]["proposed"], 1), speedup=float(np.mean(ratios))))
    fixed(cfg, target, draft, tok, draft_name)
    costs(cfg, target, draft, tok, draft_name)


def fixed(cfg, target, draft, tok, draft_name):
    sp = cfg["spec"]
    path = S_(f"{draft_name}_fixed64.jsonl")
    if exists(path):
        return
    items = [it for it in data.test_set(cfg) if data.workload(it) == "math"][: sp["fixed_n"]]
    for gm in sp["gammas"]:
        for k, it in enumerate(bar(items, desc=f"fixed-64 {draft_name} g={gm}")):
            ids = torch.tensor([data.prompt_ids(cfg, tok, it)], device=target.device)
            for kind in ["target", "spec"]:
                g = generator(42 + k, target.device)
                r = autoregressive(target, ids, sp["cap"], [], g) if kind == "target" else speculative(target, draft, ids, gm, sp["cap"], [], g)
                append_jsonl(path, _row(kind, draft_name, gm, 0, it, r, 0) | dict(diagnostic="fixed 64 tokens, EOS ignored for timing only"))


@torch.no_grad()
def costs(cfg, target, draft, tok, draft_name):
    sp = cfg["spec"]
    path = S_(f"{draft_name}_costs.json")
    if exists(path):
        return
    out = dict(lengths={}, warmup=sp["cost_warmup"], reps=sp["cost_reps"], unit="ms")
    dev = target.device
    for L in sp["cost_lengths"]:
        ids = torch.randint(0, len(tok), (1, L), generator=torch.Generator().manual_seed(L)).to(dev)
        row = {}
        for nm, m in [("target", target), ("draft", draft)]:
            cache = m(ids, use_cache=True, logits_to_keep=1).past_key_values

            def step(m=m, cache=cache, n=1):
                m(ids[:, :n], past_key_values=cache, use_cache=True)
                cache.crop(L)
            row[f"{nm}_step"] = summarize(bench(step, sp["cost_warmup"], sp["cost_reps"]))
            if nm == "target":
                for gm in sp["gammas"]:
                    row[f"target_verify_g{gm}"] = summarize(bench(lambda gm=gm: step(n=gm + 1), sp["cost_warmup"], sp["cost_reps"]))
        row["c"] = row["draft_step"]["median"] / row["target_step"]["median"]
        for gm in sp["gammas"]:
            row[f"v_g{gm}"] = row[f"target_verify_g{gm}"]["median"] / row["target_step"]["median"]
        out["lengths"][str(L)] = row
    save_json(path, out)


def unmerged(cfg, name):
    sp = cfg["spec"]
    path = S_(f"{name}_unmerged.jsonl")
    if exists(path):
        return
    method, seed = name.rsplit("_s", 1)
    target, tok = load_target(cfg)
    s = cfg["draft"]
    from ..common.models import load_lm
    wrapped = load_lm(s["name"], s["revision"], "float16")
    d = cfg["distill"]
    lora.inject(wrapped, d["lora_targets"], d["lora_r"], d["lora_alpha"], int(seed))
    lora.load(wrapped, load_torch(out_file("task3", "distill", name, "adapter.pt")))
    merged = load_draft(cfg, name)
    eos = eos_ids(tok, cfg["eos_tokens"])
    items = data.test_set(cfg)[: sp["unmerged_n"]]
    for k, it in enumerate(bar(items, desc=f"unmerged vs merged {name}")):
        ids = torch.tensor([data.prompt_ids(cfg, tok, it)], device=target.device)
        for kind, dm in [("merged", merged), ("unmerged", wrapped)]:
            r = speculative(target, dm, ids, max(sp["gammas"]), sp["cap"], eos, generator(77 + k, target.device))
            append_jsonl(path, _row(kind, name, max(sp["gammas"]), 0, it, r, 0))


def sampler_tests(cfg):
    if exists(S_("sampler_tests.json")):
        log("sampler tests already complete")
        return
    from .toy import run as toy_run
    t = cfg["toy"]
    out = dict(toy=toy_run(t["samples"], t["gamma"], t["length"], cfg["seed"], t["alpha"]))
    log(f"toy chi2: correct p={out['toy']['correct']['p_value']:.4f}, incorrect p={out['toy']['incorrect_residual_is_p']['p_value']:.2e}")
    target, tok = load_target(cfg)
    draft = load_draft(cfg, "original")
    eos = eos_ids(tok, cfg["eos_tokens"])
    items = data.test_set(cfg)[:4]
    rows = []
    for k, it in enumerate(items):
        ids = torch.tensor([data.prompt_ids(cfg, tok, it)], device=target.device)
        full = target(ids).logits[0, -1].float()
        tc = target(ids[:, :-1], use_cache=True).past_key_values
        split = target(ids[:, -1:], past_key_values=tc, use_cache=True).logits[0, -1].float()
        row = dict(prompt_id=it["id"], split_prefill_max_abs=(full - split).abs().max().item())
        row["cache"] = [cache_consistency(target, draft, ids, gm, 24, eos, generator(k * 10 + gm, target.device)) for gm in [1, 2, 4]]
        selfspec = speculative(target, target, ids, 4, 24, eos, generator(5, target.device))
        row["self_speculation_accept_rate"] = selfspec["accepted"] / max(selfspec["proposed"], 1)
        pr, order = torch.sort(torch.softmax(full, -1), descending=True)
        forced_eos = order[: int((pr.cumsum(0) < 0.9).sum()) + 1].tolist()
        forced = speculative(target, draft, ids, 4, 24, forced_eos, generator(6, target.device))
        row["eos_test"] = dict(eos_set_size=len(forced_eos), stop=forced["stop"], n_tokens=len(forced["tokens"]),
                               ends_with_eos=bool(forced["tokens"] and forced["tokens"][-1] in forced_eos),
                               no_token_after_eos=all(x not in forced_eos for x in forced["tokens"][:-1]))
        capr = speculative(target, draft, ids, 4, 7, [], generator(7, target.device))
        row["cap_test"] = dict(cap=7, n_tokens=len(capr["tokens"]), stop=capr["stop"])
        rows.append(row)
    out["real"] = rows
    it = items[0]
    ids = torch.tensor([data.prompt_ids(cfg, tok, it)], device=target.device)
    from ..common.paths import smoke
    n = 50 if smoke() else 400
    a = [tuple(autoregressive(target, ids, 2, [], generator(1000 + i, target.device))["tokens"]) for i in bar(range(n), desc="target-only 2-token samples")]
    b = [tuple(speculative(target, draft, ids, 2, 2, [], generator(5000 + i, target.device))["tokens"]) for i in bar(range(n), desc="speculative 2-token samples")]
    from collections import Counter
    from scipy.stats import chi2_contingency
    ca, cb = Counter(a), Counter(b)
    keys = [k for k, _ in (ca + cb).most_common(10)]
    table = [[ca.get(k, 0) for k in keys] + [n - sum(ca.get(k, 0) for k in keys)], [cb.get(k, 0) for k in keys] + [n - sum(cb.get(k, 0) for k in keys)]]
    table = [list(x) for x in zip(*[c for c in zip(*table) if sum(c) > 0])]
    chi = chi2_contingency(table) if len(table[0]) > 1 else None
    out["real_two_token_distribution"] = dict(n=n, top_sequences=[list(k) for k in keys], target_counts=table[0], spec_counts=table[1],
                                              p_value=float(chi.pvalue) if chi else None)
    save_json(S_("sampler_tests.json"), out)
