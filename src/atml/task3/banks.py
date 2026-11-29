import random

import torch
import torch.nn.functional as F

from ..common.io import append_jsonl, exists, load_jsonl, save_jsonl
from ..common.models import eos_ids
from ..common.paths import data_file, out_file
from ..common.progress import bar, fmt
from ..common.seed import generator
from . import data
from .models import draft_names, load_draft, load_target
from .sampler import autoregressive, speculative

SUPPLIED = ["target", "original", "speculative"]


def bank_path(name):
    sup = data_file("task3", "banks", f"{name}.jsonl")
    return sup if exists(sup) else out_file("task3", "banks", f"{name}.jsonl")


COURSE_NAME = {"target": "teacher", "original": "original_draft", "speculative": "exact_spec_original_gamma4"}
SEED_OFFSET = {"target": 0, "original": 123, "speculative": 7}


def choose_positions(n, pid, which, bins):
    rng = random.Random(f"PA4-banks-v1:6304:{pid}:{which}")
    pos = []
    for lo, hi, k in bins:
        cand = list(range(lo, min(hi, n) + 1))
        pos.extend(sorted(rng.sample(cand, min(k, len(cand)))))
    return [t for t in pos if t <= 64], [t for t in pos if t > 64]


def import_course(cfg):
    from ..common import course
    items = {it["id"]: it for it in data.test_set(cfg)}
    rows = course.read(course.BANKS)
    back = {v: k for k, v in COURSE_NAME.items()}
    groups = {}
    for r in rows:
        groups.setdefault((r["bank"], r["prompt_id"]), []).append(r)
    out = {}
    for (bank, pid), rs in groups.items():
        rs = sorted(rs, key=lambda r: r["position"])
        longest = rs[-1]["response_prefix_token_ids"]
        assert all(longest[:len(r["response_prefix_token_ids"])] == r["response_prefix_token_ids"] for r in rs)
        pos = [r["position"] for r in rs]
        out.setdefault(back[bank], []).append(dict(bank=back[bank], prompt_id=pid, workload=data.workload(items[pid]), producer=bank,
                                                   seed=rs[0].get("source_generation_seed"), response_ids=longest, positions=[t for t in pos if t <= 64],
                                                   long_positions=[t for t in pos if t > 64], source_length=rs[0].get("source_length"), source="course"))
    for name, rows in out.items():
        save_jsonl(data_file("task3", "banks", f"{name}.jsonl"), rows)
    return {k: len(v) for k, v in out.items()}


def make(cfg, name, seed=None):
    path = out_file("task3", "banks", f"{name}.jsonl")
    if exists(data_file("task3", "banks", f"{name}.jsonl")):
        return
    seed = cfg["seed"] if seed is None else seed
    target, tok = load_target(cfg)
    eos = eos_ids(tok, cfg["eos_tokens"])
    prod = None if name == "target" else load_draft(cfg, "original" if name in ("original", "speculative") else name)
    done = {r["prompt_id"] for r in (load_jsonl(path) if exists(path) else [])}
    items = data.test_set(cfg)
    cap = cfg["banks"]["own_cap"]
    for k, it in enumerate(bar(items, desc=f"bank {name}")):
        if it["id"] in done:
            continue
        ids = torch.tensor([data.prompt_ids(cfg, tok, it)], device=target.device)
        g = generator(6304 + 10007 * k + SEED_OFFSET.get(name, 997), target.device)
        if name == "target":
            r = autoregressive(target, ids, cap, eos, g)
        elif name == "speculative":
            r = speculative(target, prod, ids, 4, cap, eos, g)
        else:
            r = autoregressive(prod, ids, cap, eos, g)
        short, long = choose_positions(len(r["tokens"]), it["id"], COURSE_NAME.get(name, name), cfg["banks"]["bins"])
        append_jsonl(path, dict(bank=name, prompt_id=it["id"], workload=data.workload(it), producer=name, seed=seed, response_ids=r["tokens"],
                                positions=short, long_positions=long, stop=r["stop"], source="generated"))


@torch.no_grad()
def dists(model, ids, pos):
    h = model.model(input_ids=ids).last_hidden_state[0, pos]
    return F.log_softmax(model.lm_head(h).float(), -1)


def metrics(lp, lq):
    p, q = lp.exp(), lq.exp()
    tv = 0.5 * (p - q).abs().sum(-1)
    return dict(fwd_kl=(p * (lp - lq)).sum(-1), rev_kl=(q * (lq - lp)).sum(-1), tv=tv, accept=1 - tv,
                greedy_agree=(lp.argmax(-1) == lq.argmax(-1)).float(), target_top=lp.argmax(-1), draft_top=lq.argmax(-1))


def evaluate(cfg, name):
    out = out_file("task3", "bank_metrics", f"{name}.jsonl")
    done = {(r["prompt_id"], r["draft"]) for r in (load_jsonl(out) if exists(out) else [])}
    rows = load_jsonl(bank_path(name))
    items = {it["id"]: it for it in data.test_set(cfg)}
    target, tok = load_target(cfg)
    drafts = {d: load_draft(cfg, d) for d in draft_names(cfg)}
    pb = bar(rows, desc=f"bank metrics {name}")
    for r in pb:
        pid = data.prompt_ids(cfg, tok, items[r["prompt_id"]])
        allpos = [(t, "short") for t in r["positions"]] + [(t, "long") for t in r["long_positions"]]
        if not allpos:
            continue
        ids = torch.tensor([pid + r["response_ids"]], device=target.device)
        pos = torch.tensor([len(pid) - 2 + t for t in [a for a, _ in allpos]], device=target.device)
        lp = dists(target, ids, pos)
        resp = r["response_ids"]
        tgt_tok = [resp[t - 1] if t - 1 < len(resp) else None for t, _ in allpos]
        for dname, dm in drafts.items():
            if (r["prompt_id"], dname) in done:
                continue
            m = metrics(lp, dists(dm, ids, pos))
            append_jsonl(out, dict(bank=name, prompt_id=r["prompt_id"], workload=r["workload"], draft=dname, positions=[a for a, _ in allpos],
                                   span=[b for _, b in allpos], bank_token=tgt_tok, target_logp_bank_token=[lp[j, x].item() if x is not None else None for j, x in enumerate(tgt_tok)],
                                   **{k: v.tolist() for k, v in m.items()}))
        pb.set_postfix(fmt(prompt=r["prompt_id"]))


def bank_names(cfg):
    return SUPPLIED + [n for n in draft_names(cfg) if n != "original"]
