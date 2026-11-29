import time

import numpy as np
import torch
import torch.nn.functional as F

from ..common.env import env_report
from ..common.io import append_jsonl, exists, load_json, load_jsonl, load_torch, save_json, save_torch
from ..common.models import eos_ids, load_lm, load_tokenizer, unique_params
from ..common.paths import out_file
from ..common.progress import bar, fmt, log
from ..common.timing import Timer, peak, reset_peak
from . import data, lora

CATS = ("math", "short")


def D_(*p):
    return out_file("task3", "distill", *p)


def pool(cfg):
    return dict(math=data.math_train(cfg), short=data.short_train(cfg))


def caps(cfg):
    d = cfg["distill"]
    return dict(math=d["cap_math"], short=d["cap_short"])


def quotas(cfg):
    d = cfg["distill"]
    return dict(math=d["quota_math"], short=d["quota_short"])


class Schedule:
    def __init__(self, items, seed):
        r = np.random.default_rng(seed)
        self.perm = {c: r.permutation(len(items[c])).tolist() for c in CATS}
        self.ptr = {c: 0 for c in CATS}

    def next(self, used, quota):
        open_ = [c for c in CATS if used[c] < quota[c]]
        if not open_:
            return None
        c = min(open_, key=lambda c: (used[c] / quota[c], CATS.index(c)))
        i = self.perm[c][self.ptr[c] % len(self.perm[c])]
        self.ptr[c] += 1
        return c, i

    def state(self):
        return dict(ptr=self.ptr)

    def load(self, st):
        self.ptr = st["ptr"]


def _strip(ids, eos, cap):
    out = []
    for t in ids:
        out.append(int(t))
        if int(t) in eos:
            return out, "eos"
    return out, "cap" if len(out) >= cap else "eos"


@torch.no_grad()
def sample_batch(model, tok, prompts, cap, eos, seed):
    tok.padding_side = "left"
    T = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), T), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, p in enumerate(prompts):
        ids[i, T - len(p):] = torch.tensor(p)
        mask[i, T - len(p):] = 1
    dev = next(model.parameters()).device
    torch.manual_seed(seed)
    gen = model.generate(input_ids=ids.to(dev), attention_mask=mask.to(dev), do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                         max_new_tokens=cap, eos_token_id=eos, pad_token_id=tok.pad_token_id)
    return [_strip(g[T:].tolist(), eos, cap) for g in gen]


def teacher_pool(cfg, seed):
    path = D_(f"teacher_pool_s{seed}.jsonl")
    meta = D_(f"teacher_pool_s{seed}.json")
    if exists(meta):
        return
    t, items = cfg["target"], pool(cfg)
    tok = load_tokenizer(t["name"], t["revision"])
    model = load_lm(t["name"], t["revision"], "float16")
    eos = eos_ids(tok, cfg["eos_tokens"])
    done = {r["source_id"] for r in (load_jsonl(path) if exists(path) else [])}
    bs = cfg["distill"]["gen_batch"]
    t0 = time.time()
    for c in CATS:
        todo = [it for it in items[c] if it["id"] not in done]
        pb = bar(range(0, len(todo), bs), desc=f"teacher pool {c} s{seed}")
        for s in pb:
            group = todo[s:s + bs]
            rseed = seed * 1000003 + hash_id(group[0]["id"])
            outs = sample_batch(model, tok, [data.prompt_ids(cfg, tok, it) for it in group], caps(cfg)[c], eos, rseed)
            for it, (ids, stop) in zip(group, outs):
                append_jsonl(path, dict(source_id=it["id"], category=c, rollout_seed=rseed, response_ids=ids, termination=stop))
            pb.set_postfix(fmt(mean_len=float(np.mean([len(o[0]) for o in outs]))))
    save_json(meta, dict(seconds=time.time() - t0, n=len(load_jsonl(path)), env=env_report()))


def hash_id(s):
    return int.from_bytes(str(s).encode()[:6].ljust(6, b"\0"), "little") % 1000003


def _positions(n_prompt, start, end):
    return torch.arange(n_prompt - 1 + start, n_prompt - 1 + end)


def train(cfg, method, seed):
    d = cfg["distill"]
    od = D_(f"{method}_s{seed}", "x").parent
    if exists(od / "summary.json"):
        log(f"{method} s{seed} complete")
        return
    t, s = cfg["target"], cfg["draft"]
    tok = load_tokenizer(t["name"], t["revision"])
    teacher = load_lm(t["name"], t["revision"], "float16")
    student = load_lm(s["name"], s["revision"], "float16")
    lora.inject(student, d["lora_targets"], d["lora_r"], d["lora_alpha"], seed)
    lp = lora.params(student)
    for p in lp:
        p.requires_grad_(True)
    eos = eos_ids(tok, cfg["eos_tokens"])
    items = pool(cfg)
    sched = Schedule(items, seed)
    opt = torch.optim.AdamW(lp, lr=d["lr"], weight_decay=d["weight_decay"])
    scaler = torch.amp.GradScaler("cuda")
    st = dict(update=0, presentation=0, used=dict(math=0, short=0), queue=[], times=dict(rollout_ms=0.0, teacher_ms=0.0, train_ms=0.0), skipped=0)
    if exists(od / "state.pt"):
        ck = load_torch(od / "state.pt")
        lora.load(student, ck["lora"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        sched.load(ck["sched"])
        st = ck["st"]
        log(f"resumed {method} s{seed} at update {st['update']}")
    tp = {}
    if method == "off_policy":
        teacher_pool(cfg, seed)
        tp ={r["source_id"]: r for r in load_jsonl(D_(f"teacher_pool_s{seed}.jsonl"))}
    q = quotas(cfg)
    total = sum(q.values())
    save_json(od / "config.json", dict(method=method, seed=seed, distill=d, env=env_report(), student_params=sum(p.numel() for _, p in unique_params(student)),
                                       adapter_params=lora.count(student), lr_schedule="constant"))
    pb = bar(total=total, initial=sum(st["used"].values()), desc=f"{method} s{seed} teacher-scored tokens")
    reset_peak()
    while True:
        need = d["tokens_per_update"]
        segs, n_tok = [], 0
        while n_tok < need:
            if not st["queue"]:
                nx = sched.next(st["used"], q)
                if nx is None:
                    break
                c, i = nx
                it = items[c][i]
                pid = data.prompt_ids(cfg, tok, it)
                rseed = seed * 1000003 + st["presentation"]
                if method == "off_policy":
                    r = tp[it["id"]]
                    resp, stop, rseed = r["response_ids"], r["termination"], r["rollout_seed"]
                else:
                    student.eval()
                    with Timer() as tm:
                        resp, stop = sample_batch(student, tok, [pid], caps(cfg)[c], eos, rseed)[0]
                    st["times"]["rollout_ms"] += tm.ms
                rem = q[c] - st["used"][c]
                trunc = len(resp) > rem
                resp = resp[:rem]
                st["used"][c] += len(resp)
                pb.update(len(resp))
                append_jsonl(od / "presentations.jsonl", dict(index=st["presentation"], category=c, source_id=it["id"], rollout_seed=rseed,
                                                             response_ids=resp, termination=stop, scored_tokens=len(resp), quota_truncated=trunc,
                                                             producing_update=st["update"] if method == "on_policy" else "teacher"))
                st["presentation"] += 1
                if resp:
                    st["queue"].append(dict(prompt=pid, resp=resp, start=0))
                continue
            seg = st["queue"][0]
            take = min(need - n_tok, len(seg["resp"]) - seg["start"])
            segs.append(dict(prompt=seg["prompt"], resp=seg["resp"], start=seg["start"], end=seg["start"] + take))
            seg["start"] += take
            n_tok += take
            if seg["start"] >= len(seg["resp"]):
                st["queue"].pop(0)
        if n_tok == 0:
            break
        student.train()
        kl_sum = 0.0
        for sg in segs:
            ids = torch.tensor([sg["prompt"] + sg["resp"][:sg["end"]]], device=teacher.device)
            pos = _positions(len(sg["prompt"]), sg["start"], sg["end"]).to(ids.device)
            with Timer() as tm:
                with torch.no_grad():
                    h = teacher.model(input_ids=ids).last_hidden_state[0, pos]
                    lpt = F.log_softmax(teacher.lm_head(h).float(), -1)
            st["times"]["teacher_ms"] += tm.ms
            with Timer() as tm:
                with torch.autocast("cuda", dtype=torch.float16):
                    hs = student.model(input_ids=ids).last_hidden_state[0, pos]
                    logits = student.lm_head(hs)
                lq = F.log_softmax(logits.float(), -1)
                kl = (lpt.exp() * (lpt - lq)).sum()
                scaler.scale(kl / n_tok).backward()
            st["times"]["train_ms"] += tm.ms
            kl_sum += kl.item()
        with Timer() as tm:
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(lp, d["clip"])
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            skipped = scaler.get_scale() < before
            opt.zero_grad(set_to_none=True)
        st["times"]["train_ms"] += tm.ms
        st["skipped"] += int(skipped)
        st["update"] += 1
        row = dict(update=st["update"], kl_per_token=kl_sum / n_tok, tokens=n_tok, used_math=st["used"]["math"], used_short=st["used"]["short"],
                   lr=opt.param_groups[0]["lr"], grad_norm=float(gn), scale=scaler.get_scale(), skipped=bool(skipped), peak_allocated=peak()["peak_allocated"], **st["times"])
        append_jsonl(od / "log.jsonl", row)
        pb.set_postfix(fmt(kl=row["kl_per_token"], upd=st["update"], gn=float(gn)))
        if st["update"] % d["save_every"] == 0:
            save_torch(od / "state.pt", dict(lora=lora.state(student), opt=opt.state_dict(), scaler=scaler.state_dict(), sched=sched.state(), st=st))
    pb.close()
    save_torch(od / "adapter.pt", lora.state(student))
    pool_sec = load_json(D_(f"teacher_pool_s{seed}.json"))["seconds"] if method == "off_policy" else 0.0
    save_json(od / "summary.json", dict(method=method, seed=seed, updates=st["update"], skipped_updates=st["skipped"], used=st["used"], presentations=st["presentation"],
                                        teacher_pool_seconds=pool_sec, rollout_seconds=st["times"]["rollout_ms"] / 1000, teacher_scoring_seconds=st["times"]["teacher_ms"] / 1000,
                                        train_seconds=st["times"]["train_ms"] / 1000, peak_allocated=peak()["peak_allocated"], adapter_params=lora.count(student)))
    log(f"{method} s{seed}: {st['update']} updates, skipped {st['skipped']}")


def merge(cfg, method, seed):
    od = out_file("task3", "merged", f"{method}_s{seed}", "x").parent
    if exists(od / "merge.json"):
        return
    s = cfg["draft"]
    tok = load_tokenizer(s["name"], s["revision"])
    st = load_torch(D_(f"{method}_s{seed}", "adapter.pt"))
    with Timer() as tm:
        merged = lora.merge_into(load_lm(s["name"], s["revision"], "float16"), st)
    merged.save_pretrained(str(od), safe_serialization=True)
    tok.save_pretrained(str(od))
    wrapped = load_lm(s["name"], s["revision"], "float16")
    lora.inject(wrapped, cfg["distill"]["lora_targets"], cfg["distill"]["lora_r"], cfg["distill"]["lora_alpha"], seed)
    lora.load(wrapped, st)
    items = data.test_set(cfg)[:8]
    errs = []
    with torch.no_grad():
        for it in items:
            ids = torch.tensor([data.prompt_ids(cfg, tok, it)], device=merged.device)
            a, b = merged(ids).logits[0].float(), wrapped(ids).logits[0].float()
            errs.append(dict(max_abs=(a - b).abs().max().item(), kl=float((F.softmax(b, -1) * (F.log_softmax(b, -1) - F.log_softmax(a, -1))).sum(-1).mean())))
    save_json(od / "merge.json", dict(method=method, seed=seed, merge_seconds=tm.ms / 1000, logits_check=errs,
                                      max_abs=max(e["max_abs"] for e in errs), mean_kl=float(np.mean([e["kl"] for e in errs]))))
