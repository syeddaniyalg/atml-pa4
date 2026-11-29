import math
import re
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..common.env import env_report
from ..common.io import append_jsonl, exists, load_jsonl, save_json, save_jsonl
from ..common.models import eos_ids, load_lm, load_tokenizer, model_meta
from ..common.paths import data_file, out_file
from ..common.progress import bar, fmt, log
from ..common.smoke import corpus
from ..common.timing import Timer, bench, free, peak, reset_peak, summarize, sync
from . import kv

METHODS = ["fp16", "sink_recent", "qa_evict", "int4_token", "int4_channel_k", "hybrid"]
CODE = re.compile(r"\d{5}")


def C_(*p):
    return out_file("task2", "part_c", *p)


def records(cfg):
    return load_jsonl(data_file(cfg["part_c"]["data"]))


MARK = "QUESTION_BEGIN"


def build_course(cfg):
    from ..common import course
    rows = []
    for r in course.read("data/kv_retrieval/kv_retrieval_cases.jsonl.gz"):
        t = r["user_text"]
        rows.append(dict(id=r["id"], length=r["target_tokens"], position=r["position"], distractors=r["distractors"], case=int(r["id"].split("-")[-1]),
                         user_text=t, question_char=t.index(MARK), answer=r["code"], evidence=[[r["evidence_char_start"], r["evidence_char_end"]]]))
    save_jsonl(data_file(cfg["part_c"]["data"]), rows)


def build_smoke(cfg):
    r = np.random.default_rng(0)
    lines = corpus(4000, seed=5)
    rows = []
    for length in [2048, 4096]:
        n_lines = 14 if length == 2048 else 24
        for pos in ["start", "middle", "end"]:
            for dis in [0, 2, 8]:
                code = f"{r.integers(10000, 99999)}"
                filler = [lines[int(i)] for i in r.integers(0, len(lines), n_lines)]
                for j in range(min(dis, 3)):
                    filler[int(r.integers(0, n_lines))] = f"An unrelated record lists code {r.integers(10000, 99999)} for another item."
                ev = f"IMPORTANT RECORD: access code is {code}."
                filler.insert({"start": 0, "middle": n_lines // 2, "end": n_lines}[pos], ev)
                ctx = "\n".join(filler) + "\n"
                text = ctx + MARK + "\nWhat is the access code? Reply with only five digits."
                s0 = text.index(ev)
                rows.append(dict(id=f"smoke-{length}-{pos}-{dis}", length=length, position=pos, distractors=dis, case=0, user_text=text,
                                 question_char=len(ctx), answer=code, evidence=[[s0, s0 + len(ev)]]))
    save_jsonl(data_file(cfg["part_c"]["data"]), rows)


def prompt(tok, rec):
    text = tok.apply_chat_template([{"role": "user", "content": rec["user_text"]}], tokenize=False, add_generation_prompt=True)
    c0 = text.index(rec["user_text"])
    c1 = c0 + rec["question_char"]
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    L = next(i for i, (s, e) in enumerate(offs) if s >= c1)
    ev = set()
    for a, b in rec.get("evidence", []):
        for i, (s, e) in enumerate(offs[:L]):
            if s < c0 + b and e > c0 + a:
                ev.add(i)
    return ids[:L], ids[L:], sorted(ev), text


def fwd(model, ids, cache, pos0):
    n = ids.shape[1]
    phys = cache.get_seq_length()
    dev = ids.device
    return model(input_ids=ids, past_key_values=cache, use_cache=True, position_ids=torch.arange(pos0, pos0 + n, device=dev)[None],
                 cache_position=torch.arange(phys, phys + n, device=dev))


@torch.no_grad()
def prefill(model, ctx_ids):
    with Timer() as t:
        out = model(input_ids=ctx_ids, use_cache=True, logits_to_keep=1)
    return out.past_key_values, t.ms


@torch.no_grad()
def qa_scores(model, cache, suffix, pos0):
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
    scores, hooks = {}, []

    def make(i):
        def hook(mod, args, kwargs):
            h = kwargs["hidden_states"]
            cos, sin = kwargs["position_embeddings"]
            c = kwargs.get("past_key_values", kwargs.get("past_key_value"))
            B, n, _ = h.shape
            hd = mod.head_dim
            q = mod.q_proj(h).view(B, n, -1, hd).transpose(1, 2)
            k = mod.k_proj(h).view(B, n, -1, hd).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            kc = kv.layer_kv(c, i)[0]
            Lc, Hkv = kc.shape[2], kc.shape[1]
            rep = q.shape[1] // Hkv
            K = torch.cat([kc, k], 2).float().repeat_interleave(rep, dim=1)
            s = (q.float() @ K.transpose(-1, -2)) / math.sqrt(hd)
            allowed = torch.cat([torch.ones(n, Lc, dtype=torch.bool, device=h.device), torch.tril(torch.ones(n, n, dtype=torch.bool, device=h.device))], 1)
            p = torch.softmax(s.masked_fill(~allowed, float("-inf")), -1)
            scores[i] = p[..., :Lc].sum(2).view(B, Hkv, rep, Lc).sum(2)[0]
        return hook

    for i, layer in enumerate(model.model.layers):
        hooks.append(layer.self_attn.register_forward_pre_hook(make(i), with_kwargs=True))
    try:
        fwd(model, suffix, kv.clone(cache), pos0)
    finally:
        for h in hooks:
            h.remove()
    return torch.stack([scores[i] for i in range(len(scores))])


def select(scores, P, sink, recent):
    L = scores.shape[-1]
    s = scores.clone()
    s[..., :sink] = float("inf")
    s[..., max(sink, L - recent):] = float("inf")
    idx = torch.topk(s, min(P, L), dim=-1).indices
    return [torch.sort(idx[i], dim=-1).values for i in range(scores.shape[0])]


def compress(method, full, L, scores, c, mcfg):
    cache = kv.clone(full)
    g, sink, recent, ib = c["group"], c["sink"], c["recent"], c["index_bytes"]
    budget = kv.m_bits(L, c["bits"], mcfg, g)
    info = dict(budget_bytes=budget, fp16_bytes=kv.m16(L, mcfg))
    tail, kept = None, None
    if method == "fp16":
        info.update(bytes=kv.m16(L, mcfg), positions=L)
    elif method == "sink_recent":
        P = kv.max_evict_positions(L, budget, mcfg, ib, False)
        idx = torch.cat([torch.arange(min(sink, P)), torch.arange(L - (P - min(sink, P)), L)]).to(scores.device)
        kv.gather_positions(cache, idx)
        kept = [idx[None].expand(scores.shape[1], -1) for _ in range(scores.shape[0])]
        info.update(bytes=kv.evict_bytes(P, mcfg, ib, False), positions=P, retention="shared across layers and heads (rule-defined, no stored indices)")
    elif method == "qa_evict":
        P = kv.max_evict_positions(L, budget, mcfg, ib, True)
        kept = select(scores, P, sink, recent)
        kv.gather_positions(cache, kept)
        info.update(bytes=kv.evict_bytes(P, mcfg, ib, True), positions=P, retention="independent per layer and KV head (int16 indices stored)")
    elif method in ("int4_token", "int4_channel_k"):
        tail = kv.QuantTail("channel_k" if method == "int4_channel_k" else "token", c["bits"], g)
        packed = tail.step(cache, L)
        resid = 2 * 2 * np.prod(kv.channels(mcfg)) * (L % g)
        info.update(bytes=kv.m_bits(L, c["bits"], mcfg, g), packed_actual=packed + int(resid), positions=L)
    elif method == "hybrid":
        E, b, Fp, Q = kv.max_hybrid_extra(L, budget, mcfg, sink + recent, c["hybrid_bits"], g, ib)
        kept = select(scores, min(L, sink + recent + E), sink, recent)
        packed = kv.hybrid_apply(cache, kept, L, c["hybrid_bits"], g)
        nl, H, d = kv.channels(mcfg)
        info.update(bytes=b, packed_actual=packed + nl * H * Fp * (2 * 2 * d + ib), positions=L, fp16_positions=Fp, int2_positions=Q,
                    extra_selected=E, allocation=f"FP16: {sink} sink + {recent} recent + {E} question-aware + residual; INT{c['hybrid_bits']} channel-K/token-V for {Q}")
    info["fraction_fp16_bytes"] = info["bytes"] / info["fp16_bytes"]
    info["within_budget"] = info["bytes"] <= budget or method == "fp16"
    return cache, info, tail, kept


@torch.no_grad()
def generate(model, cache, suffix, pos0, max_new, eos, tail):
    with Timer() as t_suf:
        out = fwd(model, suffix, cache, pos0)
    if tail:
        tail.step(cache)
    first = out.logits[0, -1].float()
    nxt = int(first.argmax())
    toks, pos = [], pos0 + suffix.shape[1]
    sync()
    t0 = time.perf_counter()
    steps = 0
    for _ in range(max_new):
        toks.append(nxt)
        if nxt in eos:
            break
        out = fwd(model, torch.tensor([[nxt]], device=suffix.device), cache, pos)
        pos += 1
        steps += 1
        if tail:
            tail.step(cache)
        nxt = int(out.logits[0, -1].argmax())
    sync()
    dec = (time.perf_counter() - t0) * 1000
    return toks, first, t_suf.ms, dec / max(steps, 1), steps


@torch.no_grad()
def teacher_forced(model, cache, suffix, ans, pos0):
    ids = torch.cat([suffix, ans], 1)
    out = fwd(model, ids, cache, pos0)
    n = suffix.shape[1]
    lg = out.logits[0, n - 1:n - 1 + ans.shape[1]].float()
    return F.log_softmax(lg, -1)


def kl(lp_ref, lp):
    return float((lp_ref.exp() * (lp_ref - lp)).sum(-1).mean().item())


def evidence_retained(kept, ev):
    if kept is None or not ev:
        return None, None
    ev_t = torch.tensor(ev, device=kept[0].device)
    fr = [torch.isin(ev_t, k[h]).float().mean().item() for k in kept for h in range(k.shape[0])]
    union = torch.zeros(len(ev), dtype=torch.bool, device=ev_t.device)
    for k in kept:
        for h in range(k.shape[0]):
            union |= torch.isin(ev_t, k[h])
    return float(np.mean(fr)), float(union.float().mean().item())


def evaluate(cfg, shard, nshards):
    c = cfg["part_c"]
    tok = load_tokenizer(c["model"], c["revision"])
    model = load_lm(c["model"], c["revision"], "float16", attn="sdpa")
    mcfg = model.config
    eos = eos_ids(tok, ["<|im_end|>", "<|endoftext|>"])
    path = C_(f"results_shard{shard}.jsonl")
    done = {r["id"] for r in (load_jsonl(path) if exists(path) else [])}
    recs = [r for i, r in enumerate(records(cfg)) if i % nshards == shard and r["id"] not in done]
    save_json(C_(f"env_shard{shard}.json"), dict(env=env_report(), model=model_meta(model, tok), eos=eos))
    dev = next(model.parameters()).device
    pb = bar(recs, desc=f"KV eval shard {shard}")
    acc = {m: [] for m in METHODS}
    for rec in pb:
        ctx, suf, ev, _ = prompt(tok, rec)
        L = len(ctx)
        ctx_t = torch.tensor([ctx], device=dev)
        suf_t = torch.tensor([suf], device=dev)
        ans_t = torch.tensor([tok(rec["answer"], add_special_tokens=False).input_ids], device=dev)
        reset_peak()
        full, t_pre = prefill(model, ctx_t)
        pre_mem = peak()["peak_allocated"]
        before = [tuple(t.clone() for t in kv.layer_kv(full, i)) for i in range(kv.n_layers(full))]
        with Timer() as t_sc:
            scores = qa_scores(model, full, suf_t, L)
        row = dict(id=rec["id"], length=rec["length"], position=rec["position"], distractors=rec["distractors"], case=rec.get("case"),
                   ctx_tokens=L, suffix_tokens=len(suf), evidence_tokens=len(ev), answer=rec["answer"], prefill_ms=t_pre, prefill_peak=pre_mem,
                   scoring_ms=t_sc.ms, methods={})
        ref_first, ref_tf = None, None
        for m in METHODS:
            reset_peak()
            with Timer() as t_c:
                cache, info, tail, kept = compress(m, full, L, scores, c, mcfg)
            cache_tf = kv.clone(cache)
            ek, evv = kv.recon_error(before, cache) if m in ("int4_token", "int4_channel_k", "hybrid") else (None, None)
            toks, first, t_suf, t_dec, steps = generate(model, cache, suf_t, L, c["max_new_tokens"], eos, tail)
            lp_tf = teacher_forced(model, cache_tf, suf_t, ans_t, L)
            text = tok.decode(toks, skip_special_tokens=True)
            mt = CODE.search(text)
            pred = mt.group(0) if mt else None
            lp_first = F.log_softmax(first, -1)
            if m == "fp16":
                ref_first, ref_tf = lp_first, lp_tf
            evr, evu = evidence_retained(kept, ev)
            extra_tokens = len(suf) + steps
            nl, H, d = kv.channels(mcfg)
            res = dict(pred=pred, text=text, correct=int(pred == rec["answer"]), answer_nll=float(-lp_tf.gather(-1, ans_t[0][:, None]).mean().item()),
                       kl_post_prefill=kl(ref_first[None], lp_first[None]), kl_teacher_forced=kl(ref_tf, lp_tf),
                       first_token_agrees=int(lp_first.argmax() == ref_first.argmax()), evidence_retained=evr, evidence_retained_any_head=evu,
                       recon_k=float(np.mean(ek)) if ek else None, recon_v=float(np.mean(evv)) if evv else None,
                       recon_k_layers=ek, recon_v_layers=evv, compress_ms=t_c.ms, suffix_ms=t_suf, decode_ms_per_token=t_dec,
                       decode_steps=steps, peak_allocated=peak()["peak_allocated"], decode_component_bytes=extra_tokens * 4 * nl * H * d,
                       **{k: v for k, v in info.items() if k not in ("allocation", "retention")})
            res["total_live_bytes"] = res["bytes"] + res["decode_component_bytes"]
            if m in ("sink_recent", "qa_evict", "hybrid"):
                res["note"] = info.get("retention", info.get("allocation"))
            row["methods"][m] = res
            acc[m].append(res["correct"])
            if kept is not None and rec.get("case", 0) == 0:
                row.setdefault("kept", {})[m] = {str(i): kept[i].cpu().tolist() for i in sorted({0, len(kept) // 2, len(kept) - 1})}
            del cache, cache_tf
        row["evidence_positions"] = ev
        append_jsonl(path, row)
        del full, before
        free()
        pb.set_postfix(fmt(**{m[:9]: float(np.mean(v)) for m, v in acc.items()}))


@torch.no_grad()
def validate(cfg, n=4):
    c = cfg["part_c"]
    tok = load_tokenizer(c["model"], c["revision"])
    model = load_lm(c["model"], c["revision"], "float16", attn="sdpa")
    eos = eos_ids(tok, ["<|im_end|>", "<|endoftext|>"])
    dev = next(model.parameters()).device
    rows = []
    for rec in bar(records(cfg)[:n], desc="C1 cache validation"):
        ctx, suf, ev, _ = prompt(tok, rec)
        L = len(ctx)
        allids = torch.tensor([ctx + suf], device=dev)
        direct = model(allids, logits_to_keep=len(suf) + 1).logits[0].float()
        full, _ = prefill(model, torch.tensor([ctx], device=dev))
        c1 = kv.clone(full)
        split = fwd(model, torch.tensor([suf], device=dev), c1, L).logits[0].float()
        c2 = kv.clone(full)
        idx = [torch.arange(L, device=dev)[None].expand(model.config.num_key_value_heads, -1) for _ in range(model.config.num_hidden_layers)]
        kv.gather_positions(c2, idx)
        edited = fwd(model, torch.tensor([suf], device=dev), c2, L).logits[0].float()
        g1 = generate(model, kv.clone(full), torch.tensor([suf], device=dev), L, c["max_new_tokens"], eos, None)[0]
        c3 = kv.clone(full)
        kv.gather_positions(c3, idx)
        g2 = generate(model, c3, torch.tensor([suf], device=dev), L, c["max_new_tokens"], eos, None)[0]
        plain = model.generate(torch.tensor([ctx + suf], device=dev), max_new_tokens=c["max_new_tokens"], do_sample=False,
                               eos_token_id=eos, pad_token_id=tok.pad_token_id)[0, L + len(suf):].tolist()
        rows.append(dict(id=rec["id"], ctx_tokens=L, direct_vs_split_max_abs=(direct[1:] - split).abs().max().item() if direct.shape[0] > 1 else None,
                         direct_vs_split_last_max_abs=(direct[-1] - split[-1]).abs().max().item(),
                         full_retention_edit_max_abs=(edited - split).abs().max().item(), generation_equal_split_vs_edit=g1 == g2,
                         generation_equal_hf_generate=g1[:len(plain)] == plain[:len(g1)], all_finite=bool(torch.isfinite(split).all() and torch.isfinite(edited).all()),
                         generated=tok.decode(g1)))
    save_json(C_("validate.json"), dict(rows=rows, note="direct = single forward over context+suffix; split = context prefill then suffix with explicit position_ids/cache_position; edit = 100% retention through the gather path"))


def encode_layers(kvs, layout, bits, g):
    res = []
    for k, v in kvs:
        Lq = (k.shape[2] // g) * g
        _, qk, sk, mk = kv.fq_channelwise(k[:, :, :Lq], bits, g) if layout == "channel_k" else kv.fq_tokenwise(k[:, :, :Lq], bits, g)
        _, qv, sv, mv = kv.fq_tokenwise(v[:, :, :Lq], bits, g)
        res.append((kv.pack(qk.to(torch.uint8).reshape(-1), bits), sk.half(), mk.half(), kv.pack(qv.to(torch.uint8).reshape(-1), bits), sv.half(), mv.half()))
    return res


def decode_layers(enc, layout, bits, g, shape):
    from ..task1.quant import unpack
    B, H, Lq, d = shape
    res = []
    for pk, sk, mk, pv, sv, mv in enc:
        k = unpack(pk, bits, sk.numel() * g).float().view(*sk.shape[:-1], g) * sk.float() + mk.float()
        v = unpack(pv, bits, sv.numel() * g).float().view(*sv.shape[:-1], g) * sv.float() + mv.float()
        k = k.transpose(-1, -2).reshape(B, H, Lq, d) if layout == "channel_k" else k.reshape(B, H, Lq, d)
        res.append((k.half(), v.reshape(B, H, Lq, d).half()))
    return res


def enc_bytes(enc):
    return sum(t.numel() * t.element_size() for r in enc for t in r)


@torch.no_grad()
def bench_pack(cfg):
    c = cfg["part_c"]
    tok = load_tokenizer(c["model"], c["revision"])
    model = load_lm(c["model"], c["revision"], "float16", attn="sdpa")
    nl, H, d = kv.channels(model.config)
    g, bits, w, r = c["group"], c["bits"], c["bench_warmup"], c["bench_reps"]
    dev = next(model.parameters()).device
    out = []
    for B in c["bench_batches"]:
        for L in c["bench_lengths"]:
            gen = torch.Generator(device=dev).manual_seed(L + B)
            kvs = [tuple(torch.randn(B, H, L, d, device=dev, generator=gen, dtype=torch.float16) for _ in range(2)) for _ in range(nl)]
            Lq = (L // g) * g
            resid = B * nl * H * d * 2 * 2 * (L - Lq)
            row = dict(batch=B, L=L, warmup=w, reps=r, unit="ms", fp16_bytes=B * kv.m16(L, model.config))
            for layout in ["channel_k", "token"]:
                enc = encode_layers(kvs, layout, bits, g)
                row[layout] = dict(encode=summarize(bench(lambda: encode_layers(kvs, layout, bits, g), w, r)),
                                   decode=summarize(bench(lambda: decode_layers(enc, layout, bits, g, (B, H, Lq, d)), w, r)),
                                   serialized_bytes=enc_bytes(enc) + resid, formula_bytes=B * kv.m_bits(L, bits, model.config, g))
            enc = encode_layers(kvs, "channel_k", bits, g)
            cache = kv.from_tensors([(k.clone(), v.clone()) for k, v in kvs])
            tokb = torch.randint(0, len(tok), (B, 1), device=dev)

            def step_fp16():
                fwd(model, tokb, cache, L)
                cache.crop(L)

            def step_unpack():
                dq = decode_layers(enc, "channel_k", bits, g, (B, H, Lq, d))
                cc = kv.from_tensors([(torch.cat([a, k[:, :, Lq:]], 2), torch.cat([b_, v[:, :, Lq:]], 2)) for (a, b_), (k, v) in zip(dq, kvs)])
                fwd(model, tokb, cc, L)

            reset_peak()
            row["decode_step_fp16"] = summarize(bench(step_fp16, w, r))
            row["decode_step_fp16_peak"] = peak()["peak_allocated"]
            reset_peak()
            row["decode_step_unpack"] = summarize(bench(step_unpack, w, r))
            row["decode_step_unpack_peak"] = peak()["peak_allocated"]
            out.append(row)
            log(f"bench B={B} L={L}: fp16 step {row['decode_step_fp16']['median']:.2f} ms, unpack step {row['decode_step_unpack']['median']:.2f} ms")
            free()
    save_json(C_("bench_pack.json"), dict(rows=out, env=env_report(), layout="channel-wise K / token-wise V INT4 (token-wise K also timed for encode/decode)",
                                          note="decode-step with unpack dequantizes every layer to FP16 before ordinary SDPA"))
