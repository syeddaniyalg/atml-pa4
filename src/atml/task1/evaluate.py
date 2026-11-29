import math
import re

import numpy as np
import torch

from ..common.lm import pad_batch, token_logprobs
from ..common.progress import bar, fmt


@torch.no_grad()
def ppl(model, wins, pad_id, batch, chunk, desc):
    dev = next(model.parameters()).device
    rows, nll, cnt = [], 0.0, 0
    pb = bar(range(0, len(wins), batch), desc=desc)
    for s in pb:
        group = wins[s:s + batch]
        ids, mask = pad_batch(group, pad_id, dev)
        lp = token_logprobs(model, ids, mask, chunk)
        for j, w in enumerate(group):
            v = -lp[j, 1:len(w)].double().sum().item()
            rows.append(dict(window=s + j, n_tokens=len(w) - 1, nll_sum=v))
            nll += v
            cnt += len(w) - 1
        pb.set_postfix(fmt(ppl=math.exp(nll / cnt), tokens=cnt))
    return rows, dict(n_tokens=cnt, n_windows=len(wins), mean_nll=nll / cnt, ppl=math.exp(nll / cnt), finite=bool(np.isfinite(nll)))


@torch.no_grad()
def mean_nll(model, ids, batch, chunk, desc=None):
    dev = next(model.parameters()).device
    tot, cnt = 0.0, 0
    it = range(0, ids.shape[0], batch)
    pb = bar(it, desc=desc) if desc else it
    for s in pb:
        x = ids[s:s + batch].to(dev)
        lp = token_logprobs(model, x, None, chunk)
        tot += -lp[:, 1:].double().sum().item()
        cnt += lp[:, 1:].numel()
        if desc:
            pb.set_postfix(fmt(nll=tot / cnt))
    return tot / cnt


def _pre(text):
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    return text.replace("  ", " ")


def hellaswag_requests(tok, docs):
    reqs = []
    for di, d in enumerate(docs):
        ctx = _pre(d["activity_label"] + ": " + d["ctx_a"] + " " + d["ctx_b"].capitalize())
        choices = [_pre(e) for e in d["endings"]]
        for ci, ch in enumerate(choices):
            context, cont = ctx, " " + ch
            n = len(context) - len(context.rstrip())
            if n:
                cont = context[-n:] + cont
                context = context[:-n]
            whole = tok(context + cont, add_special_tokens=False).input_ids
            cenc = tok(context, add_special_tokens=False).input_ids
            reqs.append(dict(doc=di, choice=ci, ids=whole, n_ctx=len(cenc), chars=len(ch), text=ch))
    return reqs, [ctx for ctx in (_pre(d["activity_label"] + ": " + d["ctx_a"] + " " + d["ctx_b"].capitalize()) for d in docs)]


@torch.no_grad()
def hellaswag(model, tok, docs, batch, chunk, desc):
    dev = next(model.parameters()).device
    reqs, ctxs = hellaswag_requests(tok, docs)
    order = sorted(range(len(reqs)), key=lambda i: -len(reqs[i]["ids"]))
    ll = np.zeros(len(reqs))
    ntok = np.zeros(len(reqs), dtype=int)
    pb = bar(range(0, len(order), batch), desc=desc)
    done_docs = set()
    for s in pb:
        idx = order[s:s + batch]
        ids, mask = pad_batch([reqs[i]["ids"] for i in idx], tok.pad_token_id, dev)
        lp = token_logprobs(model, ids, mask, chunk)
        for j, i in enumerate(idx):
            r = reqs[i]
            ll[i] = lp[j, r["n_ctx"]:len(r["ids"])].double().sum().item()
            ntok[i] = len(r["ids"]) - r["n_ctx"]
            done_docs.add(r["doc"])
        pb.set_postfix(fmt(requests=s + len(idx), docs_touched=len(done_docs)))
    rows, acc, accn = [], 0, 0
    for di, d in enumerate(docs):
        l = ll[4 * di:4 * di + 4]
        c = np.array([reqs[4 * di + k]["chars"] for k in range(4)], dtype=float)
        pred, predn = int(np.argmax(l)), int(np.argmax(l / c))
        rows.append(dict(id=d["id"], gold=int(d["label"]), ll=l.tolist(), chars=c.tolist(), n_tokens=ntok[4 * di:4 * di + 4].tolist(),
                         pred=pred, pred_norm=predn, correct=int(pred == d["label"]), correct_norm=int(predn == d["label"])))
        acc += rows[-1]["correct"]
        accn += rows[-1]["correct_norm"]
    n = len(docs)
    return rows, dict(n=n, acc=acc / n, acc_norm=accn / n, prompt="lm-eval hellaswag: '{activity_label}: {ctx_a} {ctx_b.capitalize()}' + ' ' + ending; acc_norm = ll / len(ending chars)")


@torch.no_grad()
def continuations(model, tok, wins, n, prompt_tokens, new_tokens):
    dev = next(model.parameters()).device
    out = []
    for w in wins[:n]:
        ids = torch.tensor([w[:prompt_tokens]], device=dev)
        gen = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        out.append(dict(prompt=tok.decode(w[:prompt_tokens]), continuation=tok.decode(gen[0, prompt_tokens:])))
    return out
