import time

import torch

from ..common.timing import Clock, sync


def verify(p, q, drafts, gen, residual="positive"):
    B, g = drafts.shape
    px = p[:, :g].gather(-1, drafts[..., None]).squeeze(-1)
    qx = q.gather(-1, drafts[..., None]).squeeze(-1)
    a = torch.clamp(px / qx.clamp(min=1e-30), max=1.0)
    u = torch.rand(B, g, generator=gen, device=p.device)
    acc = (u < a).long()
    n_acc = torch.cumprod(acc, dim=1).sum(1)
    j = n_acc.clamp(max=g - 1)
    ar = torch.arange(B, device=p.device)
    pr, qr = p[ar, j], q[ar, j]
    res = torch.clamp(pr - qr, min=0.0) if residual == "positive" else pr.clone()
    z = res.sum(-1, keepdim=True)
    res = torch.where(z > 0, res / z.clamp(min=1e-30), pr)
    dist = torch.where((n_acc < g)[:, None], res, p[:, g])
    nxt = torch.multinomial(dist, 1, generator=gen).squeeze(-1)
    return n_acc, nxt


def probs(logits, temperature):
    return torch.softmax(logits.float() / temperature, dim=-1)


class Stats:
    def __init__(self):
        self.rounds = self.proposed = self.examined = self.accepted = self.target_passes = self.draft_passes = 0
        self.prefix = []

    def as_dict(self):
        return dict(rounds=self.rounds, proposed=self.proposed, examined=self.examined, accepted=self.accepted, target_passes=self.target_passes,
                    draft_passes=self.draft_passes, accepted_prefix=self.prefix)


def _finish(emitted, out, cap, eos):
    stop = None
    for t in emitted:
        if len(out) >= cap:
            stop = "cap"
            break
        out.append(t)
        if t in eos:
            stop = "eos"
            break
    if stop is None and len(out) >= cap:
        stop = "cap"
    return stop


@torch.no_grad()
def speculative(target, draft, prompt, gamma, cap, eos, gen, temperature=1.0, timed=True):
    dev = prompt.device
    clock = Clock()
    st = Stats()
    sync()
    t0 = time.perf_counter()
    with clock.time("prefill"):
        tc = target(prompt[:, :-1], use_cache=True, logits_to_keep=1).past_key_values
        dc = draft(prompt[:, :-1], use_cache=True, logits_to_keep=1).past_key_values
    last = int(prompt[0, -1])
    pend_t, pend_d, out, stop = [last], [last], [], None
    while stop is None:
        g = min(gamma, cap - len(out))
        with clock.time("draft"):
            x = torch.tensor([pend_d], device=dev)
            qs, ds = [], []
            for _ in range(g):
                qj = probs(draft(x, past_key_values=dc, use_cache=True).logits[0, -1], temperature)
                d = int(torch.multinomial(qj, 1, generator=gen))
                qs.append(qj)
                ds.append(d)
                x = torch.tensor([[d]], device=dev)
            st.draft_passes += g
        base_t = tc.get_seq_length()
        base_d = dc.get_seq_length() - len(pend_d) - (g - 1)
        with clock.time("verify"):
            lt = target(torch.tensor([pend_t + ds], device=dev), past_key_values=tc, use_cache=True).logits[0, -(g + 1):]
            st.target_passes += 1
        with clock.time("accept"):
            n_acc, nxt = verify(probs(lt, temperature)[None], torch.stack(qs)[None], torch.tensor([ds], device=dev), gen)
            n_acc, nxt = int(n_acc), int(nxt)
        with clock.time("cache"):
            tc.crop(base_t + len(pend_t) + n_acc)
            keep_d = min(n_acc, g - 1)
            dc.crop(base_d + len(pend_d) + keep_d)
            pend_t = [nxt]
            pend_d = ds[keep_d:n_acc] + [nxt]
        st.rounds += 1
        st.proposed += g
        st.accepted += n_acc
        st.examined += n_acc + (1 if n_acc < g else 0)
        st.prefix.append(n_acc)
        stop = _finish(ds[:n_acc] + [nxt], out, cap, eos)
    sync()
    total = (time.perf_counter() - t0) * 1000
    parts = dict(clock.parts)
    parts["host_overhead"] = total - sum(parts.values())
    return dict(tokens=out, stop=stop, total_ms=total, parts=parts, **st.as_dict())


@torch.no_grad()
def autoregressive(target, prompt, cap, eos, gen, temperature=1.0):
    dev = prompt.device
    clock = Clock()
    sync()
    t0 = time.perf_counter()
    with clock.time("prefill"):
        tc = target(prompt[:, :-1], use_cache=True, logits_to_keep=1).past_key_values
    nxt, out, stop = int(prompt[0, -1]), [], None
    with clock.time("decode"):
        while stop is None:
            p = probs(target(torch.tensor([[nxt]], device=dev), past_key_values=tc, use_cache=True).logits[0, -1], temperature)
            nxt = int(torch.multinomial(p, 1, generator=gen))
            stop = _finish([nxt], out, cap, eos)
    sync()
    total = (time.perf_counter() - t0) * 1000
    return dict(tokens=out, stop=stop, total_ms=total, parts=dict(clock.parts), target_passes=len(out))


@torch.no_grad()
def cache_consistency(target, draft, prompt, gamma, cap, eos, gen):
    r = speculative(target, draft, prompt, gamma, cap, eos, gen)
    seq = torch.cat([prompt[0], torch.tensor(r["tokens"], device=prompt.device)])[None]
    full = target(seq).logits[0, -1].float()
    tc = target(seq[:, :-1], use_cache=True).past_key_values
    step = target(seq[:, -1:], past_key_values=tc, use_cache=True).logits[0, -1].float()
    return dict(gamma=gamma, n_tokens=len(r["tokens"]), stop=r["stop"], split_vs_full_max_abs=(full - step).abs().max().item(),
                rounds=r["rounds"], accepted=r["accepted"], proposed=r["proposed"], fully_accepted_rounds=sum(1 for a in r["accepted_prefix"] if a == gamma),
                one_token_rounds=sum(1 for a in r["accepted_prefix"] if a == 0))
