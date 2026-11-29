import torch

from ..common.env import gpu_snapshot
from ..common.progress import bar
from ..common.timing import bench, peak, reset_peak, summarize, sync


@torch.no_grad()
def measure(model, cfg, vocab, seed):
    r = cfg["resources"]
    dev = next(model.parameters()).device
    g = torch.Generator().manual_seed(seed)
    out = dict(gpu_before=gpu_snapshot(), unit="ms", warmup=r["warmup"], reps=r["reps"], batch=1)
    for L in bar(r["prefill_lengths"], desc="prefill latency"):
        ids = torch.randint(0, vocab, (1, L), generator=g).to(dev)
        fn = lambda: model(ids, use_cache=True, logits_to_keep=1)
        times = bench(fn, r["warmup"], r["reps"])
        reset_peak()
        fn()
        out[f"prefill_{L}"] = dict(latency=summarize(times), memory=peak())
    ids = torch.randint(0, vocab, (1, r["decode_prompt"]), generator=g).to(dev)
    n = r["decode_tokens"]

    def decode():
        o = model(ids, use_cache=True, logits_to_keep=1)
        cache, tok = o.past_key_values, o.logits[:, -1:].argmax(-1)
        sync()
        t = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t[0].record()
        for _ in range(n):
            o = model(tok, past_key_values=cache, use_cache=True)
            cache, tok = o.past_key_values, o.logits[:, -1:].argmax(-1)
        t[1].record()
        sync()
        return t[0].elapsed_time(t[1])

    for _ in range(r["warmup"]):
        decode()
    reset_peak()
    times = [decode() for _ in bar(range(r["reps"]), desc="decode latency")]
    out["decode"] = dict(prompt=r["decode_prompt"], new_tokens=n, total=summarize(times), per_token=summarize([t / n for t in times]), memory=peak())
    out["gpu_after"] = gpu_snapshot()
    return out
