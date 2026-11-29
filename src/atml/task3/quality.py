import numpy as np
import torch

from ..common.io import append_jsonl, exists, load_jsonl
from ..common.models import eos_ids
from ..common.paths import out_file
from ..common.progress import bar, fmt
from . import data
from .distill import sample_batch
from .models import load_draft, load_target


def run(cfg, name):
    qc = cfg["quality"]
    path = out_file("task3", "quality", f"{name}.jsonl")
    done = {(r["prompt_id"], r["rep"]) for r in (load_jsonl(path) if exists(path) else [])}
    target, tok = load_target(cfg)
    model = target if name == "target" else load_draft(cfg, name)
    if name != "target":
        del target
        torch.cuda.empty_cache()
    eos = eos_ids(tok, cfg["eos_tokens"])
    items = data.test_set(cfg)
    acc = []
    pb = bar([(rep, k, it) for rep in range(qc["reps"]) for k, it in enumerate(items)], desc=f"standalone quality {name}")
    for rep, k, it in pb:
        if (it["id"], rep) in done:
            continue
        cap = qc["cap_math"] if data.workload(it) == "math" else qc["cap_short"]
        ids, stop = sample_batch(model, tok, [data.prompt_ids(cfg, tok, it)], cap, eos, 9000 + 1000 * rep + k)[0]
        text = tok.decode(ids, skip_special_tokens=True)
        sc = data.score(it, text)
        acc.append(sc["correct"])
        append_jsonl(path, dict(model=name, prompt_id=it["id"], rep=rep, workload=data.workload(it), stop=stop, truncated=int(stop == "cap"),
                                n_tokens=len(ids), text=text[:400], decoding="temperature 1, top-p 1", cap=cap, **sc))
        pb.set_postfix(fmt(acc=float(np.mean(acc))))
