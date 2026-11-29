import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha, gen):
        super().__init__()
        self.base = base
        self.scale = alpha / r
        dev = base.weight.device
        A = torch.empty(r, base.in_features)
        bound = 1 / math.sqrt(base.in_features)
        A.uniform_(-bound, bound, generator=gen)
        self.A = nn.Parameter(A.to(dev))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=dev))

    def forward(self, x):
        return self.base(x) + ((x @ self.A.t().to(x.dtype)) @ self.B.t().to(x.dtype)) * self.scale


def inject(model, targets, r, alpha, seed):
    gen = torch.Generator().manual_seed(seed)
    for layer in model.model.layers:
        for name in targets:
            base = getattr(layer.self_attn, name)
            setattr(layer.self_attn, name, LoRALinear(base, r, alpha, gen))
    return model


def lora_modules(model):
    return {f"{i}.{n}": getattr(l.self_attn, n) for i, l in enumerate(model.model.layers) for n in ("q_proj", "k_proj", "v_proj", "o_proj")
            if isinstance(getattr(l.self_attn, n), LoRALinear)}


def params(model):
    return [p for m in lora_modules(model).values() for p in (m.A, m.B)]


def state(model):
    return {k: dict(A=m.A.detach().cpu(), B=m.B.detach().cpu(), scale=m.scale) for k, m in lora_modules(model).items()}


def load(model, st):
    for k, m in lora_modules(model).items():
        m.A.data.copy_(st[k]["A"])
        m.B.data.copy_(st[k]["B"])


@torch.no_grad()
def merge_into(model, st):
    for k, v in st.items():
        i, n = k.split(".")
        lin = getattr(model.model.layers[int(i)].self_attn, n)
        W = lin.weight.data.float()
        W += (v["B"].float().to(W.device) @ v["A"].float().to(W.device)) * v["scale"]
        lin.weight.data = W.half()
    return model


def count(model):
    return sum(p.numel() for p in params(model))
