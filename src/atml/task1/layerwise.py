import torch


class _Stop(Exception):
    pass


def batch_size(n, bs):
    bs = min(bs, n)
    while n % bs:
        bs -= 1
    return bs


@torch.no_grad()
def capture(model, ids, bs):
    dev = next(model.parameters()).device
    store, kw = [], {}

    def hook(mod, args, kwargs):
        store.append(args[0] if args else kwargs["hidden_states"])
        kw.clear()
        kw.update(kwargs)
        raise _Stop

    h = model.model.layers[0].register_forward_pre_hook(hook, with_kwargs=True)
    try:
        for s in range(0, ids.shape[0], bs):
            try:
                model(ids[s:s + bs].to(dev), use_cache=False)
            except _Stop:
                pass
    finally:
        h.remove()
    skip = {"hidden_states", "past_key_values", "past_key_value", "use_cache"}
    return torch.cat(store), {k: v for k, v in kw.items() if k not in skip}


def _out(o):
    return o[0] if isinstance(o, tuple) else o


@torch.no_grad()
def block_forward(layer, inps, kwargs, bs):
    outs = torch.empty_like(inps)
    for s in range(0, inps.shape[0], bs):
        outs[s:s + bs] = _out(layer(inps[s:s + bs], **kwargs))
    return outs


class Hooks:
    def __init__(self, modules, fn):
        self.handles = []
        for name, m in modules.items():
            self.handles.append(m.register_forward_pre_hook(self._make(name, fn)))

    @staticmethod
    def _make(name, fn):
        def hook(mod, args):
            x = args[0]
            fn(name, x.reshape(-1, x.shape[-1]))
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()


def linears(layer):
    return {
        "self_attn.q_proj": layer.self_attn.q_proj, "self_attn.k_proj": layer.self_attn.k_proj, "self_attn.v_proj": layer.self_attn.v_proj,
        "self_attn.o_proj": layer.self_attn.o_proj, "mlp.gate_proj": layer.mlp.gate_proj, "mlp.up_proj": layer.mlp.up_proj,
        "mlp.down_proj": layer.mlp.down_proj,
    }


def full(i, short):
    return f"model.layers.{i}.{short}"
