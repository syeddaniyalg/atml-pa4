import torch

from ..common.models import unique_params

ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP = ("gate_proj", "up_proj", "down_proj")
PROJS = ATTN + MLP


def unit_name(i, p):
    return f"model.layers.{i}.{'self_attn' if p in ATTN else 'mlp'}.{p}"


def eligible(model):
    out = []
    for i, layer in enumerate(model.model.layers):
        for p in PROJS:
            out.append((unit_name(i, p), getattr(layer.self_attn if p in ATTN else layer.mlp, p)))
    return out


def units(model):
    rows = []
    for name, m in eligible(model):
        i = int(name.split(".")[2])
        rows.append(dict(name=name, layer=i, proj=name.split(".")[-1], d_out=m.weight.shape[0], d_in=m.weight.shape[1], numel=m.weight.numel()))
    return rows


def tied(model):
    emb = model.get_input_embeddings().weight
    head = model.get_output_embeddings().weight
    return emb.data_ptr() == head.data_ptr()


def inventory(model):
    elig = {n + ".weight" for n, _ in eligible(model)}
    cats = dict(eligible=0, embedding=0, norm=0, bias=0, other=0)
    for n, p in unique_params(model):
        if n in elig:
            cats["eligible"] += p.numel()
        elif "embed_tokens" in n or "lm_head" in n:
            cats["embedding"] += p.numel()
        elif "norm" in n:
            cats["norm"] += p.numel()
        elif n.endswith(".bias"):
            cats["bias"] += p.numel()
        else:
            cats["other"] += p.numel()
    cats["uncompressed"] = cats["embedding"] + cats["norm"] + cats["bias"] + cats["other"]
    cats["total"] = cats["eligible"] + cats["uncompressed"]
    cats["tied_embeddings"] = tied(model)
    cats["n_eligible_matrices"] = len(eligible(model))
    return cats


def snapshot(model):
    snap = {}
    for n, p in unique_params(model):
        t = p.detach().to("cpu", copy=True)
        snap[n] = t.pin_memory() if torch.cuda.is_available() else t
    return snap


@torch.no_grad()
def restore(model, snap, names=None):
    params = dict(unique_params(model))
    for n in (names if names is not None else params.keys()):
        params[n].data.copy_(snap[n], non_blocking=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def block_param_names(model, i):
    pre = f"model.layers.{i}."
    return [n for n, _ in unique_params(model) if n.startswith(pre)]


def checks(model):
    inv = inventory(model)
    cfg = model.config
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    expect_block = 2 * cfg.hidden_size * cfg.hidden_size + 2 * cfg.hidden_size * cfg.num_key_value_heads * hd + 3 * cfg.hidden_size * cfg.intermediate_size
    return dict(
        inventory=inv, expected_eligible=expect_block * cfg.num_hidden_layers, eligible_ok=inv["eligible"] == expect_block * cfg.num_hidden_layers,
        matrices_ok=inv["n_eligible_matrices"] == 7 * cfg.num_hidden_layers, tied_ok=inv["tied_embeddings"] == bool(cfg.tie_word_embeddings),
    )
