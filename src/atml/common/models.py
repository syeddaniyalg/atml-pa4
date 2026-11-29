import torch

from . import smoke as smk
from .paths import smoke

DTYPES = dict(float16=torch.float16, float32=torch.float32, bfloat16=torch.bfloat16, float64=torch.float64)


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_tokenizer(name, revision=None):
    if smoke():
        return smk.tokenizer()
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name, revision=revision)


def load_lm(name, revision=None, dtype="float16", dev=None, attn="sdpa"):
    from transformers import AutoModelForCausalLM
    path, rev = (smk.model_path(name), None) if smoke() else (name, revision)
    model = AutoModelForCausalLM.from_pretrained(path, revision=rev, dtype=DTYPES[dtype], attn_implementation=attn)
    model.to(dev or device()).eval()
    model.requires_grad_(False)
    return model


def unique_params(model):
    seen, out = set(), []
    for n, p in model.named_parameters(remove_duplicate=False):
        if p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        out.append((n, p))
    return out


def model_meta(model, tok=None):
    return dict(
        name=model.name_or_path, commit=getattr(model.config, "_commit_hash", None), dtype=str(next(model.parameters()).dtype),
        attn=getattr(model.config, "_attn_implementation", None), params=sum(p.numel() for _, p in unique_params(model)),
        tokenizer=getattr(tok, "name_or_path", None), vocab=len(tok) if tok is not None else None,
    )


def eos_ids(tok, names):
    ids = []
    for n in names:
        i = tok.convert_tokens_to_ids(n)
        if i is not None and i != tok.unk_token_id and i not in ids:
            ids.append(int(i))
    return ids
