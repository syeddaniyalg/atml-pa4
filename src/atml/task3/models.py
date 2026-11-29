from ..common.io import exists
from ..common.models import load_lm, load_tokenizer
from ..common.paths import out_file


def draft_names(cfg):
    return ["original"] + [f"{m}_s{s}" for m in cfg["distill"]["methods"] for s in cfg["distill"]["seeds"]]


def merged_dir(name):
    return out_file("task3", "merged", name, "x").parent


def load_draft(cfg, name):
    s = cfg["draft"]
    if name == "original":
        return load_lm(s["name"], s["revision"], "float16")
    from transformers import AutoModelForCausalLM
    import torch
    d = merged_dir(name)
    if not exists(d / "config.json"):
        raise FileNotFoundError(f"merged checkpoint missing: {d}")
    m = AutoModelForCausalLM.from_pretrained(str(d), dtype=torch.float16, attn_implementation="sdpa")
    m.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    m.requires_grad_(False)
    return m


def load_target(cfg):
    t = cfg["target"]
    return load_lm(t["name"], t["revision"], "float16"), load_tokenizer(t["name"], t["revision"])
