import copy

import yaml

from .paths import ROOT, smoke


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(task):
    with open(ROOT / "configs" / f"{task}.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if smoke():
        with open(ROOT / "configs" / "smoke.yaml", encoding="utf-8") as f:
            cfg = _merge(cfg, yaml.safe_load(f).get(task, {}))
    return cfg
