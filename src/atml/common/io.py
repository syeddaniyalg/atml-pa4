import json
import os
from pathlib import Path

import numpy as np
import torch


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.detach().cpu().tolist()
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, set):
        return sorted(o)
    raise TypeError(type(o))


def _atomic_write(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def save_json(path, obj):
    def w(p):
        with open(p, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=1, default=_default)
    _atomic_write(path, w)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_jsonl(path, rows):
    def w(p):
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, default=_default) + "\n")
    _atomic_write(path, w)


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=_default) + "\n")
        f.flush()


def save_torch(path, obj):
    _atomic_write(path, lambda p: torch.save(obj, p))


def load_torch(path, map_location="cpu"):
    return torch.load(path, map_location=map_location, weights_only=False)


def exists(path):
    return Path(path).exists()
