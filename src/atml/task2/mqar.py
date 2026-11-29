import hashlib
from functools import lru_cache

import numpy as np
import torch

from ..common import course

VALUES = (128, 192)
REGIMES = {"near": 0, "far": 1, "mixed": 2}
FILES = {"dev": "data/mqar/mqar_development.jsonl.gz", "test": "data/mqar/mqar_test.jsonl.gz"}
BINS = [(0, 32), (32, 64), (64, 128), (128, 256)]
T = 256


@lru_cache(maxsize=1)
def generator():
    return course.mqar_module()


@lru_cache(maxsize=2)
def _rows(split):
    return course.read(FILES[split])


def to_set(rows):
    tok, lab, q, s, a, d = [], [], [], [], [], []
    for r in rows:
        tok.append(r["tokens"])
        l = np.full(T, -100, dtype=np.int64)
        l[r["query_positions"]] = np.asarray(r["answer_ids"]) - VALUES[0]
        lab.append(l)
        q.append(r["query_positions"])
        s.append(r["source_positions"])
        a.append(r["answer_ids"])
        d.append(r["distances"])
    return dict(tokens=torch.tensor(tok), labels=torch.as_tensor(np.stack(lab)), qpos=torch.tensor(q), kpos=torch.tensor(s),
                answer=torch.tensor(a), dist=torch.tensor(d), ids=[r["id"] for r in rows])


def frozen(split, K, regime, n=None):
    rows = [r for r in _rows(split) if r["K"] == K and r["regime"] == regime]
    return to_set(rows[:n] if n else rows)


def validate_all():
    g = generator()
    n = 0
    for split in FILES:
        for r in _rows(split):
            g.validate(r)
            n += 1
    return n


def train_index(seed, step, B):
    return (seed - 6304) * 10_000_000 + step * B


def train_batch(K, regime, seed, step, B):
    g = generator()
    i0 = train_index(seed, step, B)
    rows = [g.make_example("train", K, regime, i0 + j) for j in range(B)]
    s = to_set(rows)
    return s["tokens"], s["labels"]


def seq_hash(tokens):
    return hashlib.md5(np.asarray(tokens, dtype=np.int16).tobytes()).hexdigest()
