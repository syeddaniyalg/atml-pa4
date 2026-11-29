import numpy as np
import torch

from ..common.io import exists, load_json, save_json
from ..common.paths import data_file
from ..common.progress import bar, log
from ..common.smoke import corpus


def path(cfg, key):
    return data_file(cfg["data"][key])


def ready(cfg):
    return all(exists(path(cfg, k)) for k in ["calib", "dev", "wikitext", "c4val", "hellaswag"])


def token_matrix(cfg, key):
    items = load_json(path(cfg, key))["items"]
    return torch.tensor([it["input_ids"] for it in items], dtype=torch.long)


def windows(cfg, key):
    return [it["input_ids"] for it in load_json(path(cfg, key))["items"]]


def hellaswag(cfg, n=None):
    items = load_json(path(cfg, "hellaswag"))["items"]
    return items[:n] if n else items


def _windows_from_docs(docs, tok, window, scored, desc):
    out, total = [], 0
    for d, text in enumerate(bar(docs, desc=desc)):
        ids = tok(text, add_special_tokens=False).input_ids
        for s in range(0, len(ids), window):
            w = ids[s:s + window]
            if len(w) < 2:
                continue
            need = scored - total
            if len(w) - 1 > need:
                w = w[:need + 1]
            out.append(dict(doc=d, start=s, input_ids=w))
            total += len(w) - 1
            if total >= scored:
                return out, total
    return out, total


def build_course(cfg):
    from ..common import course
    course.ensure_public()
    meta = dict(builder="atml.task1.data.build_course", course_root=str(course.root()), revisions=course.revisions())
    pl = "data/public_locked/"
    for key, name in [("calib", "c4_calibration_locked"), ("dev", "c4_development_locked")]:
        rows = course.read(pl + name + ".jsonl.gz")
        items = [dict(id=f"c4train-{r['source_row']}", source_row=r["source_row"], input_ids=r["token_ids"]) for r in rows]
        save_json(path(cfg, key), dict(meta=dict(meta, source=name), items=items))
    for key, name in [("wikitext", "wikitext2_test_windows_locked"), ("c4val", "c4_validation_windows_locked")]:
        rows = course.read(pl + name + ".jsonl.gz")
        assert all(r["scored_tokens"] == len(r["token_ids"]) - 1 for r in rows)
        items = [dict(source_row=r["source_row"], token_offset=r["token_offset"], input_ids=r["token_ids"]) for r in rows]
        save_json(path(cfg, key), dict(meta=dict(meta, source=name, scored_tokens=sum(r["scored_tokens"] for r in rows)), items=items))
    rows = sorted(course.read(pl + "hellaswag_val_locked.jsonl.gz"), key=lambda r: r["order"])
    items = []
    for r in rows:
        e = r["example"]
        items.append(dict(id=int(r["order"]), ind=e.get("ind"), row=r["source_row_index"], activity_label=e["activity_label"], ctx_a=e["ctx_a"],
                          ctx_b=e["ctx_b"], endings=list(e["endings"]), label=int(e["label"])))
    save_json(path(cfg, "hellaswag"), dict(meta=dict(meta, source="hellaswag_val_locked", task="hellaswag lm-eval v1.0 preprocessing",
                                                    diagnostic="first 512 in manifest order"), items=items))
    log("task1 course data converted")


def build_smoke(cfg, tok):
    T = cfg["data"]["window"]
    text = " ".join(corpus(4000, seed=1))
    ids = tok(text, add_special_tokens=False).input_ids
    def seqs(n, off):
        return [dict(id=f"smoke-{off}-{i}", input_ids=ids[off + i * T: off + (i + 1) * T]) for i in range(n)]
    save_json(path(cfg, "calib"), dict(meta=dict(source="smoke"), items=seqs(cfg["data"]["calib_n"], 0)))
    save_json(path(cfg, "dev"), dict(meta=dict(source="smoke"), items=seqs(cfg["data"]["dev_n"], 20000)))
    docs = corpus(300, seed=2)
    docs = [" ".join(docs[i:i + 20]) for i in range(0, 300, 20)]
    for key in ["wikitext", "c4val"]:
        w, total = _windows_from_docs(docs, tok, T, cfg["data"]["scored_tokens"], key)
        save_json(path(cfg, key), dict(meta=dict(source="smoke", scored_tokens=total), items=w))
    r = np.random.default_rng(0)
    lines = corpus(200, seed=3)
    items = []
    for i in range(cfg["data"]["hellaswag_n"]):
        items.append(dict(id=i, activity_label="Smoke", ctx_a=lines[i], ctx_b=lines[i + 50],
                          endings=[lines[100 + 4 * i + j] for j in range(4)], label=int(r.integers(0, 4))))
    save_json(path(cfg, "hellaswag"), dict(meta=dict(source="smoke"), items=items))
