"""Export ID-only manifests (no raw text / tokens) of every fixed selection used, into ./manifests (tracked)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D, OUT = ROOT / "data", ROOT / "manifests"
OUT.mkdir(exist_ok=True)


def dump(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=1), encoding="utf-8")
    print(name, len(obj.get("items", obj)) if isinstance(obj, dict) else len(obj))


def items(p):
    return json.loads((D / p).read_text(encoding="utf-8"))["items"]


def jl(p):
    return [json.loads(l) for l in (D / p).read_text(encoding="utf-8").splitlines() if l.strip()]


meta = dict(seed=6304, note="ID-only manifests derived from the course atml-pa4-datasets locked manifests")
for k in ("calib", "dev"):
    dump(f"task1_c4_{k}.json", dict(meta, split=f"C4 train {k}", items=[dict(id=i["id"], source_row=i["source_row"], n_tokens=len(i["input_ids"])) for i in items(f"task1/{k}.json")]))
for k, f in (("wikitext2_test", "wikitext2_test_windows"), ("c4_validation", "c4_validation_windows")):
    dump(f"task1_{k}_windows.json", dict(meta, items=[dict(source_row=i["source_row"], token_offset=i["token_offset"], n_tokens=len(i["input_ids"])) for i in items(f"task1/{f}.json")]))
dump("task1_hellaswag_val.json", dict(meta, diagnostic_subset="first 512 items", items=[dict(id=i["id"], ind=i["ind"], row=i["row"]) for i in items("task1/hellaswag_val.json")]))
dump("task2_kv_retrieval.json", dict(meta, items=[dict(id=r["id"], length=r["length"], position=r["position"], distractors=r["distractors"], case=r["case"]) for r in jl("task2/retrieval.jsonl")]))
dump("task3_gsm8k_train.json", dict(meta, items=[dict(id=i["id"], row=i["row"]) for i in items("task3/gsm8k_train.json")]))
dump("task3_shortform_train.json", dict(meta, items=[dict(id=r["id"], template_family=r["template_family"]) for r in jl("task3/shortform_train.jsonl")]))
dump("task3_test.json", dict(meta, items=[dict(id=r["id"], kind=r["kind"], template_family=r.get("template_family")) for r in jl("task3/test.jsonl")]))
