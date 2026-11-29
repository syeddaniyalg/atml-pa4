import re

import numpy as np

from ..common.io import load_json, load_jsonl, save_json, save_jsonl
from ..common.paths import data_file
from ..common.smoke import corpus

NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def _p(cfg, key):
    return data_file(cfg["data"][key])


def math_train(cfg):
    return load_json(_p(cfg, "gsm8k_train"))["items"]


def short_train(cfg):
    return load_jsonl(_p(cfg, "shortform_train"))


def test_set(cfg):
    return load_jsonl(_p(cfg, "test"))


def messages(cfg, item):
    user = item["question"] + (cfg.get("math_suffix") or "") if "question" in item else item["prompt"]
    out = [{"role": "user", "content": user}]
    if cfg.get("system_prompt"):
        out.insert(0, {"role": "system", "content": cfg["system_prompt"]})
    return out


def prompt_ids(cfg, tok, item):
    return tok.apply_chat_template(messages(cfg, item), add_generation_prompt=True, tokenize=True)


def gsm8k_gold(answer):
    return answer.split("####")[-1].strip().replace(",", "")


def extract_math(text):
    if "####" in text:
        tail = text.split("####")[-1]
        m = NUM.search(tail)
        if m:
            return m.group(0).replace(",", "").rstrip(".")
    m = re.search(r"\\boxed\{([^}]*)\}", text)
    if m:
        return m.group(1).replace(",", "").strip()
    nums = NUM.findall(text)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def norm(s):
    return re.sub(r"\s+", " ", str(s).strip().lower().strip(" .\"'"))


def score(item, text):
    if item.get("kind", "math") == "math":
        pred = extract_math(text)
        gold = gsm8k_gold(item["answer"]) if "####" in str(item["answer"]) else str(item["answer"])
        try:
            ok = pred is not None and abs(float(pred) - float(gold)) < 1e-6
        except ValueError:
            ok = pred == gold
        return dict(pred=pred, correct=int(ok), extractable=int(pred is not None), compliant=int("####" in text))
    pred = text.strip()
    ok = norm(pred) == norm(item["answer"]) or (norm(item["answer"]) in norm(pred) and len(norm(pred)) <= 2 * len(norm(item["answer"])) + 4)
    fmt = item.get("format_regex")
    compliant = bool(re.fullmatch(fmt, pred.strip())) if fmt else norm(pred) == norm(item["answer"])
    return dict(pred=pred[:80], correct=int(ok), extractable=int(bool(pred)), compliant=int(compliant))


def build_course(cfg):
    from ..common import course
    course.ensure_public()
    pl = "data/public_locked/"
    tr = sorted(course.read(pl + "gsm8k_train_locked.jsonl.gz"), key=lambda r: r["order"])
    save_json(_p(cfg, "gsm8k_train"), dict(meta=dict(source="course gsm8k_train_locked", revisions=course.revisions()),
                                           items=[dict(id=f"GSM8K-train-{r['order']:04d}", row=r["source_row_index"], kind="math",
                                                       question=r["example"]["question"], answer=r["example"]["answer"]) for r in tr]))
    save_jsonl(_p(cfg, "shortform_train"), [dict(id=r["id"], kind="short", template_family=r["family"], prompt=r["input"], answer=r["answer"])
                                           for r in course.read("data/short_form/short_train.jsonl")])
    te = sorted(course.read(pl + "gsm8k_test_locked.jsonl.gz"), key=lambda r: r["order"])
    test = [dict(id=f"GSM8K-{r['order']:04d}", row=r["source_row_index"], kind="math", question=r["example"]["question"], answer=r["example"]["answer"]) for r in te]
    test += [dict(id=r["id"], kind="short_familiar" if r["split"] == "familiar" else "short_heldout", template_family=r["family"], prompt=r["input"],
                  answer=r["answer"]) for r in course.read("data/short_form/short_test.jsonl")]
    save_jsonl(_p(cfg, "test"), test)


def build_smoke(cfg):
    r = np.random.default_rng(0)
    lines = corpus(1200, seed=7)
    math = [dict(id=f"m{i}", kind="math", question=f"Add {a} and {b}.", answer=f"#### {a + b}") for i, (a, b) in enumerate(r.integers(1, 50, (20, 2)))]
    save_json(_p(cfg, "gsm8k_train"), dict(meta=dict(source="smoke"), items=math))
    fams = ["date", "field", "quantity"]
    short = [dict(id=f"s{i}", kind="short", template_family=fams[i % 3], prompt=f"Extract the number: {lines[i]}", answer=str(r.integers(0, 99))) for i in range(12)]
    save_jsonl(_p(cfg, "shortform_train"), short)
    test = [dict(id=f"tm{i}", kind="math", question=f"Add {a} and {b}.", answer=f"#### {a + b}") for i, (a, b) in enumerate(r.integers(1, 50, (4, 2)))]
    test += [dict(id=f"tf{i}", kind="short_familiar", template_family="date", prompt=f"Extract the number: {lines[100 + i]}", answer="1") for i in range(2)]
    test += [dict(id=f"th{i}", kind="short_heldout", template_family="unit", prompt=f"Report the unit: {lines[200 + i]}", answer="kg") for i in range(2)]
    save_jsonl(_p(cfg, "test"), test)


def workload(item):
    k = item.get("kind", "math")
    return "math" if k == "math" else ("familiar" if k in ("short_familiar", "short") else "heldout")
