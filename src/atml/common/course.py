import gzip
import importlib.util
import json
import subprocess
import sys

from .paths import course_root

PUBLIC = ["c4_calibration_locked", "c4_development_locked", "c4_validation_windows_locked", "wikitext2_test_windows_locked",
          "hellaswag_val_locked", "gsm8k_train_locked", "gsm8k_test_locked"]
BANKS = "data/prefix_banks/prefix_banks_locked.jsonl.gz"


def root():
    return course_root()


def path(rel):
    return root() / rel


def has(rel):
    return path(rel).exists()


def read(rel):
    p = path(rel)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def revisions():
    p = path("data/local_source_revisions.json")
    return json.loads(p.read_text()) if p.exists() else None


def public_ready():
    return all(has(f"data/public_locked/{n}.jsonl.gz") for n in PUBLIC)


def setup(flag):
    if not root().exists():
        raise FileNotFoundError(f"course data repository not found at {root()} (set ATML_COURSE)")
    subprocess.run([sys.executable, "-m", "atml.common.course_shim", flag], cwd=root(), check=True)


def ensure_public():
    if not public_ready():
        setup("--public")
    subprocess.run([sys.executable, "scripts/check_setup.py"], cwd=root(), check=False)


def mqar_module():
    p = path("scripts/mqar_generator.py")
    if not p.exists():
        raise ModuleNotFoundError(f"course MQAR generator not found at {p}")
    spec = importlib.util.spec_from_file_location("course_mqar_generator", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
