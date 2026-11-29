import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def smoke():
    return os.environ.get("ATML_SMOKE", "0") == "1"


def out_root():
    return Path(os.environ.get("ATML_OUT", ROOT / ("outputs_smoke" if smoke() else "outputs")))


def data_root():
    return Path(os.environ.get("ATML_DATA", ROOT / ("data_smoke" if smoke() else "data")))


def out_dir(*parts):
    p = out_root().joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def out_file(*parts):
    p = out_root().joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def data_file(*parts):
    p = data_root().joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def course_root():
    return Path(os.environ.get("ATML_COURSE", ROOT.parent / "atml-pa4-datasets"))


def restore_previous(inputs="/kaggle/input", depth=5):
    out = {}
    targets = [("outputs", out_root()), ("data", data_root()), ("atml-pa4-datasets/data", course_root() / "data")]
    roots = [Path(inputs)] + [p for p in Path(inputs).rglob("*") if p.is_dir() and len(p.relative_to(inputs).parts) <= depth]
    for prev in sorted(roots):
        for sub, dst in targets:
            src = prev / sub
            if sub == "data" and prev.name == "atml-pa4-datasets":
                continue
            if src.is_dir() and any(src.iterdir()) and src.resolve() != Path(dst).resolve():
                out[str(src)] = copy_missing(src, dst)
    return out


def copy_missing(src, root):
    src = Path(src)
    if not src.exists():
        return 0
    n = 0
    for f in src.rglob("*"):
        if f.is_file():
            dst = Path(root) / f.relative_to(src)
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst)
                n += 1
    return n
