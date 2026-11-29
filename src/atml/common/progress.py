import sys

from tqdm import tqdm


def bar(iterable=None, desc=None, total=None, **kw):
    opts = dict(desc=desc, total=total, file=sys.stderr, ncols=120, mininterval=0.5, dynamic_ncols=False, leave=True)
    opts.update(kw)
    return tqdm(iterable, **opts)


def log(msg):
    tqdm.write(str(msg), file=sys.stderr)
    sys.stderr.flush()


def fmt(**kv):
    out = {}
    for k, v in kv.items():
        if isinstance(v, float):
            out[k] = f"{v:.4g}"
        else:
            out[k] = v
    return out
