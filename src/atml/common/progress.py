import os
import sys
import time

from tqdm import tqdm


class Bar(tqdm):
    def set_postfix(self, ordered_dict=None, refresh=False, **kwargs):
        super().set_postfix(ordered_dict, refresh=refresh, **kwargs)


def bar(iterable=None, desc=None, total=None, **kw):
    interval = float(os.environ.get("ATML_TQDM_INTERVAL", "1"))
    opts = dict(desc=desc, total=total, file=sys.stdout, mininterval=interval, maxinterval=max(interval, 10.0), dynamic_ncols=False,
                ncols=int(os.environ.get("ATML_TQDM_COLS", "180")), leave=True, smoothing=0.05)
    opts.update(kw)
    return Bar(iterable, **opts)


def log(msg):
    tqdm.write(f"{time.strftime('%H:%M:%S')} | {msg}", file=sys.stdout)
    sys.stdout.flush()


def fmt(**kv):
    out = {}
    for k, v in kv.items():
        out[k] = f"{v:.4g}" if isinstance(v, float) else v
    return out
