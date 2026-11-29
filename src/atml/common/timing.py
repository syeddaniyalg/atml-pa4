import time

import numpy as np
import torch


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Timer:
    def __init__(self):
        self.ms = 0.0

    def __enter__(self):
        sync()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        sync()
        self.ms = (time.perf_counter() - self.t0) * 1000.0


class Clock:
    def __init__(self):
        self.parts = {}

    def add(self, key, ms):
        self.parts[key] = self.parts.get(key, 0.0) + ms

    def time(self, key):
        clock = self

        class _T(Timer):
            def __exit__(self, *a):
                super().__exit__(*a)
                clock.add(key, self.ms)
        return _T()


def bench(fn, warmup=3, reps=10):
    for _ in range(warmup):
        fn()
    sync()
    out = []
    for _ in range(reps):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        out.append((time.perf_counter() - t0) * 1000.0)
    return out


def summarize(ms):
    a = np.asarray(ms, dtype=np.float64)
    if a.size == 0:
        return {}
    return dict(
        reps=int(a.size), unit="ms", median=float(np.median(a)), mean=float(a.mean()), std=float(a.std(ddof=1)) if a.size > 1 else 0.0,
        p25=float(np.percentile(a, 25)), p75=float(np.percentile(a, 75)), min=float(a.min()), max=float(a.max()),
    )


def reset_peak():
    if torch.cuda.is_available():
        sync()
        torch.cuda.reset_peak_memory_stats()


def peak():
    if not torch.cuda.is_available():
        return dict(peak_allocated=0, peak_reserved=0, allocated=0)
    sync()
    return dict(
        peak_allocated=int(torch.cuda.max_memory_allocated()),
        peak_reserved=int(torch.cuda.max_memory_reserved()),
        allocated=int(torch.cuda.memory_allocated()),
    )


def is_oom(e):
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


def free():
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
