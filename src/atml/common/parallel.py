import os
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

from .paths import out_dir


def in_notebook():
    try:
        from IPython import get_ipython
        ip = get_ipython()
        return ip is not None and ("IPKernelApp" in ip.config or "google.colab" in sys.modules)
    except Exception:
        return False


def gpu_count():
    v = os.environ.get("ATML_GPUS")
    if v:
        return int(v)
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10).stdout
        return max(1, len([l for l in out.splitlines() if l.startswith("GPU")]))
    except Exception:
        return 1


class Tail:
    def __init__(self, path, keep):
        self.path, self.pos, self.partial, self.live = Path(path), 0, "", ""
        self.lines = deque(maxlen=keep)
        self.fresh = []

    def poll(self):
        if not self.path.exists():
            return
        with open(self.path, "rb") as f:
            f.seek(self.pos)
            data = f.read()
        self.pos += len(data)
        parts = (self.partial + data.decode("utf-8", errors="replace")).split("\n")
        self.partial = parts.pop()
        for line in parts:
            segs = [s for s in line.split("\r") if s.strip()]
            if segs:
                self.lines.append(segs[-1])
                self.fresh.append(segs[-1])
        segs = [s for s in self.partial.split("\r") if s.strip()]
        self.live = segs[-1] if segs else ""


class Slot:
    def __init__(self, gpu):
        self.gpu, self.job, self.proc, self.tail, self.t0, self.handle = gpu, None, None, None, 0.0, None

    def text(self):
        if self.job is None:
            return f"[GPU {self.gpu}] idle"
        el = time.time() - self.t0
        body = "\n".join(self.tail.lines)
        return f"[GPU {self.gpu}] {self.job['name']}  ({el / 60:.1f} min)\n{body}\n{self.tail.live}"


def run_jobs(jobs, gpus=None, keep=8, refresh=1.0, log_subdir="logs", stop_on_error=False):
    if gpus is None:
        gpus = list(range(gpu_count()))
    pending = deque(jobs)
    slots = [Slot(g) for g in gpus]
    keep_root = out_dir(log_subdir)
    log_root = Path(os.environ["ATML_LOGS"]) if os.environ.get("ATML_LOGS") else keep_root
    log_root.mkdir(parents=True, exist_ok=True)
    nb = in_notebook()
    if not nb and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    if nb:
        from IPython.display import Pretty, display
        head = display(Pretty(""), display_id=True)
        for s in slots:
            s.handle = display(Pretty(s.text()), display_id=True)
    results, failed = [], []
    last_live = 0.0
    while pending or any(s.job for s in slots):
        for s in slots:
            if s.job is None and pending and not (failed and stop_on_error):
                job = pending.popleft()
                log = log_root / f"{job['name']}.log"
                env = dict(os.environ)
                env.update(job.get("env", {}))
                env["CUDA_VISIBLE_DEVICES"] = str(s.gpu)
                env["PYTHONUNBUFFERED"] = "1"
                env["PYTHONIOENCODING"] = "utf-8"
                f = open(log, "w", encoding="utf-8")
                f.write(f"$ {' '.join(map(str, job['cmd']))}\n")
                f.flush()
                s.proc = subprocess.Popen(job["cmd"], stdout=f, stderr=subprocess.STDOUT, env=env, cwd=job.get("cwd"))
                s.logf, s.job, s.t0, s.tail = f, job, time.time(), Tail(log, keep)
            if s.job is not None:
                s.tail.poll()
                code = s.proc.poll()
                if code is not None:
                    s.tail.poll()
                    s.logf.close()
                    if log_root != keep_root:
                        shutil.copy2(s.tail.path, keep_root / s.tail.path.name)
                    res = dict(name=s.job["name"], gpu=s.gpu, code=code, minutes=(time.time() - s.t0) / 60, log=str(s.tail.path))
                    results.append(res)
                    if code != 0:
                        failed.append(res)
                    if not nb:
                        for l in s.tail.fresh:
                            print(f"[GPU {s.gpu}|{s.job['name']}] {l}", flush=True)
                        print(f"[GPU {s.gpu}] finished {s.job['name']} code={code} in {res['minutes']:.1f} min", flush=True)
                    s.job = None
        if nb:
            done = len(results)
            head.update(Pretty(f"jobs done {done}/{len(jobs)}  failed {len(failed)}  pending {len(pending)}"))
            for s in slots:
                s.handle.update(Pretty(s.text()))
        else:
            for s in slots:
                if s.job is not None:
                    for l in s.tail.fresh:
                        print(f"[GPU {s.gpu}|{s.job['name']}] {l}", flush=True)
                    s.tail.fresh = []
            if time.time() - last_live > 30:
                for s in slots:
                    if s.job is not None and s.tail.live:
                        print(f"[GPU {s.gpu}|{s.job['name']}] {s.tail.live}", flush=True)
                last_live = time.time()
        time.sleep(refresh)
    if failed:
        msg = "\n".join(f"{r['name']} (code {r['code']}) log: {r['log']}" for r in failed)
        raise RuntimeError(f"failed jobs:\n{msg}")
    return results


def job(name, module, *args, env=None):
    return dict(name=name, cmd=[sys.executable, "-m", module, *map(str, args)], env=env or {})
