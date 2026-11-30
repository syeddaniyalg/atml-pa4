import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from .paths import out_dir


def gpu_count():
    v = os.environ.get("ATML_GPUS")
    if v:
        return int(v)
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10).stdout
        return max(1, len([l for l in out.splitlines() if l.startswith("GPU")]))
    except Exception:
        return 1


def _say(lock, msg):
    with lock:
        print(msg, flush=True)


def _pump(proc, prefix, lock, logf):
    buf = ""
    while True:
        chunk = proc.stdout.read1(4096)
        if not chunk:
            break
        text = chunk.decode("utf-8", errors="replace")
        logf.write(text)
        logf.flush()
        buf += text
        parts = re.split(r"[\r\n]", buf)
        buf = parts.pop()
        with lock:
            for part in parts:
                if part.strip():
                    print(f"{prefix} {part}", flush=True)
    if buf.strip():
        _say(lock, f"{prefix} {buf}")


def run_jobs(jobs, gpus=None, interval=20, log_subdir="logs"):
    if gpus is None:
        gpus = list(range(gpu_count()))
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(errors="replace")
        except Exception:
            pass
    keep_root = out_dir(log_subdir)
    log_root = Path(os.environ["ATML_LOGS"]) if os.environ.get("ATML_LOGS") else keep_root
    log_root.mkdir(parents=True, exist_ok=True)
    pending = queue.Queue()
    for j in jobs:
        pending.put(j)
    lock = threading.Lock()
    results = {}
    t_start = time.time()
    _say(lock, f"=== {len(jobs)} jobs on GPUs {list(gpus)}")

    def worker(gpu):
        while True:
            try:
                job = pending.get_nowait()
            except queue.Empty:
                return
            prefix = f"[{job['name']}|gpu{gpu}]"
            log = log_root / f"{job['name']}.log"
            env = dict(os.environ)
            env.update(job.get("env", {}))
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"
            env["ATML_TQDM_INTERVAL"] = str(interval)
            start = time.time()
            _say(lock, f"{prefix} start: {' '.join(map(str, job['cmd'][1:]))}")
            with open(log, "w", encoding="utf-8") as logf:
                logf.write(f"$ {' '.join(map(str, job['cmd']))}{os.linesep}")
                proc = subprocess.Popen(job["cmd"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, cwd=job.get("cwd"))
                _pump(proc, prefix, lock, logf)
                code = proc.wait()
            if log_root != keep_root:
                shutil.copy2(log, keep_root / log.name)
            results[job["name"]] = dict(name=job["name"], gpu=gpu, code=code, minutes=(time.time() - start) / 60, log=str(keep_root / log.name))
            _say(lock, f"{prefix} exit={code} in {(time.time() - start) / 60:.1f} min ({len(results)}/{len(jobs)} done)")

    threads = [threading.Thread(target=worker, args=(g,), daemon=True) for g in gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    failed = [r for r in results.values() if r["code"] != 0]
    _say(lock, f"=== stage finished in {(time.time() - t_start) / 60:.1f} min: {len(results) - len(failed)} ok, {len(failed)} failed")
    if failed:
        raise RuntimeError("jobs failed: " + ", ".join(f"{r['name']} (exit {r['code']}, log {r['log']})" for r in failed))
    return list(results.values())


def job(name, module, *args, env=None):
    return dict(name=name, cmd=[sys.executable, "-m", module, *map(str, args)], env=env or {})
