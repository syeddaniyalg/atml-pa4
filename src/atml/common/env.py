import os
import platform
import subprocess
import sys

import numpy as np
import torch


def _ver(mod):
    try:
        return __import__(mod).__version__
    except Exception:
        return None


def _smi(query, index=None):
    cmd = ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"]
    if index is not None:
        cmd += ["-i", str(index)]
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return None


def physical_gpu():
    v = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    return v if v else "0"


def env_report():
    gpus = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            gpus.append(dict(name=p.name, capability=f"{p.major}.{p.minor}", memory=int(p.total_memory)))
    return dict(
        python=sys.version.split()[0], platform=platform.platform(), torch=torch.__version__, cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        transformers=_ver("transformers"), huggingface_hub=_ver("huggingface_hub"), datasets=_ver("datasets"), numpy=np.__version__,
        gpus=gpus, visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), driver=_smi("driver_version", physical_gpu()),
        sdpa_flags=dict(
            flash=torch.backends.cuda.flash_sdp_enabled(), mem_efficient=torch.backends.cuda.mem_efficient_sdp_enabled(),
            math=torch.backends.cuda.math_sdp_enabled(),
        ),
    )


def gpu_snapshot():
    raw = _smi("clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu", physical_gpu())
    if not raw:
        return {}
    keys = ["clock_sm_mhz", "clock_mem_mhz", "temp_c", "power_w", "util_pct"]
    out = {}
    for k, v in zip(keys, raw.split(",")):
        try:
            out[k] = float(v)
        except ValueError:
            out[k] = v.strip()
    return out
