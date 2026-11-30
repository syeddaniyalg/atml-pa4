"""Compact composite figures for the report, built only from saved result files in outputs/."""
import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from atml.common import plots  # noqa: E402

plots.setup()
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
O = ROOT / "outputs"


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "legend.fontsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6})
W = 5.5

# ---- Task 1: quality against packed bytes (paired HellaSwag change)
import csv
rows1 = list(csv.DictReader(open(O / "task1/report/tables/t1_main_summary.csv", encoding="utf-8")))
R1 = {r["condition"]: r for r in rows1}


def pts(prefix):
    xs = [(float(r["total_MB"]), float(r["ppl_wikitext"]), float(r["d_acc_norm_pp"])) for k, r in R1.items() if k.startswith(prefix)]
    return sorted(xs)


fig, ax = plt.subplots(1, 2, figsize=(W, 1.7))
for pre, lab, c, ls in [("p1_", "P1 magnitude", "gray", "--"), ("p2_s", "P2 Wanda", "C1", "--"), ("p3_", "P3 nonuniform", "C4", "--"), ("q1_", "Q1 RTN", "C0", "-"),
                        ("q2_", "Q2 AWQ", "C3", "-"), ("q3_", "Q3 mixed", "C2", "-")]:
    p = pts(pre)
    ax[0].plot([x[0] for x in p], [x[1] for x in p], marker="o", ms=3, color=c, ls=ls, label=lab)
    ax[1].plot([x[0] for x in p], [x[2] for x in p], marker="o", ms=3, color=c, ls=ls)
p = pts("p2_nm")
ax[0].plot([x[0] for x in p], [x[1] for x in p], marker="s", ms=4, color="k", ls="", label="P2 2:4")
ax[1].plot([x[0] for x in p], [x[2] for x in p], marker="s", ms=4, color="k", ls="")
ax[0].plot([3087], [16.11], marker="*", ms=7, color="C5", ls="", label="FP16")
ax[1].plot([3087], [0], marker="*", ms=7, color="C5", ls="")
ax[0].set(yscale="log", xlabel="total packed model bytes (MB)", ylabel="WikiText-2 PPL")
ax[1].set(xlabel="total packed model bytes (MB)", ylabel=r"paired $\Delta$HS$_n$ (pp)")
ax[0].legend(ncol=2, loc="upper right")
fig.tight_layout()
save(fig, "t1_quality")

# ---- Task 1: sensitivity and allocation maps
PRJ = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def grid(d):
    g = np.zeros((7, 28))
    for n, v in d.items():
        i = int(n.split(".")[2])
        g[PRJ.index(n.split(".")[-1]), i] = v
    return g


p3 = json.load(open(O / "task1/alloc/p3_s50.json"))
q3 = json.load(open(O / "task1/alloc/q3_int4.json"))
fig, ax = plt.subplots(1, 3, figsize=(W, 1.45))
for a_, g, t, cm in [(ax[0], grid(p3["sensitivity"]), "OWL outlier ratio (50%)", "magma"), (ax[1], grid(p3["fracs"]), "P3 sparsity, global 50%", "coolwarm"),
                     (ax[2], grid(q3["bits"]), "Q3 bits, INT4 budget", "viridis")]:
    im = a_.imshow(g, aspect="auto", cmap=cm, interpolation="nearest")
    a_.set_title(t)
    a_.set_xlabel("block")
    a_.set_yticks(range(7))
    a_.set_yticklabels([p[:-5] if i == 0 else p[:-5] for i, p in enumerate(PRJ)] if a_ is ax[0] else [])
    fig.colorbar(im, ax=a_, fraction=0.05, pad=0.02)
fig.tight_layout()
save(fig, "t1_maps")

# ---- Task 2 Part A: FP16 latency and memory
rows = jl(O / "task2/part_a/bench.jsonl")
lens = [256, 512, 1024, 2048, 4096, 8192]
meths = [("dense", "dense"), ("tiled_128", "tiled (Python)"), ("sdpa_default", "SDPA default"), ("sdpa_math", "SDPA math")]


def series(m, mode, key, dt="float16"):
    xs, ys = [], []
    for L in lens:
        r = [x for x in rows if x["dtype"] == dt and x["mode"] == mode and x["L"] == L and x["method"] == m and x["status"] == "ok"]
        if r:
            xs.append(L)
            ys.append(r[0]["latency"]["median"] if key == "lat" else r[0]["peak_allocated_incremental"] / 1e6)
    return xs, ys


fig, ax = plt.subplots(1, 3, figsize=(W, 1.5))
for i, (mode, key, yl) in enumerate([("forward", "lat", "forward latency (ms)"), ("forward_backward", "lat", "fwd+bwd latency (ms)"),
                                     ("forward_backward", "mem", "fwd+bwd memory (MB)")]):
    for m, lab in meths:
        x, y = series(m, mode, key)
        ax[i].plot(x, y, marker="o", ms=2.5, label=lab)
    ax[i].set(xscale="log", yscale="log", xlabel="sequence length $L$", ylabel=yl)
handles, labels = ax[0].get_legend_handles_labels()
fig.legend(handles, labels, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.08), fontsize=6)
fig.tight_layout()
save(fig, "t2_attention_ops")

# ---- Task 2 Part B: dev learning curves and distance bins (K=16 models)
names = [("dense_k16_mixed", "dense (mixed)", "C0"), ("window_k16_near", "window (near)", "C1"), ("window_k16_mixed", "window (mixed)", "C3"),
         ("linear_k16_mixed", "linear (mixed)", "C2"), ("dilated_k16_mixed", "dilated (mixed)", "C4"), ("topk_k16_mixed", "top-k (mixed)", "C5")]
fig, ax = plt.subplots(1, 2, figsize=(W, 1.55))
handles = []
for r, lab, c in names:
    cur = []
    for s_ in (6304, 6305, 6306):
        ev = jl(O / f"task2/part_b/runs/{r}_s{s_}/dev_evals.jsonl")
        cur.append([e["mixed"]["acc"] for e in ev])
        steps = [e["step"] for e in ev]
        if r == "linear_k16_mixed":
            ax[0].plot(steps, cur[-1], color=c, lw=0.8, alpha=0.8)
    if r != "linear_k16_mixed":
        h, = ax[0].plot(steps, np.mean(cur, 0), color=c, marker="o", ms=2.5, label=lab)
    else:
        h, = ax[0].plot([], [], color=c, label=lab + " (3 seeds)")
    handles.append(h)
ax[0].set(xlabel="optimizer update", ylabel="dev accuracy")
bins = ["[0,32)", "[32,64)", "[64,128)", "[128,256)"]
w = 0.13
for i, (r, lab, c) in enumerate(names):
    v = np.mean([[json.load(open(O / f"task2/part_b/runs/{r}_s{s_}/test.json"))["trained"]["k16_mixed"]["bins"][b_] for b_ in bins] for s_ in (6304, 6305, 6306)], 0)
    ax[1].bar(np.arange(4) + (i - 2.5) * w, v, w, color=c)
ax[1].set(xticks=range(4), xticklabels=bins, xlabel="source-query distance", ylabel="test accuracy")
ax[1].axhline(1 / 64, color="k", ls=":", lw=0.8)
fig.legend(handles=handles, ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.09), fontsize=5.5, columnspacing=0.8, handlelength=1.5)
fig.tight_layout()
save(fig, "t2_mqar")

# ---- reuse existing figures
for src, dst in [("task1/report/figures/f2_quality_vs_bytes", "t1_quality_vs_bytes"), ("task1/report/figures/f3_p3_sensitivity_allocation_s50", "t1_p3_map"),
                 ("task1/report/figures/f5_q3_sensitivity_bits_int4", "t1_q3_map"), ("task1/report/figures/f7_calibration_vs_heldout", "t1_calib_vs_heldout"),
                 ("task1/report/figures/f6_rq1_magnitude_activation", "t1_rq1"), ("task2/report/figures/b3_distance_load_heatmaps", "t2_heatmaps"),
                 ("task2/report/figures/b1_learning_curves", "t2_curves"), ("task2/report/figures/a1_error_vs_length", "t2_errors"),
                 ("task2/report/figures/c3_retention_masks", "t2_masks"), ("task2/report/figures/b4_inference_sweep", "t2_sweep"),
                 ("task3/report/figures/x1_bank_cross_matrix", "t3_bank_matrix"), ("task3/report/figures/sp1_time_decomposition_speedup", "t3_decomp"),
                 ("task3/report/figures/d1_distillation_curves", "t3_distill"), ("task3/report/figures/sp2_expected_vs_empirical_acceptance", "t3_expected"),
                 ("task3/report/figures/s1_toy_joint", "t3_toy")]:
    shutil.copy(O / f"{src}.pdf", OUT / f"{dst}.pdf")
print(sorted(p.name for p in OUT.iterdir()))
