import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..common import plots
from ..common.io import exists, load_json, load_jsonl
from ..common.paths import out_file
from ..common.stats import paired_mean_diff
from . import mqar
from .part_b import B_, KS, run_dir
from .part_c import C_, METHODS


def R(*p):
    return out_file("task2", "report", *p)


def part_a():
    p = out_file("task2", "part_a", "correctness.jsonl")
    if exists(p):
        rows = []
        for r in load_jsonl(p):
            rows.append(dict(dtype=r["dtype"], L=r["L"], method=r["method"], status=r.get("status"), out_max_abs=r.get("out", {}).get("max_abs"),
                             out_rel=r.get("out", {}).get("rel_fro"), out_rel_fp64=r.get("out_vs_fp64", {}).get("rel_fro"),
                             grad_q_rel=r.get("grad", {}).get("q", {}).get("rel_fro"), grad_k_rel=r.get("grad", {}).get("k", {}).get("rel_fro"),
                             grad_v_rel=r.get("grad", {}).get("v", {}).get("rel_fro"), causality=r.get("causality_max_abs")))
        df = pd.DataFrame(rows)
        plots.table(df, R("tables", "a1_correctness"))
        ok = df[df.status == "ok"]
        fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
        for (m, dt), s in ok.groupby(["method", "dtype"]):
            axs[0].plot(s.L, s.out_rel, "o-", label=f"{m} {dt}")
            if s.grad_q_rel.notna().any():
                axs[1].plot(s.L, s.grad_q_rel, "o-", label=f"{m} {dt}")
        for ax, t in zip(axs, ["output", "dQ"]):
            ax.set(xscale="log", yscale="log", xlabel="sequence length L", ylabel=f"relative {t} error vs dense FP32", title=f"{t} error (B=2,H=4,d=64)")
        axs[0].legend(fontsize=6, ncol=2)
        plots.save(fig, R("figures", "a1_error_vs_length"))
    p = out_file("task2", "part_a", "bench.jsonl")
    if exists(p):
        rows = [dict(dtype=r["dtype"], L=r["L"], method=r["method"], mode=r["mode"], status=r["status"], dispatched=r.get("dispatched"),
                     median_ms=r.get("latency", {}).get("median"), p25=r.get("latency", {}).get("p25"), p75=r.get("latency", {}).get("p75"),
                     peak_alloc_MB=(r.get("peak_allocated_incremental") or np.nan) / 1e6, peak_reserved_MB=(r.get("peak_reserved") or np.nan) / 1e6,
                     error=r.get("error", "")[:80]) for r in load_jsonl(p)]
        df = pd.DataFrame(rows)
        plots.table(df, R("tables", "a2_benchmark"))
        piv = df.pivot_table(index=["method", "dtype"], columns="mode", values="status", aggfunc=lambda x: ",".join(sorted(set(x)))).reset_index()
        plots.table(piv, R("tables", "a3_backend_support"))
        fig, axs = plt.subplots(2, 2, figsize=(12, 7))
        for j, dt in enumerate(sorted(df.dtype.unique())):
            for (m, mode), s in df[(df.dtype == dt) & (df.status == "ok")].groupby(["method", "mode"]):
                ax = axs[0, j]
                ax.errorbar(s.L, s.median_ms, yerr=[s.median_ms - s.p25, s.p75 - s.median_ms], fmt="o-" if mode == "forward" else "s--",
                            label=f"{m} {mode}", ms=3)
                axs[1, j].plot(s.L, s.peak_alloc_MB, "o-" if mode == "forward" else "s--", label=f"{m} {mode}", ms=3)
            axs[0, j].set(xscale="log", yscale="log", xlabel="L", ylabel="latency (ms, median, IQR)", title=f"{dt}: 10 warmed reps")
            axs[1, j].set(xscale="log", yscale="log", xlabel="L", ylabel="peak allocated increment (MB)")
        axs[0, 0].legend(fontsize=5, ncol=2)
        plots.save(fig, R("figures", "a2_latency_memory"))
    p = out_file("task2", "part_a", "tiles_edges.json")
    if exists(p):
        d = load_json(p)
        plots.table(pd.DataFrame([dict(dtype=t["dtype"], L=t["L"], tile=t["tile"], out_rel=t["out"]["rel_fro"], dq_rel=t["grad"]["q"]["rel_fro"],
                                       tile_bytes=t["tile_bytes"], dense_score_bytes=t["dense_score_bytes"]) for t in d["tiles"]]), R("tables", "a4_tiles"))
        rows = []
        for e in d["edges"]:
            for k, v in e.items():
                if isinstance(v, dict):
                    rows.append(dict(case=e["case"], dtype=e["dtype"], method=k, **{x: v.get(x) for x in ["finite", "rel_fro", "max_abs", "row_finite", "row_max_abs", "status"]}))
        plots.table(pd.DataFrame(rows), R("tables", "a5_edge_cases"))


def _runs(cfg):
    return cfg["part_b"]["runs"]


def part_b(cfg):
    b = cfg["part_b"]
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
    rows = []
    for run in _runs(cfg):
        curves, tests = [], []
        for s in b["seeds"]:
            d = run_dir(run["name"], s)
            if exists(d / "curve.jsonl"):
                curves.append(pd.DataFrame(load_jsonl(d / "curve.jsonl")))
            if exists(d / "test.json"):
                tests.append(load_json(d / "test.json"))
        if curves:
            c = pd.concat(curves).groupby("step").agg(loss=("loss", "mean"), acc=("acc", "mean"), lo=("acc", "min"), hi=("acc", "max")).reset_index()
            axs[0].plot(c.step, c.loss.rolling(10, min_periods=1).mean(), label=run["name"])
            axs[1].plot(c.step, c.acc.rolling(10, min_periods=1).mean(), label=run["name"])
        for t in tests:
            for tag in t:
                if tag not in ("trained", "test_time_window"):
                    continue
                for key, r in t[tag].items():
                    rows.append(dict(run=run["name"], attn=run["attn"], trained_k=run["k"], trained_regime=run["regime"], eval=tag, seed=t["seed"],
                                     test_set=key, acc=r["acc"], loss=r["loss"], params=t["params"], chance_label=1 / 64, chance_in_example=r["chance_in_example"],
                                     **{f"bin{k}": v for k, v in r["bins"].items()}))
    axs[0].set(xlabel="optimizer update", ylabel="train CE (query positions)", yscale="log")
    axs[1].set(xlabel="optimizer update", ylabel="train query accuracy")
    axs[1].axhline(1 / 64, color="k", ls=":", lw=0.8)
    axs[0].legend(fontsize=5, ncol=2)
    plots.save(fig, R("figures", "b1_learning_curves"))
    dev_rows = []
    for run in _runs(cfg):
        for s in b["seeds"]:
            p = run_dir(run["name"], s) / "dev_evals.jsonl"
            if exists(p):
                for r in load_jsonl(p):
                    dev_rows.append(dict(run=run["name"], seed=s, step=r["step"], **{reg: r[reg]["acc"] for reg in mqar.REGIMES}))
    if dev_rows:
        dd = pd.DataFrame(dev_rows)
        plots.table(dd, R("tables", "b2_dev_checkpoints"))
        fig, axs = plt.subplots(1, 3, figsize=(13, 3.4), sharey=True)
        for ax, reg in zip(axs, mqar.REGIMES):
            for run, s in dd.groupby("run"):
                g = s.groupby("step")[reg].agg(["mean", "min", "max"]).reset_index()
                ax.plot(g.step, g["mean"], "o-", ms=3, label=run)
                ax.fill_between(g.step, g["min"], g["max"], alpha=0.15)
            ax.set(title=f"dev {reg} (trained K)", xlabel="update", ylabel="accuracy")
        axs[0].legend(fontsize=5)
        plots.save(fig, R("figures", "b2_dev_checkpoint_curves"))
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(R("tables", "b_all_test.csv"), index=False)
    agg = df.groupby(["run", "attn", "trained_k", "trained_regime", "eval", "test_set"]).agg(acc_mean=("acc", "mean"), acc_std=("acc", "std"), n_seeds=("seed", "nunique"),
                                                                                           chance_label=("chance_label", "first"), chance_in_example=("chance_in_example", "first")).reset_index()
    plots.table(agg, R("tables", "b3_test_accuracy"))
    main = agg[(agg["eval"] == "trained") & (agg.apply(lambda r: r.test_set.startswith(f"k{r.trained_k}_"), axis=1))]
    plots.table(main.pivot_table(index="run", columns="test_set", values="acc_mean").reset_index(), R("tables", "b4_near_far_mixed_trained_k"))
    ctrl = agg[agg.test_set.str.startswith("k16_") & agg.run.isin(["dense_k16_mixed", "dense_k16_near", "window_k16_mixed", "window_k16_near"])]
    plots.table(ctrl, R("tables", "b5_mask_controls"))
    bins = [c for c in df.columns if c.startswith("bin")]
    runs = [r["name"] for r in _runs(cfg)]
    fig, axs = plt.subplots(int(np.ceil(len(runs) / 4)), 4, figsize=(15, 2.6 * int(np.ceil(len(runs) / 4))))
    for ax, rn in zip(axs.flat, runs):
        s = df[(df.run == rn) & (df["eval"] == "trained") & df.test_set.str.endswith("_mixed")]
        if not len(s):
            ax.axis("off")
            continue
        g = s.groupby("test_set")[bins].mean()
        g = g.reindex([f"k{k}_mixed" for k in KS])
        im = ax.imshow(g.values.astype(float), vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(bins)), [x[3:] for x in bins], fontsize=6)
        ax.set_yticks(range(len(KS)), [f"K={k}" for k in KS])
        tk = next(r["k"] for r in _runs(cfg) if r["name"] == rn)
        ax.set_title(f"{rn} (trained K={tk})", fontsize=8)
    for ax in list(axs.flat)[len(runs):]:
        ax.axis("off")
    fig.colorbar(im, ax=axs, fraction=0.02)
    fig.suptitle("Accuracy by source-query distance bin and number of pairs (mixed test sets, mean over seeds)")
    plots.save(fig, R("figures", "b3_distance_load_heatmaps"))
    pc = B_("pair_counts.json")
    if exists(pc):
        d = load_json(pc)
        plots.table(pd.DataFrame([dict(mechanism=k, **{x: str(y) for x, y in v.items()}) for k, v in d.items() if isinstance(v, dict)]), R("tables", "b6_theoretical_costs"))
    tt = B_("train_throughput.json")
    if exists(tt):
        d = load_json(tt)
        plots.table(pd.DataFrame([dict(mechanism=k, train_step_ms=v["train_step"]["median"], forward_ms=v["forward"]["median"],
                                       peak_alloc_MB=v["peak_allocated"] / 1e6, params=v["params"]) for k, v in d.items()]), R("tables", "b7_measured_training_cost"))
    sw = B_("sweep.jsonl")
    if exists(sw):
        s = pd.DataFrame(load_jsonl(sw))
        s["median_ms"] = s.latency.map(lambda x: x["median"] if isinstance(x, dict) else np.nan)
        fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
        for k, g in s[s.status == "ok"].groupby("kind"):
            axs[0].plot(g["T"], g.median_ms, "o-", label=k)
            axs[1].plot(g["T"], g.peak_allocated_incremental / 1e6, "o-", label=k)
        axs[0].set(xscale="log", yscale="log", xlabel="T", ylabel="forward latency (ms)")
        axs[1].set(xscale="log", yscale="log", xlabel="T", ylabel="peak allocated increment (MB)")
        axs[0].legend(fontsize=7)
        plots.save(fig, R("figures", "b4_inference_sweep"))
        plots.table(s.drop(columns=["latency"]), R("tables", "b8_inference_sweep"))
    iv, base = b["intervention"], b["intervention_baseline"]
    sub = agg[(agg["eval"] == "trained") & agg.run.isin([iv, base, "window_k16_mixed", "linear_k16_mixed", "dilated_k16_mixed"]) & agg.test_set.str.startswith("k16_")]
    if len(sub):
        t = sub.pivot_table(index="run", columns="test_set", values=["acc_mean", "acc_std"]).reset_index()
        t.columns = ["_".join([c for c in col if c]) for col in t.columns]
        t["prediction"] = [b["intervention_prediction"] if r == iv else "" for r in t["run"]]
        plots.table(t, R("tables", "b9_intervention"))


def _c_rows():
    rows = [r for f in sorted(glob.glob(str(C_("results_shard*.jsonl")))) for r in load_jsonl(f)]
    flat = []
    for r in rows:
        for m, v in r["methods"].items():
            flat.append(dict(id=r["id"], length=r["length"], position=r["position"], distractors=r["distractors"], ctx_tokens=r["ctx_tokens"],
                             prefill_ms=r["prefill_ms"], scoring_ms=r["scoring_ms"], method=m, ref_correct=r["methods"]["fp16"]["correct"],
                             **{k: v.get(k) for k in ["correct", "answer_nll", "kl_post_prefill", "kl_teacher_forced", "first_token_agrees", "evidence_retained",
                                                      "evidence_retained_any_head", "bytes", "budget_bytes", "fraction_fp16_bytes", "packed_actual", "within_budget",
                                                      "recon_k", "recon_v", "compress_ms", "suffix_ms", "decode_ms_per_token", "peak_allocated",
                                                      "decode_component_bytes", "total_live_bytes", "positions"]}))
    return rows, pd.DataFrame(flat)


def part_c(cfg):
    rows, df = _c_rows()
    if not len(df):
        return
    df.to_csv(R("tables", "c_all_prompts.csv"), index=False)
    main = df.groupby("method").agg(n=("id", "nunique"), exact_match=("correct", "mean"), answer_nll=("answer_nll", "mean"),
                                    kl_post_prefill=("kl_post_prefill", "mean"), kl_teacher_forced=("kl_teacher_forced", "mean"),
                                    evidence_retained=("evidence_retained", "mean"), packed_MB=("bytes", lambda x: x.mean() / 1e6),
                                    budget_MB=("budget_bytes", lambda x: x.mean() / 1e6), fraction_fp16=("fraction_fp16_bytes", "mean"),
                                    within_budget=("within_budget", "mean"), recon_k=("recon_k", "mean"), recon_v=("recon_v", "mean")).reindex(METHODS).reset_index()
    cond = df[df.ref_correct == 1].groupby("method")["correct"].mean().reindex(METHODS)
    main["acc_given_ref_correct"] = cond.values
    plots.table(main, R("tables", "c1_matched_budget"))
    for fac in ["length", "position", "distractors"]:
        t = df.pivot_table(index="method", columns=fac, values="correct", aggfunc="mean").reindex(METHODS).reset_index()
        plots.table(t, R("tables", f"c2_breakdown_{fac}"))
    cell = df.pivot_table(index=["length", "position", "distractors"], columns="method", values="correct", aggfunc="mean")[METHODS].reset_index()
    plots.table(cell, R("tables", "c3_cells"))
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.4))
    for ax, fac in zip(axs, ["length", "position", "distractors"]):
        t = df.pivot_table(index=fac, columns="method", values="correct", aggfunc="mean")[METHODS]
        t.plot(kind="bar", ax=ax, legend=fac == "length")
        ax.set(ylabel="exact match", title=f"by {fac} (10 prompts per cell)")
    plots.save(fig, R("figures", "c1_breakdown"))
    n = cfg["part_c"]["bootstrap"]
    piv = df.pivot_table(index="id", columns="method", values="correct")
    comps = [("sink_recent", "qa_evict"), ("int4_token", "int4_channel_k"), ("qa_evict", "hybrid"), ("int4_channel_k", "hybrid"), ("sink_recent", "int4_channel_k")]
    comps += [("fp16", m) for m in METHODS[1:]]
    ci = []
    for a, b in comps:
        if a in piv and b in piv:
            r = paired_mean_diff(piv[a].values, piv[b].values, n)
            ci.append(dict(comparison=f"{b} - {a}", diff_pp=100 * r["point"], lo_pp=100 * r["lo"], hi_pp=100 * r["hi"], p=r["p_two_sided"], n_prompts=r["n_items"]))
    ci = pd.DataFrame(ci)
    plots.table(ci, R("tables", "c4_bootstrap"))
    fig, ax = plt.subplots(figsize=(6, 0.4 * len(ci) + 1))
    y = np.arange(len(ci))
    ax.errorbar(ci.diff_pp, y, xerr=[ci.diff_pp - ci.lo_pp, ci.hi_pp - ci.diff_pp], fmt="o")
    ax.set_yticks(y, ci.comparison)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel(f"exact-match difference (pp), paired bootstrap {n} resamples")
    plots.save(fig, R("figures", "c2_bootstrap"))
    sysd = df.groupby("method").agg(prefill_ms=("prefill_ms", "mean"), scoring_ms=("scoring_ms", "mean"), compress_ms=("compress_ms", "mean"),
                                    suffix_ms=("suffix_ms", "mean"), decode_ms_tok=("decode_ms_per_token", "mean"), packed_MB=("bytes", lambda x: x.mean() / 1e6),
                                    actual_packed_MB=("packed_actual", lambda x: x.mean() / 1e6), decode_component_MB=("decode_component_bytes", lambda x: x.mean() / 1e6),
                                    peak_alloc_MB=("peak_allocated", lambda x: x.mean() / 1e6)).reindex(METHODS).reset_index()
    plots.table(sysd, R("tables", "c5_systems"))
    rk = df[df.method.isin(["int4_token", "int4_channel_k", "hybrid"])].groupby("method")[["recon_k", "recon_v"]].mean().reset_index()
    plots.table(rk, R("tables", "c6_reconstruction"))
    bp = C_("bench_pack.json")
    if exists(bp):
        d = load_json(bp)
        t = [dict(batch=r["batch"], L=r["L"], encode_chk_ms=r["channel_k"]["encode"]["median"], decode_chk_ms=r["channel_k"]["decode"]["median"],
                  encode_tok_ms=r["token"]["encode"]["median"], decode_tok_ms=r["token"]["decode"]["median"], serialized_MB=r["channel_k"]["serialized_bytes"] / 1e6,
                  formula_MB=r["channel_k"]["formula_bytes"] / 1e6, fp16_MB=r["fp16_bytes"] / 1e6, step_fp16_ms=r["decode_step_fp16"]["median"],
                  step_unpack_ms=r["decode_step_unpack"]["median"], peak_fp16_MB=r["decode_step_fp16_peak"] / 1e6, peak_unpack_MB=r["decode_step_unpack_peak"] / 1e6)
             for r in d["rows"]]
        plots.table(pd.DataFrame(t), R("tables", "c7_pack_benchmark"))
    v = C_("validate.json")
    if exists(v):
        plots.table(pd.DataFrame(load_json(v)["rows"]), R("tables", "c0_validation"))
    aligned = [r for r in rows if "kept" in r][: cfg["part_c"]["aligned_cases"]]
    al = []
    for r in aligned:
        for m, x in r["methods"].items():
            al.append(dict(id=r["id"], answer=r["answer"], method=m, output=x["text"].replace("\n", " ")[:60], correct=x["correct"],
                           evidence_retained=x["evidence_retained"]))
    if al:
        plots.table(pd.DataFrame(al), R("tables", "c8_aligned_generations"))
        fig, axs = plt.subplots(len(aligned), 1, figsize=(11, 1.2 * len(aligned) + 1), squeeze=False)
        for ax, r in zip(axs[:, 0], aligned):
            L = r["ctx_tokens"]
            for j, m in enumerate(["sink_recent", "qa_evict", "hybrid"]):
                if m in r["kept"]:
                    layer = sorted(r["kept"][m], key=int)[len(r["kept"][m]) // 2]
                    for h, idx in enumerate(r["kept"][m][layer]):
                        ax.scatter(idx, np.full(len(idx), j + 0.15 * h), s=0.3)
            ev = r["evidence_positions"]
            if ev:
                ax.axvspan(min(ev), max(ev), color="red", alpha=0.2)
            ax.set_yticks(range(3), ["sink+recent", "question-aware", "hybrid FP16"])
            ax.set_xlim(0, L)
            ax.set_title(f"{r['id']} (layer {layer}, retained FP16 positions per KV head; red = gold evidence)", fontsize=8)
        plots.save(fig, R("figures", "c3_retention_masks"))


def report(cfg):
    plots.setup()
    part_a()
    part_b(cfg)
    part_c(cfg)
