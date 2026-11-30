import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..common import plots
from ..common.io import exists, load_json, load_jsonl, save_json
from ..common.stats import paired_mean_diff, paired_ppl_diff
from .conditions import CONDS, T1f
from .eligible import PROJS

LABEL = {"magnitude": "P1 magnitude", "wanda": "P2 Wanda", "nonuniform": "P3 nonuniform Wanda", "wanda_nm": "P2 Wanda 2:4",
         "rtn": "Q1 RTN", "awq": "Q2 AWQ", "mixed": "Q3 mixed AWQ", "dense": "FP16 baseline"}


def _cond_dir(c):
    return T1f("conditions", c, "x").parent


def _load(c, f):
    p = _cond_dir(c) / f
    if not exists(p):
        return None
    return load_jsonl(p) if f.endswith(".jsonl") else load_json(p)


def _rpt(*p):
    return T1f("report", *p)


def summaries():
    rows = []
    for c in CONDS:
        s = _load(c, "summary.json")
        if s:
            s["label"] = LABEL[s["kind"]]
            rows.append(s)
    return pd.DataFrame(rows)


def _hs_paired(a, b):
    ra, rb = _load(a, "hellaswag.jsonl"), _load(b, "hellaswag.jsonl")
    if not ra or not rb:
        return None
    da = {r["id"]: r for r in ra}
    ids = [r["id"] for r in rb if r["id"] in da]
    return ids, [da[i] for i in ids], [r for r in rb if r["id"] in da]


def paired(a, b, n_boot):
    out = {}
    for key in ["ppl_wikitext", "ppl_c4"]:
        ra, rb = _load(a, f"{key}.jsonl"), _load(b, f"{key}.jsonl")
        if ra and rb:
            out[key] = paired_ppl_diff([r["nll_sum"] for r in ra], [r["n_tokens"] for r in ra], [r["nll_sum"] for r in rb],
                                       [r["n_tokens"] for r in rb], n_boot)
    hs = _hs_paired(a, b)
    if hs:
        ids, ra, rb = hs
        out["hs_acc"] = paired_mean_diff([r["correct"] for r in ra], [r["correct"] for r in rb], n_boot)
        out["hs_acc_norm"] = paired_mean_diff([r["correct_norm"] for r in ra], [r["correct_norm"] for r in rb], n_boot)
        out["hs_n"] = len(ids)
    return out


def main_table(df, n_boot):
    rows = []
    for _, r in df.iterrows():
        d = paired("baseline", r["cond"], n_boot) if r["cond"] != "baseline" else {}
        rows.append(dict(
            condition=r["cond"], method=r["label"], target=r.get("s", np.nan) if r["kind"] not in ("rtn", "awq", "mixed") else np.nan,
            bits=r.get("bits", np.nan) if r["kind"] in ("rtn", "awq") else (r.get("budget") if r["kind"] == "mixed" else np.nan),
            sparsity=r["sparsity"], nominal_bits=r["nominal_bits"], total_MB=r["total_bytes"] / 1e6,
            ppl_wikitext=r["ppl_wikitext"], d_ppl_wikitext=d.get("ppl_wikitext", {}).get("ppl", {}).get("point", 0.0),
            ppl_c4=r["ppl_c4"], d_ppl_c4=d.get("ppl_c4", {}).get("ppl", {}).get("point", 0.0),
            hs_n=r["hs_n"], hs_acc=r["hs_acc"], hs_acc_norm=r["hs_acc_norm"],
            d_acc_norm_pp=100 * d.get("hs_acc_norm", {}).get("point", 0.0), dev_nll=r["dev_nll"], calib_err=r["calib_error"],
            compress_s=r["compression_seconds"],
        ))
    t = pd.DataFrame(rows)
    plots.table(t, _rpt("tables", "t1_main_summary"))
    return t


def _stale_inputs_bytes(res, base):
    """cmd_resources reuses one Ctx, so after the first Wanda condition the cached calibration activations
    (128x512x1536 FP16, ~201 MB) stay on the GPU. Remove that constant from allocated/peak memory."""
    d = res["decode"]["memory"]["allocated"] - base["decode"]["memory"]["allocated"]
    return d if 1.5e8 < d < 2.5e8 else 0


def resource_table(df):
    base = _load("baseline", "resources.json")
    rows = []
    for _, r in df.iterrows():
        res = _load(r["cond"], "resources.json")
        meta = _load(r["cond"], "meta.json")
        if res is None or meta is None:
            continue
        st = meta["storage"]
        dense = meta["storage_dense"]["total_bytes"]
        off = _stale_inputs_bytes(res, base) if base else 0
        row = dict(condition=r["cond"], nonzero=meta["nonzero"]["nonzero"], sparsity=meta["nonzero"]["sparsity"],
                   nominal_bits=st["nominal_bits_per_eligible"], storage_kind=st["kind"], stored_MB=st["total_bytes"] / 1e6,
                   dense_MB=dense / 1e6, theoretical_ratio=st["total_bytes"] / dense, serialized_MB=meta.get("serialized_bytes", np.nan) / 1e6,
                   compress_s=meta["compression_seconds"], awq_search_s=meta.get("awq", {}).get("search_seconds", np.nan))
        for L in [k for k in res if k.startswith("prefill_")]:
            row[f"{L}_ms"] = res[L]["latency"]["median"]
            row[f"{L}_peak_MB"] = (res[L]["memory"]["peak_allocated"] - off) / 1e6
            if base:
                row[f"{L}_speedup"] = base[L]["latency"]["median"] / res[L]["latency"]["median"]
        row["decode_ms_tok"] = res["decode"]["per_token"]["median"]
        row["decode_peak_MB"] = (res["decode"]["memory"]["peak_allocated"] - off) / 1e6
        if base:
            row["decode_speedup"] = base["decode"]["per_token"]["median"] / res["decode"]["per_token"]["median"]
            row["measured_mem_ratio"] = (res["decode"]["memory"]["peak_allocated"] - off) / base["decode"]["memory"]["peak_allocated"]
        rows.append(row)
    t = pd.DataFrame(rows)
    if len(t):
        plots.table(t, _rpt("tables", "t2_resources"))
    return t


def budget_checks():
    rows = []
    for s in [50, 75]:
        a, b = _load(f"p3_s{s}", "meta.json"), _load(f"p2_s{s}", "meta.json")
        if a and b:
            rows.append(dict(check=f"P3 vs P2 zeros at {s}%", p3=a["nonzero"]["numel"] - a["nonzero"]["nonzero"], reference=b["nonzero"]["numel"] - b["nonzero"]["nonzero"],
                             equal=(a["nonzero"]["numel"] - a["nonzero"]["nonzero"]) == (b["nonzero"]["numel"] - b["nonzero"]["nonzero"])))
    for bud, b in [("int4", 4), ("int3", 3)]:
        a, r = _load(f"q3_{bud}", "meta.json"), _load(f"q2_b{b}", "meta.json")
        if a and r:
            rows.append(dict(check=f"Q3 {bud} packed bytes <= Q2 INT{b}", p3=a["storage"]["total_bytes"], reference=r["storage"]["total_bytes"],
                             equal=a["storage"]["total_bytes"] <= r["storage"]["total_bytes"]))
    t = pd.DataFrame(rows)
    if len(t):
        plots.table(t, _rpt("tables", "t3_budget_checks"))
    return t


def bootstrap_table(n_boot):
    rows = []
    for a, b in [("p2_s50", "p3_s50"), ("p2_s75", "p3_s75"), ("q2_b4", "q3_int4"), ("q2_b3", "q3_int3"), ("p2_s50", "p2_nm24"), ("q1_b4", "q2_b4"), ("q1_b3", "q2_b3"), ("p1_s50", "p2_s50")]:
        if not (_load(a, "summary.json") and _load(b, "summary.json")):
            continue
        d = paired(a, b, n_boot)
        for k, v in d.items():
            if k == "hs_n":
                continue
            core = v["ppl"] if k.startswith("ppl") else v
            rows.append(dict(comparison=f"{b} - {a}", metric=k, diff=core["point"] * (100 if k.startswith("hs") else 1), lo=core["lo"] * (100 if k.startswith("hs") else 1),
                             hi=core["hi"] * (100 if k.startswith("hs") else 1), unit="pp" if k.startswith("hs") else "PPL", n=v.get("n_items", v.get("n_windows", d.get("hs_n")))))
    t = pd.DataFrame(rows)
    if len(t):
        plots.table(t, _rpt("tables", "t4_bootstrap"))
        save_json(_rpt("tables", "t4_bootstrap_raw.json"), t.to_dict("records"))
    return t


def selection_table():
    rows = []
    for f in sorted(glob.glob(str(T1f("alloc", "candidates", "*.json")))):
        c = load_json(f)
        rows.append(dict(candidate=c["tag"], measure=c.get("measure", "uniform"), lam=c.get("lam", np.nan), dev_nll=c["dev_nll"],
                         total_bytes=c.get("total_bytes", np.nan), within_budget=c.get("within_budget", True)))
    t = pd.DataFrame(rows)
    if len(t):
        plots.table(t, _rpt("tables", "t5_allocation_selection"))
    return t


def _grid(vals, n_layers):
    g = np.full((len(PROJS), n_layers), np.nan)
    for n, v in vals.items():
        i = int(n.split(".")[2])
        g[PROJS.index(n.split(".")[-1]), i] = v
    return g


def _heat(ax, g, title, cmap="viridis", fmtc="%.2f"):
    im = ax.imshow(g, aspect="auto", cmap=cmap)
    ax.set_yticks(range(len(PROJS)), PROJS)
    ax.set_xlabel("block")
    ax.set_title(title)
    plt.colorbar(im, ax=ax, format=fmtc, fraction=0.025)


def fig_quality(df):
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
    base = df[df.cond == "baseline"].iloc[0] if (df.cond == "baseline").any() else None
    for kind, mk in [("magnitude", "o-"), ("wanda", "s-"), ("nonuniform", "D-"), ("wanda_nm", "^")]:
        sub = df[df.kind == kind].sort_values("sparsity")
        if not len(sub):
            continue
        for ax, key in zip(axs, ["ppl_wikitext", "ppl_c4", "hs_acc_norm"]):
            ax.plot(sub["sparsity"], sub[key], mk, label=LABEL[kind])
    for ax, key, yl in zip(axs, ["ppl_wikitext", "ppl_c4", "hs_acc_norm"], ["WikiText-2 PPL", "C4 val PPL", "HellaSwag acc_norm"]):
        if base is not None:
            ax.axhline(base[key], color="k", ls="--", lw=0.8, label="FP16")
        ax.set_xlabel("eligible-weight sparsity")
        ax.set_ylabel(yl)
        if "PPL" in yl:
            ax.set_yscale("log")
    axs[0].legend()
    fig.suptitle("Pruning: quality vs sparsity (N=50,000 scored tokens per PPL suite; HellaSwag n per condition in Table 1)")
    plots.save(fig, _rpt("figures", "f1_pruning_quality"))


def fig_bytes(df):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for kind, mk in [("rtn", "o-"), ("awq", "s-"), ("mixed", "D"), ("dense", "*")]:
        sub = df[df.kind == kind].sort_values("total_bytes")
        for ax, key in zip(axs, ["ppl_wikitext", "hs_acc_norm"]):
            ax.plot(sub["total_bytes"] / 1e9, sub[key], mk, label=LABEL[kind], ms=8 if kind == "dense" else 5)
    for kind, mk in [("wanda", "x--"), ("magnitude", "+--")]:
        sub = df[df.kind == kind].sort_values("total_bytes")
        for ax, key in zip(axs, ["ppl_wikitext", "hs_acc_norm"]):
            ax.plot(sub["total_bytes"] / 1e9, sub[key], mk, label=LABEL[kind] + " (sparse16 format)", alpha=0.6)
    axs[0].set_yscale("log")
    axs[0].set_ylabel("WikiText-2 PPL")
    axs[1].set_ylabel("HellaSwag acc_norm")
    for ax in axs:
        ax.set_xlabel("total packed model bytes (GB, incl. metadata + FP16 uncompressed)")
    axs[0].legend(fontsize=7)
    plots.save(fig, _rpt("figures", "f2_quality_vs_bytes"))


def fig_p3():
    st = load_json(T1f("stats", "dense_stats.json")) if exists(T1f("stats", "dense_stats.json")) else None
    for s in [50, 75]:
        p = T1f("alloc", f"p3_s{s}.json")
        if not exists(p):
            continue
        a = load_json(p)
        L = max(int(n.split(".")[2]) for n in a["fracs"]) + 1
        fig, axs = plt.subplots(1, 2, figsize=(12, 3.2))
        _heat(axs[0], _grid({n: v for n, v in a["sensitivity"].items()}, L), f"sensitivity ({a['measure']}) at {s}%", "magma", "%.2g")
        _heat(axs[1], _grid(a["fracs"], L), f"P3 sparsity map, global {s}% (lambda={a['lam']})", "coolwarm")
        plots.save(fig, _rpt("figures", f"f3_p3_sensitivity_allocation_s{s}"))
    if st:
        u = st["units"]
        L = max(int(n.split(".")[2]) for n in u) + 1
        fig, axs = plt.subplots(1, 3, figsize=(15, 3.2))
        _heat(axs[0], _grid({n: v["owl_outlier"] for n, v in u.items()}, L), "OWL outlier ratio (score > M x mean)", "magma", "%.2g")
        _heat(axs[1], _grid({n: v["by_sparsity"]["0.5"]["wanda_rel"] for n, v in u.items()}, L), "Wanda relative output error, 50%", "magma", "%.2g")
        _heat(axs[2], _grid({n: v["by_sparsity"]["0.5"]["jaccard"] for n, v in u.items()}, L), "Jaccard(magnitude mask, Wanda mask), 50%", "viridis")
        plots.save(fig, _rpt("figures", "f4_dense_probe_maps"))


def fig_q3():
    for bud in ["int4", "int3"]:
        p = T1f("alloc", f"q3_{bud}.json")
        if not exists(p):
            continue
        a = load_json(p)
        L = max(int(n.split(".")[2]) for n in a["bits"]) + 1
        fig, axs = plt.subplots(1, 3, figsize=(15, 3.2))
        _heat(axs[0], _grid({n: v.get("3", np.nan) for n, v in a["sensitivity"].items()}, L), f"sensitivity ({a['measure']}) at 3 bits", "magma", "%.2g")
        _heat(axs[1], _grid({n: v.get("2", np.nan) for n, v in a["sensitivity"].items()}, L), f"sensitivity ({a['measure']}) at 2 bits", "magma", "%.2g")
        _heat(axs[2], _grid(a["bits"], L), f"Q3 bit map ({bud} budget)", "viridis", "%d")
        plots.save(fig, _rpt("figures", f"f5_q3_sensitivity_bits_{bud}"))


def fig_rq1():
    p = T1f("stats", "dense_stats.json")
    if not exists(p):
        return
    u = load_json(p)["units"]
    sps = sorted(next(iter(u.values()))["by_sparsity"], key=float)
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.4))
    for proj in PROJS:
        vals = [[v["by_sparsity"][s] for n, v in u.items() if n.endswith(proj)] for s in sps]
        axs[0].plot([float(s) for s in sps], [np.mean([x["jaccard"] for x in v]) for v in vals], "o-", label=proj)
        axs[1].plot([float(s) for s in sps], [np.mean([x["mag_rel"] / max(x["wanda_rel"], 1e-12) for x in v]) for v in vals], "o-", label=proj)
    L = max(int(n.split(".")[2]) for n in u) + 1
    for proj in PROJS:
        axs[2].plot(range(L), [u[f"model.layers.{i}.{'self_attn' if proj in PROJS[:4] else 'mlp'}.{proj}"]["act_norm_max_over_median"] for i in range(L)], label=proj)
    axs[0].set(xlabel="sparsity", ylabel="mean Jaccard(mag, Wanda pruned sets)")
    axs[1].set(xlabel="sparsity", ylabel="magnitude / Wanda output error", yscale="log")
    axs[2].set(xlabel="block", ylabel="input-channel norm max/median", yscale="log")
    axs[0].legend(fontsize=7)
    plots.save(fig, _rpt("figures", "f6_rq1_magnitude_activation"))


def fig_calib_vs_heldout(df):
    base = df[df.cond == "baseline"]
    if not len(base):
        return
    b = base.iloc[0]
    sub = df[df.cond != "baseline"]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.4))
    for kind in sub.kind.unique():
        s = sub[sub.kind == kind]
        axs[0].scatter(s["calib_block_error"], s["nll_wikitext"] - b["nll_wikitext"], label=LABEL[kind])
        axs[1].scatter(s["dev_nll"] - b["dev_nll"], s["nll_c4"] - b["nll_c4"], label=LABEL[kind])
        axs[2].scatter(s["dev_nll"] - b["dev_nll"], s["hs_acc_norm"] - b["hs_acc_norm"], label=LABEL[kind])
    axs[0].set(xscale="log", xlabel="mean block relative output error (calibration)", ylabel="WikiText-2 NLL increase")
    axs[1].set(xlabel="dev NLL increase (C4 train dev)", ylabel="C4 val NLL increase")
    axs[2].set(xlabel="dev NLL increase", ylabel="HellaSwag acc_norm change")
    axs[0].legend(fontsize=7)
    plots.save(fig, _rpt("figures", "f7_calibration_vs_heldout"))
    from scipy.stats import spearmanr
    rows = []
    for x in ["calib_error", "calib_block_error", "dev_nll"]:
        for y in ["nll_wikitext", "nll_c4", "hs_acc_norm"]:
            r = spearmanr(sub[x], sub[y])
            rows.append(dict(calibration_metric=x, heldout_metric=y, spearman=r.statistic, p=r.pvalue, n=len(sub)))
    plots.table(pd.DataFrame(rows), _rpt("tables", "t6_calibration_heldout_correlation"))


def fig_calib_layers():
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for c in ["p1_s50", "p2_s50", "p3_s50", "q1_b3", "q2_b3", "q3_int3"]:
        e = _load(c, "calib_error.json")
        if e:
            ax.plot(e["per_block"], label=c)
    ax.set(yscale="log", xlabel="block", ylabel="relative block output error")
    ax.legend(fontsize=7)
    plots.save(fig, _rpt("figures", "f8_calibration_error_by_block"))


def fig_awq():
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.2))
    for b in [8, 4, 3]:
        m = _load(f"q2_b{b}", "meta.json")
        if not m or "awq" not in m:
            continue
        for g, ls in zip(["qkv", "o", "mlp", "down"], ["-", "--", ":", "-."]):
            axs[0].plot([r[g] for r in m["awq"]["ratios"]], ls, label=f"b{b} {g}")
            axs[1].plot([r[g] / max(rt[g], 1e-30) for r, rt in zip(m["awq"]["loss"], m["awq"]["loss_rtn"])], ls, label=f"b{b} {g}")
    axs[0].set(xlabel="block", ylabel="selected alpha")
    axs[1].set(xlabel="block", ylabel="AWQ loss / RTN loss (calibration)", yscale="log")
    axs[0].legend(fontsize=6, ncol=3)
    plots.save(fig, _rpt("figures", "f9_awq_scales"))


def fig_resources(rt):
    if not len(rt):
        return
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.4))
    x = np.arange(len(rt))
    axs[0].bar(x - 0.2, rt["theoretical_ratio"], 0.4, label="stored bytes / dense FP16")
    if "measured_mem_ratio" in rt:
        axs[0].bar(x + 0.2, rt["measured_mem_ratio"], 0.4, label="peak allocated (decode) / baseline")
    axs[0].set_xticks(x, rt["condition"], rotation=70)
    axs[0].legend()
    cols = [c for c in rt.columns if c.endswith("_speedup")]
    for i, c in enumerate(cols):
        axs[1].bar(x + (i - len(cols) / 2) * 0.25, rt[c], 0.25, label=c)
    axs[1].axhline(1, color="k", lw=0.8)
    axs[1].set_xticks(x, rt["condition"], rotation=70)
    axs[1].set_ylabel("measured speedup vs FP16 (dense FP16 kernels)")
    axs[1].legend(fontsize=7)
    plots.save(fig, _rpt("figures", "f10_theoretical_vs_measured"))


def fig_bootstrap(bt):
    if not len(bt):
        return
    fig, axs = plt.subplots(1, 2, figsize=(11, 0.35 * len(bt) / 2 + 2))
    for ax, unit in zip(axs, ["PPL", "pp"]):
        s = bt[bt.unit == unit].reset_index(drop=True)
        y = np.arange(len(s))
        ax.errorbar(s["diff"], y, xerr=[s["diff"] - s["lo"], s["hi"] - s["diff"]], fmt="o")
        ax.set_yticks(y, s["comparison"] + " " + s["metric"])
        ax.axvline(0, color="k", lw=0.8)
        ax.set_xlabel(f"paired difference ({unit}), 95% bootstrap CI")
    plots.save(fig, _rpt("figures", "f11_bootstrap_ci"))


def fig_selection(sel):
    if not len(sel):
        return
    p3 = sel[sel.candidate.str.startswith("p3")]
    if not len(p3):
        return
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
    for ax, s in zip(axs, ["p3_s50", "p3_s75"]):
        sub = p3[p3.candidate.str.startswith(s)]
        uni = sub[sub.measure == "uniform"]
        for m in sub.measure.unique():
            if m == "uniform":
                continue
            q = pd.concat([uni, sub[sub.measure == m]]).sort_values("lam")
            ax.plot(q["lam"], q["dev_nll"], "o-", label=m)
        ax.set(xlabel="lambda", ylabel="dev NLL", title=s)
        ax.legend(fontsize=7)
    plots.save(fig, _rpt("figures", "f12_p3_selection_dev"))


def qualitative(df):
    base = _load("baseline", "hellaswag.jsonl")
    if not base:
        return
    confs = [c for c in ["baseline", "p1_s50", "p2_s50", "p3_s50", "p2_nm24", "q1_b3", "q2_b3", "q3_int3", "p2_s75"] if _load(c, "hellaswag.jsonl")]
    data = {c: {r["id"]: r for r in _load(c, "hellaswag.jsonl")} for c in confs}
    common = [r["id"] for r in base if all(r["id"] in data[c] for c in confs)]
    first = common[:4]
    flips = [i for i in common if data["baseline"][i]["correct_norm"] and any(not data[c][i]["correct_norm"] for c in confs[1:])][:6]
    rows = []
    for i in first + [x for x in flips if x not in first]:
        for c in confs:
            r = data[c][i]
            rows.append(dict(id=i, selection="first IDs" if i in first else "baseline correct, a compressed model wrong", config=c, gold=r["gold"],
                             pred_norm=r["pred_norm"], ll=" ".join(f"{v:.2f}" for v in r["ll"])))
    plots.table(pd.DataFrame(rows), _rpt("tables", "t7_qualitative_hellaswag"))
    cont = []
    for c in confs:
        x = _load(c, "continuations.json")
        if x:
            for k, v in enumerate(x):
                cont.append(dict(prompt_index=k, config=c, continuation=v["continuation"].replace("\n", " ")))
    if cont:
        plots.table(pd.DataFrame(cont), _rpt("tables", "t8_continuations"))


def report(cfg):
    plots.setup()
    df = summaries()
    if not len(df):
        return
    n = cfg["bootstrap"]["n"]
    main_table(df, n)
    rt = resource_table(df)
    budget_checks()
    bt = bootstrap_table(n)
    sel = selection_table()
    fig_quality(df)
    fig_bytes(df)
    fig_p3()
    fig_q3()
    fig_rq1()
    fig_calib_vs_heldout(df)
    fig_calib_layers()
    fig_awq()
    fig_resources(rt)
    fig_bootstrap(bt)
    fig_selection(sel)
    qualitative(df)
    checks = T1f("checks", "baseline_checks.json")
    if exists(checks):
        save_json(_rpt("tables", "baseline_checks.json"), load_json(checks))
    df.to_csv(_rpt("all_conditions.csv"), index=False)
