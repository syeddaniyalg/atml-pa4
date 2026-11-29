import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..common import plots
from ..common.io import exists, load_json, load_jsonl
from ..common.paths import out_file
from ..common.stats import paired_mean_diff, paired_ratio_mean


def R(*p):
    return out_file("task3", "report", *p)


def sampler():
    p = out_file("task3", "spec", "sampler_tests.json")
    if not exists(p):
        return
    d = load_json(p)
    t = d["toy"]
    plots.table(pd.DataFrame([dict(sampler=k, chi2=t[k]["statistic"], df=t[k]["df"], p_value=t[k]["p_value"], rejected_at_0_01=t[k]["rejected"],
                                   min_expected=t[k]["min_expected"], accept_rate=t[k]["accepted"] / t[k]["proposed"]) for k in ["correct", "incorrect_residual_is_p"]]),
                R("tables", "s1_toy_chi2"))
    fig, ax = plt.subplots(figsize=(11, 3.2))
    x = np.arange(len(t["correct"]["sequences"]))
    ax.bar(x - 0.27, t["correct"]["exact"], 0.27, label="exact target joint")
    ax.bar(x, t["correct"]["empirical"], 0.27, label="speculative (positive residual)")
    ax.bar(x + 0.27, t["incorrect_residual_is_p"]["empirical"], 0.27, label="incorrect (residual = p)")
    ax.set_xticks(x, t["correct"]["sequences"], rotation=90, fontsize=7)
    ax.set(ylabel="probability", title=f"length-3 joint sequence probabilities, n={t['n']}, gamma={t['gamma']}")
    ax.legend()
    plots.save(fig, R("figures", "s1_toy_joint"))
    rows = []
    for r in d["real"]:
        for c in r["cache"]:
            rows.append(dict(prompt=r["prompt_id"], split_prefill_max_abs=r["split_prefill_max_abs"], self_spec_accept=r["self_speculation_accept_rate"],
                             eos_ok=r["eos_test"]["ends_with_eos"] and r["eos_test"]["no_token_after_eos"], cap_tokens=r["cap_test"]["n_tokens"], **c))
    plots.table(pd.DataFrame(rows), R("tables", "s2_real_sampler_tests"))


def distill():
    rows, logs = [], []
    for f in glob.glob(str(out_file("task3", "distill", "x").parent / "*" / "summary.json")):
        s = load_json(f)
        mg = out_file("task3", "merged", f"{s['method']}_s{s['seed']}", "merge.json")
        m = load_json(mg) if exists(mg) else {}
        rows.append(dict(method=s["method"], seed=s["seed"], updates=s["updates"], skipped=s["skipped_updates"], math_tokens=s["used"]["math"],
                         short_tokens=s["used"]["short"], presentations=s["presentations"], teacher_pool_s=s["teacher_pool_seconds"], rollout_s=s["rollout_seconds"],
                         teacher_scoring_s=s["teacher_scoring_seconds"], train_s=s["train_seconds"], merge_s=m.get("merge_seconds"),
                         total_s=s["teacher_pool_seconds"] + s["rollout_seconds"] + s["teacher_scoring_seconds"] + s["train_seconds"] + (m.get("merge_seconds") or 0),
                         merged_vs_unmerged_max_abs=m.get("max_abs"), merged_vs_unmerged_kl=m.get("mean_kl"), adapter_params=s["adapter_params"],
                         peak_MB=s["peak_allocated"] / 1e6))
        lg = pd.DataFrame(load_jsonl(f.replace("summary.json", "log.jsonl")))
        lg["run"] = f"{s['method']} s{s['seed']}"
        logs.append(lg)
    if rows:
        df = pd.DataFrame(rows).sort_values(["method", "seed"])
        plots.table(df, R("tables", "d1_distillation_cost"))
        cfgf = glob.glob(str(out_file("task3", "distill", "x").parent / "*" / "config.json"))
        if cfgf:
            c = load_json(cfgf[0])
            plots.table(pd.DataFrame([dict(student_params=c["student_params"], adapter_params=c["adapter_params"],
                                           adapter_fraction=c["adapter_params"] / c["student_params"])]), R("tables", "d2_param_counts"))
    if logs:
        fig, ax = plt.subplots(figsize=(7, 3.4))
        for lg in logs:
            ax.plot(lg.used_math + lg.used_short, lg.kl_per_token.rolling(5, min_periods=1).mean(), label=lg.run.iloc[0])
        ax.set(xlabel="teacher-scored response tokens", ylabel="forward KL per token (rolling 5 updates)")
        ax.legend()
        plots.save(fig, R("figures", "d1_distillation_curves"))


def _bank_frame():
    rows = []
    for f in glob.glob(str(out_file("task3", "bank_metrics", "x").parent / "*.jsonl")):
        for r in load_jsonl(f):
            for j, t in enumerate(r["positions"]):
                rows.append(dict(bank=r["bank"], prompt_id=r["prompt_id"], workload=r["workload"], draft=r["draft"], position=t, span=r["span"][j],
                                 fwd_kl=r["fwd_kl"][j], rev_kl=r["rev_kl"][j], tv=r["tv"][j], accept=r["accept"][j], greedy=r["greedy_agree"][j],
                                 target_logp=r["target_logp_bank_token"][j], target_top=r["target_top"][j], draft_top=r["draft_top"][j]))
    df = pd.DataFrame(rows)
    if len(df):
        df["bin"] = pd.cut(df.position, [0, 16, 32, 64, 10 ** 6], labels=["1-16", "17-32", "33-64", "65+"])
    return df


def alignment(cfg):
    df = _bank_frame()
    if not len(df):
        return None
    m = ["fwd_kl", "rev_kl", "tv", "accept", "greedy"]
    short = df[df.span == "short"]
    t = short.groupby(["bank", "draft"])[m].mean().reset_index()
    t["n_positions"] = short.groupby(["bank", "draft"]).size().values
    plots.table(t, R("tables", "x1_alignment_by_bank"))
    plots.table(short.groupby(["bank", "workload", "draft"])[m].mean().reset_index(), R("tables", "x2_alignment_by_workload"))
    plots.table(df.groupby(["bank", "bin", "draft"], observed=True)[m].mean().reset_index(), R("tables", "x3_alignment_by_position"))
    df["method"] = df.draft.str.replace(r"_s\d+$", "", regex=True)
    disp = short.assign(method=short.draft.str.replace(r"_s\d+$", "", regex=True)).groupby(["bank", "method", "draft"])["accept"].mean().reset_index()
    plots.table(disp.groupby(["bank", "method"])["accept"].agg(["mean", "std", "count"]).reset_index(), R("tables", "x4_seed_dispersion"))
    piv = t.pivot(index="draft", columns="bank", values="accept")
    fig, ax = plt.subplots(figsize=(1.2 * piv.shape[1] + 3, 0.5 * piv.shape[0] + 1.5))
    im = ax.imshow(piv.values, cmap="viridis", aspect="auto")
    ax.set_xticks(range(piv.shape[1]), piv.columns, rotation=40, ha="right")
    ax.set_yticks(range(piv.shape[0]), piv.index)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.values[i, j]:.3f}", ha="center", va="center", color="w", fontsize=7)
    plt.colorbar(im, ax=ax, label="expected one-token acceptance 1-TV")
    ax.set_title("drafts evaluated on every prefix bank (short positions 1-64)")
    plots.save(fig, R("figures", "x1_bank_cross_matrix"))
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.4))
    for d, g in df[df.bank == "target"].groupby("draft"):
        b = g.groupby("bin", observed=True)["accept"].mean()
        axs[0].plot(b.index.astype(str), b.values, "o-", label=d)
    axs[0].set(xlabel="response position bin", ylabel="1-TV on target bank")
    axs[0].legend(fontsize=7)
    for d, g in short[short.bank == "target"].groupby("draft"):
        w = g.groupby("workload")["accept"].mean()
        axs[1].plot(w.index, w.values, "o-", label=d)
    axs[1].set(xlabel="workload", ylabel="1-TV on target bank")
    plots.save(fig, R("figures", "x2_alignment_position_workload"))
    a = df[(df.bank == "target") & (df.draft == "original")]
    b = df[(df.bank == "speculative") & (df.draft == "original")]
    if len(a) and len(b):
        from scipy.stats import ks_2samp
        rows = []
        for key in ["target_logp", "accept"]:
            for bn in ["1-16", "17-32", "33-64", "65+"]:
                x, y = a[a.bin == bn][key].values, b[b.bin == bn][key].values
                if len(x) > 1 and len(y) > 1:
                    r = np.random.default_rng(0)
                    boots = [r.choice(y, len(y)).mean() - r.choice(x, len(x)).mean() for _ in range(2000)]
                    rows.append(dict(statistic=key, bin=bn, target_bank_mean=x.mean(), spec_bank_mean=y.mean(), diff=y.mean() - x.mean(),
                                     lo=np.percentile(boots, 2.5), hi=np.percentile(boots, 97.5), ks_p=ks_2samp(x, y).pvalue, n_target=len(x), n_spec=len(y)))
        plots.table(pd.DataFrame(rows), R("tables", "x5_target_vs_speculative_consistency"))
    try:
        from ..common.models import load_tokenizer
        tok = load_tokenizer(cfg["target"]["name"], cfg["target"]["revision"])
        dis = short[(short.bank == "target") & (short.draft.str.startswith("on_policy") | short.draft.str.startswith("off_policy"))]
        dis = dis[dis.target_top != dis.draft_top].sort_values("tv", ascending=False).head(12)
        dis = dis.assign(target_top_tok=dis.target_top.map(lambda i: tok.decode([int(i)])), draft_top_tok=dis.draft_top.map(lambda i: tok.decode([int(i)])))
        plots.table(dis[["prompt_id", "workload", "draft", "position", "target_top_tok", "draft_top_tok", "tv", "fwd_kl"]], R("tables", "x6_prefix_disagreements"))
    except Exception:
        pass
    return t


def _alpha_break_even(c, v, g):
    f = lambda a: 1 + sum(a ** j for j in range(1, g + 1)) - (g * c + v)
    if f(1.0) <= 0:
        return None
    lo, hi = 0.0, 1.0
    if f(0.0) > 0:
        return 0.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) <= 0 else (lo, mid)
    return hi


def speculative(cfg, align):
    rows = [r for f in glob.glob(str(out_file("task3", "spec", "x").parent / "*.jsonl")) if not f.endswith(("_fixed64.jsonl", "_unmerged.jsonl"))
            for r in load_jsonl(f)]
    if not rows:
        return
    df = pd.DataFrame(rows)
    sp = df[df.kind == "spec"].copy()
    tg = df[df.kind == "target"].copy()
    key = ["draft", "gamma", "rep", "prompt_id"]
    m = sp.merge(tg[key + ["total_ms", "n_tokens"]], on=key, suffixes=("", "_target"))
    for c in ["draft", "verify", "accept", "cache", "prefill", "host_overhead"]:
        m[f"t_{c}"] = m.parts.map(lambda p, c=c: p.get(c, 0.0))
    m["accept_examined"] = m.accepted / m.examined.clip(lower=1)
    m["accept_proposed"] = m.accepted / m.proposed.clip(lower=1)
    m["mean_prefix"] = m.accepted_prefix.map(np.mean)
    m["target_passes_per_tok"] = m.target_passes / m.n_tokens.clip(lower=1)
    m["draft_passes_per_tok"] = m.draft_passes / m.n_tokens.clip(lower=1)
    m["eos"] = (m.stop == "eos").astype(int)
    m["len_bin"] = pd.cut(m.n_tokens, [0, 16, 32, 48, 64], labels=["1-16", "17-32", "33-48", "49-64"])
    m.to_csv(R("tables", "sp_all_prompts.csv"), index=False)
    agg = m.groupby(["draft", "gamma"]).agg(n=("prompt_id", "count"), accept_examined=("accept_examined", "mean"), accept_proposed=("accept_proposed", "mean"),
                                            mean_accepted_prefix=("mean_prefix", "mean"), target_passes_per_tok=("target_passes_per_tok", "mean"),
                                            draft_passes_per_tok=("draft_passes_per_tok", "mean"), tokens_per_s=("tokens_per_s", "mean"), latency_ms=("total_ms", "mean"),
                                            target_latency_ms=("total_ms_target", "mean"), speedup_mean_ratio=("speedup_vs_adjacent_target", "mean"),
                                            eos_rate=("eos", "mean"), peak_MB=("peak_allocated", lambda x: x.mean() / 1e6)).reset_index()
    agg["speedup_ratio_of_means"] = agg.target_latency_ms / agg.latency_ms
    cost_rows = []
    for _, r in agg.iterrows():
        cp = out_file("task3", "spec", f"{r['draft']}_costs.json")
        if not exists(cp):
            continue
        cst = load_json(cp)["lengths"]
        L = sorted(cst, key=int)[len(cst) // 2]
        c, v = cst[L]["c"], cst[L][f"v_g{r['gamma']}"]
        g = int(r["gamma"])
        a = r["accept_examined"]
        pred = (1 + sum(a ** j for j in range(1, g + 1))) / (g * c + v)
        exp_a = None
        if align is not None:
            x = align[(align.bank == "target") & (align.draft == r["draft"])]
            exp_a = float(x.accept.iloc[0]) if len(x) else None
        cost_rows.append(dict(draft=r["draft"], gamma=g, c=c, v_gamma=v, cost_len=int(L), alpha_empirical=a, predicted_speedup=pred,
                              predicted_speedup_bank_alpha=(1 + sum(exp_a ** j for j in range(1, g + 1))) / (g * c + v) if exp_a is not None else None,
                              measured_speedup=r["speedup_ratio_of_means"], break_even_alpha=_alpha_break_even(c, v, g), bank_expected_accept=exp_a))
    agg = agg.merge(pd.DataFrame(cost_rows), on=["draft", "gamma"], how="left") if cost_rows else agg
    plots.table(agg, R("tables", "sp1_speculative_summary"))
    ci = []
    for g in sorted(m.gamma.unique()):
        base = m[(m.draft == "original") & (m.gamma == g)].set_index(["rep", "prompt_id"])
        for d in m.draft.unique():
            x = m[(m.draft == d) & (m.gamma == g)].set_index(["rep", "prompt_id"])
            r = paired_ratio_mean(x.total_ms.values, x.total_ms_target.values, cfg["spec"]["bootstrap"])
            ci.append(dict(draft=d, gamma=g, metric="speedup (ratio of mean target-only to mean speculative time)", point=r["point"], lo=r["lo"], hi=r["hi"], n=r["n_items"]))
            if d != "original":
                j = base.join(x, lsuffix="_o", rsuffix="_d", how="inner")
                r = paired_mean_diff(j.accept_examined_o.values, j.accept_examined_d.values, cfg["spec"]["bootstrap"])
                ci.append(dict(draft=d, gamma=g, metric="accepted/examined minus original", point=r["point"], lo=r["lo"], hi=r["hi"], n=r["n_items"]))
                r = paired_ratio_mean(j.total_ms_o.values, j.total_ms_d.values, cfg["spec"]["bootstrap"])
                ci.append(dict(draft=d, gamma=g, metric="spec time ratio vs original draft", point=r["point"], lo=r["lo"], hi=r["hi"], n=r["n_items"]))
    plots.table(pd.DataFrame(ci), R("tables", "sp2_bootstrap"))
    plots.table(m.groupby(["draft", "gamma", "workload"]).agg(accept_examined=("accept_examined", "mean"), target_passes_per_tok=("target_passes_per_tok", "mean"),
                                                             speedup=("speedup_vs_adjacent_target", "mean"), eos_rate=("eos", "mean"), n=("prompt_id", "count")).reset_index(),
                R("tables", "sp3_by_workload"))
    plots.table(m.groupby(["draft", "gamma", "len_bin"], observed=True).agg(accept_examined=("accept_examined", "mean"), speedup=("speedup_vs_adjacent_target", "mean"),
                                                                            n=("prompt_id", "count")).reset_index(), R("tables", "sp4_by_output_length"))
    parts = m.groupby(["draft", "gamma"])[[f"t_{c}" for c in ["prefill", "draft", "verify", "accept", "cache", "host_overhead"]]].mean()
    fig, axs = plt.subplots(1, 2, figsize=(13, 3.8))
    parts.plot(kind="bar", stacked=True, ax=axs[0])
    axs[0].set(ylabel="mean ms per request", title="per-request time decomposition (64-token EOS-aware)")
    if cost_rows:
        cr = pd.DataFrame(cost_rows)
        for g, s in cr.groupby("gamma"):
            axs[1].scatter(s.predicted_speedup, s.measured_speedup, label=f"gamma={g}")
        lim = [0, max(1.5, cr.predicted_speedup.max(), cr.measured_speedup.max()) * 1.1]
        axs[1].plot(lim, lim, "k--", lw=0.8)
        axs[1].set(xlabel="cost-model speedup (empirical alpha)", ylabel="measured speedup", xlim=lim, ylim=lim)
        axs[1].legend()
    plots.save(fig, R("figures", "sp1_time_decomposition_speedup"))
    if align is not None and cost_rows:
        cr = pd.DataFrame(cost_rows)
        fig, ax = plt.subplots(figsize=(5, 3.6))
        for g, s in cr.groupby("gamma"):
            ax.scatter(s.bank_expected_accept, s.alpha_empirical, label=f"gamma={g}")
            for _, r in s.iterrows():
                ax.annotate(r["draft"], (r.bank_expected_accept, r.alpha_empirical), fontsize=6)
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set(xlabel="expected acceptance 1-TV (target bank)", ylabel="empirical accepted/examined")
        ax.legend()
        plots.save(fig, R("figures", "sp2_expected_vs_empirical_acceptance"))
    fx = [r for f in glob.glob(str(out_file("task3", "spec", "x").parent / "*_fixed64.jsonl")) for r in load_jsonl(f)]
    if fx:
        f = pd.DataFrame(fx)
        plots.table(f.groupby(["draft", "gamma", "kind"]).agg(tokens_per_s=("tokens_per_s", "mean"), total_ms=("total_ms", "mean"), n=("prompt_id", "count")).reset_index(),
                    R("tables", "sp5_fixed64_throughput"))
    um = [r for f in glob.glob(str(out_file("task3", "spec", "x").parent / "*_unmerged.jsonl")) for r in load_jsonl(f)]
    if um:
        u = pd.DataFrame(um)
        u["t_draft"] = u.parts.map(lambda p: p.get("draft", 0.0))
        plots.table(u.groupby("kind").agg(total_ms=("total_ms", "mean"), draft_ms=("t_draft", "mean"), tokens_per_s=("tokens_per_s", "mean")).reset_index(),
                    R("tables", "sp6_merged_vs_unmerged"))
    return agg


def quality(cfg, agg):
    rows = [r for f in glob.glob(str(out_file("task3", "quality", "x").parent / "*.jsonl")) for r in load_jsonl(f)]
    if not rows:
        return
    q = pd.DataFrame(rows)
    plots.table(q.groupby(["model", "workload"]).agg(accuracy=("correct", "mean"), compliant=("compliant", "mean"), extractable=("extractable", "mean"),
                                                     truncated=("truncated", "mean"), n=("prompt_id", "count")).reset_index(), R("tables", "q1_standalone_accuracy"))
    ex = q[q.rep == 0].groupby(["workload"]).head(len(q.model.unique()) * 2)
    plots.table(ex[["prompt_id", "workload", "model", "text", "pred", "correct", "stop"]].assign(text=lambda d: d.text.str.replace("\n", " ").str[:160]),
                R("tables", "q2_matched_continuations"))
    if agg is None:
        return
    rows = []
    for f in glob.glob(str(out_file("task3", "distill", "x").parent / "*" / "summary.json")):
        s = load_json(f)
        name = f"{s['method']}_s{s['seed']}"
        mg = out_file("task3", "merged", name, "merge.json")
        train_s = s["teacher_pool_seconds"] + s["rollout_seconds"] + s["teacher_scoring_seconds"] + s["train_seconds"] + (load_json(mg)["merge_seconds"] if exists(mg) else 0)
        for _, r in agg[agg.draft == name].iterrows():
            save_ms = r["target_latency_ms"] - r["latency_ms"]
            orig = agg[(agg.draft == "original") & (agg.gamma == r["gamma"])]
            gain_vs_orig = (orig.latency_ms.iloc[0] - r["latency_ms"]) if len(orig) else np.nan
            rows.append(dict(draft=name, gamma=r["gamma"], distill_cost_s=train_s, saving_vs_target_ms=save_ms, saving_vs_original_draft_ms=gain_vs_orig,
                             requests_to_amortize_vs_original=(train_s * 1000 / gain_vs_orig) if gain_vs_orig and gain_vs_orig > 0 else None))
    if rows:
        plots.table(pd.DataFrame(rows), R("tables", "q3_amortized_break_even"))


def checks():
    p = out_file("task3", "checks", "tokenizers.json")
    if exists(p):
        d = load_json(p)
        plots.table(pd.DataFrame([{k: v for k, v in d.items() if not isinstance(v, (list, dict))}]), R("tables", "c0_tokenizer_checks"))


def report(cfg):
    plots.setup()
    checks()
    sampler()
    distill()
    align = alignment(cfg)
    agg = speculative(cfg, align)
    quality(cfg, agg)
