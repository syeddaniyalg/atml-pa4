from ..common.config import load_config
from ..common.parallel import job

M = "atml.task1"


def q(c):
    return job(f"t1_quality_{c}", M, "quality", "--cond", c)


def stages(nshards=2):
    cfg = load_config("task1")
    pr, qt = cfg["prune"], cfg["quant"]
    s = {}
    s["data"] = [job("t1_data", M, "data")]
    s["baseline"] = [q("baseline"), job("t1_stats", M, "stats")]
    s["uniform"] = [q(c) for c in ["p1_s25", "p1_s50", "p1_s75", "p2_s25", "p2_s50", "p2_s75", "p2_nm24", "q1_b8", "q1_b4", "q1_b3"]]
    s["uniform"] += [job(f"t1_awq_b{b}", M, "awq", "--bits", b) for b in sorted(set(qt["bits"]) | set(qt["probe_bits"]), reverse=True)]
    s["probes"] = [q(f"q2_b{b}") for b in qt["bits"]]
    s["probes"] += [job(f"t1_q2dev_b{b}", M, "q2dev", "--bits", b) for b in qt["q3_budgets"].values()]
    for sp in pr["p3_sparsities"]:
        s["probes"] += [job(f"t1_probe_prune_s{sp}_{i}", M, "probe-prune", "--sparsity", sp, "--shard", i, "--nshards", nshards) for i in range(nshards)]
    s["probes"] += [job(f"t1_probe_quant_{i}", M, "probe-quant", "--shard", i, "--nshards", nshards) for i in range(nshards)]
    s["probes"] += [job("t1_qgram", M, "qgram")]
    s["candidates"] = []
    for sp in pr["p3_sparsities"]:
        s["candidates"].append(job(f"t1_p3cand_s{sp}_uniform", M, "p3cand", "--sparsity", sp, "--measure", "uniform", "--lam", 0))
        for m in pr["measures"]:
            for lam in pr["lambdas"]:
                if lam > 0:
                    s["candidates"].append(job(f"t1_p3cand_s{sp}_{m}_{lam}", M, "p3cand", "--sparsity", sp, "--measure", m, "--lam", lam))
    for bud in qt["q3_budgets"]:
        for m in qt["q3_measures"]:
            s["candidates"].append(job(f"t1_q3cand_{bud}_{m}", M, "q3cand", "--budget", bud, "--measure", m))
    s["freeze"] = [job("t1_freeze", M, "freeze")]
    s["adaptive"] = [q(c) for c in ["p3_s50", "p3_s75", "q3_int4", "q3_int3"]]
    s["resources"] = [job("t1_resources", M, "resources")]
    s["report"] = [job("t1_report", M, "report")]
    return s
