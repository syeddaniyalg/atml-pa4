from ..common.config import load_config
from ..common.parallel import job

M = "atml.task2"


def stages(nshards=2):
    cfg = load_config("task2")
    b = cfg["part_b"]
    s = {}
    s["a_checks"] = [job("t2_a_correct", M, "a-correct"), job("t2_a_tiles", M, "a-tiles")]
    s["a_bench"] = [job("t2_a_bench", M, "a-bench")]
    s["b_data"] = [job("t2_b_data", M, "b-data")]
    s["b_train"] = [job(f"t2_b_{r['name']}_s{sd}", M, "b-train", "--run", r["name"], "--seed", sd) for r in b["runs"] for sd in b["seeds"]]
    s["b_systems"] = [job("t2_b_sweep", M, "b-sweep")]
    s["c_data"] = [job("t2_c_data", M, "c-data")]
    s["c_validate"] = [job("t2_c_validate", M, "c-validate")]
    s["c_eval"] = [job(f"t2_c_eval_{i}", M, "c-eval", "--shard", i, "--nshards", nshards) for i in range(nshards)]
    s["c_bench"] = [job("t2_c_bench", M, "c-bench")]
    s["report"] = [job("t2_report", M, "report")]
    return s
