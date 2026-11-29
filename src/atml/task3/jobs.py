from ..common.config import load_config
from ..common.parallel import job
from .banks import bank_names
from .models import draft_names

M = "atml.task3"


def stages():
    cfg = load_config("task3")
    d = cfg["distill"]
    runs = [(m, s) for m in d["methods"] for s in d["seeds"]]
    s = {}
    s["data"] = [job("t3_data", M, "data")]
    s["prep"] = [job("t3_course_banks", M, "course-banks"), job("t3_sampler_tests", M, "sampler-tests")] + [job(f"t3_pool_s{sd}", M, "pool", "--seed", sd) for sd in d["seeds"]]
    s["distill"] = [job(f"t3_distill_{m}_s{sd}", M, "distill", "--method", m, "--seed", sd) for m, sd in runs]
    s["merge"] = [job(f"t3_merge_{m}_s{sd}", M, "merge", "--method", m, "--seed", sd) for m, sd in runs]
    s["banks"] = [job(f"t3_bank_{n}", M, "bank", "--name", n) for n in bank_names(cfg)]
    s["bank_metrics"] = [job(f"t3_bank_metrics_{n}", M, "bank-metrics", "--name", n) for n in bank_names(cfg)]
    s["spec"] = [job(f"t3_spec_{n}", M, "spec", "--name", n) for n in draft_names(cfg)]
    s["spec"].append(job(f"t3_unmerged_{d['methods'][-1]}_s{d['seeds'][0]}", M, "unmerged", "--name", f"{d['methods'][-1]}_s{d['seeds'][0]}"))
    s["quality"] = [job(f"t3_quality_{n}", M, "quality", "--name", n) for n in draft_names(cfg) + ["target"]]
    s["report"] = [job("t3_report", M, "report")]
    return s
