import argparse

from ..common.config import load_config
from ..common.paths import smoke
from . import part_a, part_b, part_c


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd")
    p.add_argument("--run")
    p.add_argument("--seed", type=int)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshards", type=int, default=1)
    a = p.parse_args()
    cfg = load_config("task2")
    if a.cmd == "a-correct":
        part_a.correctness(cfg)
    elif a.cmd == "a-tiles":
        part_a.tiles_and_edges(cfg)
    elif a.cmd == "a-bench":
        part_a.benchmark(cfg)
    elif a.cmd == "b-data":
        part_b.build_sets(cfg)
        part_b.pair_counts(cfg)
    elif a.cmd == "b-train":
        run = next(r for r in cfg["part_b"]["runs"] if r["name"] == a.run)
        part_b.train(cfg, run, a.seed)
    elif a.cmd == "b-sweep":
        part_b.sweep(cfg)
        part_b.train_throughput(cfg)
    elif a.cmd == "c-data":
        if smoke():
            from ..common.smoke import model_path
            model_path(cfg["part_c"]["model"])
            part_c.build_smoke(cfg)
        else:
            part_c.build_course(cfg)
    elif a.cmd == "c-validate":
        part_c.validate(cfg)
    elif a.cmd == "c-eval":
        part_c.evaluate(cfg, a.shard, a.nshards)
    elif a.cmd == "c-bench":
        part_c.bench_pack(cfg)
    elif a.cmd == "report":
        from .report import report
        report(cfg)
    else:
        raise ValueError(a.cmd)


if __name__ == "__main__":
    main()
