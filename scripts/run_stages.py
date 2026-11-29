import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from atml.common.parallel import run_jobs

SERIAL = {"resources", "a_bench", "b_systems", "c_bench"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["task1", "task2", "task3"])
    p.add_argument("stages", nargs="*")
    a = p.parse_args()
    S = importlib.import_module(f"atml.{a.task}.jobs").stages()
    for name in a.stages or list(S):
        print(f"=== {a.task} stage {name} ({len(S[name])} jobs)", flush=True)
        run_jobs(S[name], gpus=[0] if name in SERIAL else None)


if __name__ == "__main__":
    main()
