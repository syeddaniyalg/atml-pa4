import runpy
import sys

import torch
from transformers.generation.utils import GenerationMixin

_generate = GenerationMixin.generate


def generate(self, *args, generator=None, **kwargs):
    if generator is not None:
        torch.manual_seed(generator.initial_seed())
    return _generate(self, *args, **kwargs)


def main():
    GenerationMixin.generate = generate
    sys.argv = ["scripts/setup_data.py"] + sys.argv[1:]
    runpy.run_path("scripts/setup_data.py", run_name="__main__")


if __name__ == "__main__":
    main()
