# CS6304 Programming Assignment 4: Compression, Efficient Attention, and Speculative Decoding

This repository contains the code, configurations, saved results, and report source for Programming Assignment 4. It covers three tasks:

1. **Task 1.** Pruning and quantization of Qwen2.5-1.5B: magnitude and Wanda pruning, sensitivity-guided nonuniform pruning, round-to-nearest, AWQ-style, and mixed-precision quantization, and a 2:4 structured-sparsity diagnostic.
2. **Task 2.** Exact attention operators (dense, tiled, SDPA), associative recall with local, dilated, linear, and top-k attention, and KV-cache compression for Qwen2.5-1.5B-Instruct at one matched byte budget.
3. **Task 3.** Exact speculative sampling with Qwen2.5-0.5B-Instruct as the draft and Qwen2.5-1.5B-Instruct as the target, with off-policy and on-policy LoRA distillation of the draft.

All experiments use seed 6304 unless a task specifies more seeds (Task 2 Part B uses 6304, 6305, 6306, and Task 3 training uses 6304 and 6305).

## 1. Repository layout

```
src/atml/common/   Shared utilities: configuration, paths, models, timing, statistics, job launcher
src/atml/task1/    Pruning, quantization, AWQ, sensitivity probes, allocation, evaluation, resources, report
src/atml/task2/    Attention operators, MQAR models, KV-cache methods, benchmarks, report
src/atml/task3/    Exact sampler, distillation, LoRA, prefix banks, speculative benchmark, report
configs/           One YAML file per task (task1.yaml, task2.yaml, task3.yaml) and a smoke configuration
scripts/           Stage runner, ID manifest export, and report figure builder
tests/             Unit tests for the main numerical components
notebooks/         Notebooks used to run the experiments on Kaggle and Google Colab
manifests/         ID-only manifests of every fixed selection (no raw text or tokens)
outputs/           Saved results, tables, figures, per-example outputs, and logs
paper/             LaTeX source of the report (NeurIPS 2026 format)
```

## 2. Environment

The code needs Python 3.10 or newer and a CUDA GPU for model evaluation, training, and benchmarks. Install the dependencies and the package with:

```bash
pip install -r requirements.txt
pip install -e .
```

`transformers` and `huggingface_hub` are pinned to 4.57.1 and 0.36.2 as required. PyTorch is not pinned because it is provided by the platform.

Versions used for the reported results:

| Component | Value |
|---|---|
| GPU | one NVIDIA Tesla T4 (15.6 GB, compute capability 7.5) |
| Python | 3.13 |
| PyTorch | 2.11.0 (CUDA 13.0) |
| transformers | 4.57.1 |
| huggingface_hub | 0.36.2 |
| datasets | 4.8.5 |
| Task 1 model | Qwen/Qwen2.5-1.5B, revision 8faed761d45a263340a0528343f099c05c9a4323 |
| Task 2 Part C and Task 3 target | Qwen/Qwen2.5-1.5B-Instruct, revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 |
| Task 3 draft | Qwen/Qwen2.5-0.5B-Instruct, revision 7ae557604adf67be50417f59c2c2f167def9a775 |

Every condition also stores its environment, precision, and attention backend in an `env.json` or `config.json` file next to its results.

### Environment variables

| Variable | Purpose | Default |
|---|---|---|
| `ATML_COURSE` | Location of the course data repository `atml-pa4-datasets` | sibling folder of this repository |
| `ATML_DATA` | Folder for converted data (not committed) | `data/` |
| `ATML_OUT` | Output folder | `outputs/` |
| `ATML_GPUS` | Number of GPUs used by the job launcher | detected with `nvidia-smi` |
| `ATML_LOGS` | Optional separate folder for job logs | `outputs/logs/` |
| `ATML_SMOKE` | Set to `1` to run the tiny smoke configuration | `0` |

## 3. Data

The supplied course repository `atml-pa4-datasets` must be available next to this repository (or at `ATML_COURSE`). Prepare the fixed public selections and the pretrained prefix banks as described in its README:

```bash
python scripts/setup_data.py --public          # inside atml-pa4-datasets
python scripts/setup_data.py --prefix-banks    # inside atml-pa4-datasets, needs a CUDA GPU
```

The data stages of each task convert these files into `data/` and verify them. The repository does not contain raw datasets. The fixed example IDs, token windows, and prompt families used by every comparison are saved in `manifests/` and can be regenerated with:

```bash
python scripts/export_manifests.py
```

The course prefix-bank script generates with the Hugging Face `generate` function. Version 4.57.1 does not accept a `generator` argument, so `atml.common.course_shim` wraps the call and seeds the global generator from it.

## 4. Reproducing the experiments

All commands are run from the repository root. Every stage is resumable: completed jobs are skipped when their result files exist. `scripts/run_stages.py` runs the stages of a task in order, or only the stages that are named:

```bash
python scripts/run_stages.py task1                       # all stages of Task 1
python scripts/run_stages.py task2 b_data b_train        # selected stages of Task 2
python scripts/run_stages.py task3 distill merge
```

Timing stages (`resources`, `a_bench`, `b_systems`, `c_bench`) run on a single GPU so that measurements are not disturbed. Other stages are spread over the available GPUs. A stage can also be run directly, for example `python -m atml.task1 quality --cond p2_s50`.

### Task 1: pruning and quantization

| Stage | Content |
|---|---|
| `data` | Converts the calibration, development, WikiText-2, C4, and HellaSwag manifests |
| `baseline` | FP16 baseline with checks of eligible matrices and tied weights, and dense calibration statistics |
| `uniform` | P1 and P2 at 25, 50, and 75 percent, the 2:4 mask, Q1, and AWQ scale searches |
| `probes` | Q2, isolated pruning and quantization sensitivity probes, and development reference runs |
| `candidates` | Candidate P3 sparsity allocations and Q3 bit allocations, scored on the development set only |
| `freeze` | Selects and saves the final allocations before any test evaluation |
| `adaptive` | Evaluates P3 and Q3 on the test manifests |
| `resources` | Storage, prefill and decode latency, and peak memory for every condition |
| `report` | Tables, bootstrap intervals, and figures |

### Task 2: attention and context memory

| Stage | Content |
|---|---|
| `a_checks`, `a_bench` | Part A correctness, gradient, tile, and edge-case checks, and the latency and memory benchmark |
| `b_data`, `b_train` | Validates the supplied MQAR streams and trains all 14 models for three seeds |
| `b_systems` | Forward-only inference sweep and training throughput |
| `c_data`, `c_validate` | Retrieval prompts and the full-cache validation (split prefill, cache editing) |
| `c_eval` | The five compressed-cache methods and the FP16 reference on 180 prompts |
| `c_bench` | Pack and unpack benchmark at batch sizes 1 and 8 |
| `report` | Tables and figures |

### Task 3: distillation and speculative decoding

| Stage | Content |
|---|---|
| `data` | Prompts, tokenizer and chat-template checks |
| `prep` | Imports the course prefix banks, runs the sampler tests, and prepares the teacher rollout pools |
| `distill`, `merge` | Off-policy and on-policy training for two seeds, and LoRA merging |
| `banks`, `bank_metrics` | Speculative and own-student prefix banks, and alignment metrics on every bank |
| `spec` | Speculative benchmark for the original and four trained drafts, fixed-64 diagnostic, cost measurements, unmerged timing |
| `quality` | Standalone accuracy of the target and every draft |
| `report` | Tables and figures |

### Tests and smoke run

```bash
python tests/run_all.py                  # unit tests (attention, quantizer, sampler)
ATML_SMOKE=1 python scripts/run_stages.py task1    # tiny end-to-end check on synthetic data
```

### Report

The report source is in `paper/main.tex`. The figures are built from the saved results with `python scripts/make_paper_figures.py` and written to `paper/figures/`. The tables of every task are also written to `outputs/<task>/report/tables/` as CSV, Markdown, and LaTeX.

## 5. Saved results

`outputs/` holds the machine-readable results behind every number in the report:

- `outputs/task1/conditions/<condition>/` contains the summary, metadata, per-window perplexity rows, per-example HellaSwag scores, calibration error, continuations, and resource measurements of each condition. `outputs/task1/alloc/` holds all candidate and frozen allocations, and `outputs/task1/probes/` holds the sensitivity probes.
- `outputs/task2/part_a/`, `part_b/`, and `part_c/` hold the benchmark rows, the training curves, test results, and per-query records of every run, and the per-prompt results of the KV methods.
- `outputs/task3/` holds the distillation logs and presentations, the prefix banks and their metrics, the speculative runs, and the standalone quality records.
- `outputs/*/report/` holds the tables and figures, and `outputs/logs/` holds the job logs.

Checkpoints, resume states, merged model weights, and the frozen MQAR test sets are not committed (see `.gitignore`). They are rebuilt by the stages above.

## 6. Known deviations

- All compression results run as dense FP16. No sparse or low-bit kernel is used, so storage numbers are packed-byte calculations and latency numbers measure the dense path.
- The Task 1 memory measurement was corrected for 201 MB of cached calibration activations, and the correction is applied in `src/atml/task1/report.py`.
- The Hugging Face `generate` function applies the model's default repetition penalty (1.1). The supplied prefix banks, our teacher rollout pool, on-policy rollouts, and standalone-quality sampling were produced this way. The exact sampler, the speculative bank, and the own-student banks use the pure softmax. These runs were not repeated.
- The course repository does not supply the exact-speculative prefix bank, so it is generated by our sampler.

## 7. Attribution

- The data selections, the MQAR generator, the retrieval prompts, the short-form prompts, and the prefix-bank script come from the course repository `atml-pa4-datasets`.
- Wanda, AWQ, OWL-style outlier ranking, tiled attention, linear attention, KIVI-style and SnapKV-style cache policies, speculative sampling, and DistillSpec-style distillation are reimplemented from the cited papers. No external code was copied. The report states which parts of each published method are reproduced.
- The code uses PyTorch, Hugging Face `transformers` and `datasets`, NumPy, SciPy, pandas, and matplotlib. HellaSwag scoring follows the lm-evaluation-harness convention and is implemented in this repository.

## 8. Report

The report (NeurIPS 2026 format, eight pages of main content) reports all conditions, uncertainty, and deviations. Its source is in `paper/`, and the repository is at https://github.com/syeddaniyalg/atml-pa4.
