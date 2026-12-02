# SFT trial: fine-tuning a small code model on synthetic Salt bug fixes

A first supervised fine-tuning (SFT) run of **Qwen2.5-Coder-1.5B-Instruct**
with QLoRA on an 8 GB laptop GPU. The training data is the synthetic,
execution-verified Salt bug-fix dataset from the
`bug-fix-synthetic-generator` repository. Each example is a synthetic issue
plus an excerpt of the buggy file; the target is a unified diff that fixes it.

The goal of this trial was to prove the pipeline end to end: training fits in
8 GB, the loss covers only the diff, and generated diffs are scored by running
hidden tests, not by text similarity.

## Result

The pipeline works; the model did not improve on held-out bugs.

| Run | Validation resolved (/21) | Test resolved (/27) | Diff did not apply (test) | Tests failed (test) |
|---|---|---|---|---|
| Untrained model | 0 | 2 | 19 | 6 |
| Fine-tuned, checkpoint-7 (epoch 1) | 2 | 2 | 12 | 13 |
| Reference fixes (harness check) | — | 27 | 0 | 0 |

- Training: 4 epochs, 28 optimizer steps, 98 seconds, peak 1.98 GiB VRAM.
  Validation loss was nearly flat (0.171 → 0.164).
- Checkpoint choice: checkpoint-7 resolved 2/21 on validation; checkpoints 14,
  21 and 28 resolved 1/21 each. Test was run once, with checkpoint-7 only.
- The fine-tuned model learned the diff format (right file, one-line change,
  fewer rejected patches) but usually edits the wrong line. A difference of
  one or two examples out of 27 is noise.
- Next step: more and more varied training data (the dataset has 52 training
  examples), and a 3B model, which fits easily given the 2 GiB peak.

## Contents

| Path | What it is |
|---|---|
| `check_env.py` | Checks CUDA, Blackwell (`sm_120`) kernels, bf16 and a 4-bit matmul on the GPU. |
| `prepare_data.py` | Converts the dataset's chat JSONL into prompt/completion JSONL in `data/`. |
| `check_masking.py` | Asserts that the training loss covers only the diff, through the trainer's real data loader. |
| `train.py` | QLoRA training (4-bit NF4, LoRA r16/α32 on all linear layers, lr 2e-4, 4 epochs, checkpoint per epoch). |
| `generate.py` | Greedy generation of one diff per example, for the base model or a LoRA adapter. |
| `evaluate.py` | Applies each diff to the buggy snapshot and runs the hidden tests in the dataset repo's sandbox. |
| `requirements-lock.txt` | Exact package versions used (`pip freeze`). |
| `predictions/*.jsonl` | Model outputs: `id`, raw text, extracted diff. |
| `results/*/summary.json` | Per-example status and totals for each evaluation. |

Not in git (see `.gitignore`): the virtual environment, the downloaded model,
LoRA checkpoints (`out/`), the prepared data, logs that contain machine paths,
and per-example evaluation logs. All of them are recreated by the steps below.

Evaluation statuses: `resolved` (diff applied, all hidden tests pass),
`tests_failed`, `patch_failed` (`git apply` rejected it), `wrong_file`,
`no_diff`.

## Requirements

- NVIDIA GPU with 8 GB VRAM. This run used an RTX 5060 Laptop GPU (Blackwell,
  compute capability 12.0) with driver 580 and CUDA 12.8 PyTorch wheels.
- Python 3.13, `gcc` and the Python headers (Triton compiles a C helper on
  first use). On openSUSE: `sudo zypper install gcc python313-devel`.
- A checkout of `bug-fix-synthetic-generator` with its data, and the Salt
  `v3006.30` checkout and Nox venv it requires (see that repository's README).
  `evaluate.py` also needs `bwrap` and `prlimit`.

## Reproduce

```bash
# Environment (never install into the system Python)
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
python check_env.py

# Paths used by the scripts
export DATASET_REPO=/path/to/bug-fix-synthetic-generator
export SALT_REF=/path/to/salt                     # v3006.30 checkout
export MODEL=$PWD/models/qwen2.5-coder-1.5b-instruct

hf download Qwen/Qwen2.5-Coder-1.5B-Instruct --local-dir "$MODEL"

# Data and loss-masking check
python prepare_data.py                            # 52 / 21 / 27
python check_masking.py                           # "masking ok on 52 examples"

# Baseline: generate with the untrained model
python generate.py --split validation --out predictions/baseline_validation.jsonl
python generate.py --split test --out predictions/baseline_test.jsonl

# Train, then generate validation diffs for each checkpoint
python train.py
python generate.py --split validation --adapter out/qwen-coder-1.5b-lora/checkpoint-7 \
    --out predictions/ft_ckpt7_validation.jsonl

# Score (system python3, standard library only; run preflight once first)
(cd "$DATASET_REPO" && python3 -m generator.build preflight)
python3 evaluate.py --split test --reference --out results/reference_test   # expect 27/27
python3 evaluate.py --split validation --predictions predictions/baseline_validation.jsonl \
    --out results/baseline_validation
```

Pick the checkpoint that resolves the most validation examples, then generate
and score the test split once, with that checkpoint only.

Notes for these library versions (transformers 5.25, TRL 1.19):
`apply_chat_template` returns a dict, so the scripts pass `return_dict=True`;
`warmup_ratio` no longer exists, so `train.py` uses `warmup_steps=0.1` (a
float below 1 is a fraction of total steps).

## Licensing and provenance

- Model: Qwen2.5-Coder-1.5B-Instruct by Alibaba Cloud's Qwen team; check its
  model card for license terms before sharing fine-tuned weights.
- Data and predictions: derived from Salt (Apache-2.0, Copyright 2012-2022
  VMware, Inc.) through the synthetic dataset. Issues and fixes are synthetic,
  not real GitHub issues or pull requests.
