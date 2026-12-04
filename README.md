# SFT trial: fine-tuning a small code model on synthetic Salt bug fixes

A first supervised fine-tuning (SFT) run of **Qwen2.5-Coder-1.5B-Instruct**
with QLoRA on an 8 GB laptop GPU. The training data is the synthetic,
execution-verified Salt bug-fix dataset from the
`bug-fix-synthetic-generator` repository. Each example is a synthetic issue
plus an excerpt of the buggy file; the target is a unified diff that fixes it.

Training uses the dataset's `data/sft/train_augmented.jsonl` (see
[Training data](#training-data)).

The goal of this trial was to prove the pipeline end to end: training fits in
8 GB, the loss covers only the diff, and generated diffs are scored by running
hidden tests, not by text similarity.

## Result (first trial, 100-record dataset)

This result is from the first run, on the 100-record release of the dataset
(52 train / 21 validation / 27 test, `train.jsonl`, no augmentation). It has
not been repeated on the current 300-record release yet.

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
- Next step: re-run on the 300-record release with `train_augmented.jsonl`
  (Exp 2 in `LAB_BOOK.md`), and try a 3B model, which fits easily given the
  2 GiB peak.

## Training data

The dataset repository exports two training files with the same 222 train
records:

| File | Rows | Contents |
|---|---|---|
| `train.jsonl` | 222 | One row per record: issue + buggy function excerpt → fix diff. |
| `train_augmented.jsonl` | 444 | The same 222 rows, plus one copy of each with a wider excerpt (up to 30 extra lines of the buggy file on each side) and the same target diff. |

`prepare_data.py` uses `train_augmented.jsonl` by default, so the model also
learns to find the bug in more surrounding code. The wider excerpts never
contain a line that the fix adds. Validation (38) and test (40) are never
augmented, so both training files are scored on the same examples.

To train on the plain file instead, for a comparison:

```bash
TRAIN_FILE=train.jsonl python prepare_data.py     # 222 / 38 / 40
```

Each target diff appears twice in the augmented file, so one epoch on it is
roughly two epochs of targets. When comparing the two files, compare runs with
the same number of optimizer steps, not the same number of epochs.

With the settings in `train.py` (batch 1, gradient accumulation 8, 4 epochs),
the augmented file gives 56 optimizer steps per epoch, 224 in total, and
checkpoints `checkpoint-56`, `-112`, `-168` and `-224`. The longest training
example is 1,316 tokens, below `max_length=2048`, so nothing is truncated.

Experiments and their results are recorded in `LAB_BOOK.md`. All results there
are reported on the current 40-record test split; the first trial is re-scored
on it so that every run is comparable.

## Contents

| Path | What it is |
|---|---|
| `check_env.py` | Checks CUDA, Blackwell (`sm_120`) kernels, bf16 and a 4-bit matmul on the GPU. |
| `prepare_data.py` | Converts the dataset's chat JSONL into prompt/completion JSONL in `data/`; uses `train_augmented.jsonl` for training unless `TRAIN_FILE` is set. |
| `check_masking.py` | Asserts that the training loss covers only the diff, through the trainer's real data loader. |
| `train.py` | QLoRA training (4-bit NF4, LoRA r16/α32 on all linear layers, lr 2e-4, 4 epochs, checkpoint per epoch). |
| `generate.py` | Greedy generation of one diff per example, for the base model or a LoRA adapter. |
| `evaluate.py` | Applies each diff to the buggy snapshot and runs the hidden tests in the dataset repo's sandbox. |
| `LAB_BOOK.md` | Record of every experiment: inputs, results, observations. |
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
python prepare_data.py                            # 444 / 38 / 40 (train_augmented.jsonl)
python check_masking.py                           # "masking ok on 444 examples"

# Baseline: generate with the untrained model
python generate.py --split validation --out predictions/baseline_validation.jsonl
python generate.py --split test --out predictions/baseline_test.jsonl

# Train, then generate validation diffs for each checkpoint
python train.py
python generate.py --split validation --adapter out/qwen-coder-1.5b-lora/checkpoint-56 \
    --out predictions/ft_ckpt56_validation.jsonl

# Score (system python3, standard library only; run preflight once first)
(cd "$DATASET_REPO" && python3 -m generator.build preflight)
python3 evaluate.py --split test --reference --out results/reference_test   # expect 40/40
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

- Models (by Alibaba Cloud's Qwen team; downloaded locally, not in this repo):
  - Qwen2.5-Coder-1.5B-Instruct: Apache-2.0.
  - Qwen2.5-Coder-3B-Instruct: Qwen Research License Agreement, for
    non-commercial (research or evaluation) use only.
- No model weights or LoRA adapters are in this repository. Adapters trained
  on the 3B model are derivative works under the Qwen Research License and
  must not be used commercially.
- Predictions: the diffs in `predictions/` from `exp3*` and `exp4-3b-*` runs
  were generated by Qwen2.5-Coder-3B-Instruct and are shared as research
  results. Anyone who uses them to train or improve a model that is made
  available must display "Built with Qwen" or "Improved using Qwen".
- Salt-derived content: the training data (prepared locally into `data/`, not
  committed) and the prediction diffs, which contain modified excerpts of
  Salt source files, derive from Salt (Apache-2.0,
  Copyright 2012-2022 VMware, Inc.). The license and notice are in
  `licenses/SALT-LICENSE` and `licenses/SALT-NOTICE`. The changes are
  synthetic bugs and model-generated fixes, not changes made by the Salt
  project; issues and fixes are not real GitHub issues or pull requests.
