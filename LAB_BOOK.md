# Lab book

One entry per experiment, newest last. Record what changed, the exact inputs,
the results, and what was learned. Do not edit past results; if a run is
re-scored or found to be wrong, add a note with the date.

**Comparison rule:** all results are reported on the current test split of the
dataset (40 records since the 300-record release). When the test split
changes, earlier runs are re-scored on the new split and the re-scored numbers
are added to their entry, so every row in the summary is comparable.

## Summary

| Exp | Date | Model | Train data | Train rows | Val resolved | Test resolved (/40) | Notes |
|---|---|---|---|---|---|---|---|
| 0 | 2026-12-02 | Qwen2.5-Coder-1.5B, untrained | — | — | 0/21 (old split) | *to re-score* | 2/27 on the old test split |
| 1 | 2026-12-02 | Qwen2.5-Coder-1.5B, QLoRA | 100-record release, `train.jsonl` | 52 | 2/21 (old split) | *to re-score* | 2/27 on the old test split |
| 2 | planned | Qwen2.5-Coder-1.5B, QLoRA | 300-record release, `train_augmented.jsonl` | 444 | | | |

---

## Exp 0 and 1 — first SFT trial (2026-12-02)

**Question.** Does the pipeline work end to end on an 8 GB GPU, and does a
small model improve on held-out bugs after fine-tuning?

**Inputs**
- Code: sft-trial commit `805db98`.
- Dataset: 100-record release (generator commit `dd4e3f6`), splits
  52 train / 21 validation / 27 test, file `data/sft/train.jsonl`
  (no augmentation).
- Model: Qwen2.5-Coder-1.5B-Instruct.
- Training: QLoRA (4-bit NF4, LoRA r16/α32 on all linear layers), lr 2e-4,
  cosine schedule, batch 1 × gradient accumulation 8, 4 epochs = 28 steps,
  one checkpoint per epoch (`checkpoint-7`, `-14`, `-21`, `-28`), seed 42.
- Generation: greedy, one diff per example.

**Results (old splits)**

| Run | Validation resolved (/21) | Test resolved (/27) | Test: patch failed | Test: tests failed |
|---|---|---|---|---|
| Exp 0: untrained | 0 | 2 | 19 | 6 |
| Exp 1: checkpoint-7 (epoch 1) | 2 | 2 | 12 | 13 |
| Exp 1: checkpoint-14 | 1 | — | — | — |
| Exp 1: checkpoint-21 | 1 | — | — | — |
| Exp 1: checkpoint-28 | 1 | — | — | — |
| Reference fixes (harness check) | — | 27 | 0 | 0 |

- 98 seconds of training, peak 1.98 GiB VRAM. Validation loss nearly flat
  (0.171 → 0.164).
- Checkpoint-7 was chosen on validation; test was run once, with it only.

**Observations**
- The fine-tuned model learned the output format: fewer rejected patches
  (19 → 12), the right file, one-line changes.
- It usually changes the wrong line: patches that applied but failed the
  tests went from 6 to 13.
- 2 vs 2 resolved out of 27 is no difference; one or two examples is noise.

**Conclusion.** The pipeline works. 52 training examples were not enough to
teach the model where bugs are.

**Re-scored on the 40-record test split:** *pending* (see Exp 2 steps).

---

## Exp 2 — 300-record dataset with augmentation (planned)

**What changes from Exp 1** (everything else stays the same)
1. More records: 300-record release (generator commit `0659f8b`), splits
   222 train / 38 validation / 40 test. The original 100 records are still
   included; the 27 original test records are unchanged.
2. Augmentation: training on `train_augmented.jsonl` (444 rows): each train
   record plus a copy with a wider code excerpt and the same target diff.

Two things change at once, so Exp 2 alone cannot say which of them helped.
To separate them, also run Exp 2b: the same, but with
`TRAIN_FILE=train.jsonl` (222 rows, no augmentation), compared at a similar
number of optimizer steps.

**Steps**
1. Re-score Exp 0 and Exp 1 on the 40-record test split (no training needed):
   ```bash
   python generate.py --split test --out predictions/exp0_test40.jsonl
   python generate.py --split test --adapter out/qwen-coder-1.5b-lora/checkpoint-7 \
       --out predictions/exp1_test40.jsonl
   python3 evaluate.py --split test --predictions predictions/exp0_test40.jsonl --out results/exp0_test40
   python3 evaluate.py --split test --predictions predictions/exp1_test40.jsonl --out results/exp1_test40
   ```
   Fill in the summary table. Move or rename `out/qwen-coder-1.5b-lora`
   before training Exp 2 so it is not overwritten.
2. Prepare data and train: `python prepare_data.py` (444 / 38 / 40),
   `python check_masking.py`, `python train.py`. Checkpoints are
   `checkpoint-56`, `-112`, `-168`, `-224`.
3. Score every checkpoint on validation (38); choose one; score test (40)
   once with it.

**Inputs:** *(fill in: sft-trial commit, any changes to train.py)*

**Results:** *(fill in)*

**Observations:** *(fill in)*

**Conclusion:** *(fill in)*
