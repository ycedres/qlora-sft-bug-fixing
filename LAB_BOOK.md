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
| 0 | 2026-12-02 | Qwen2.5-Coder-1.5B, untrained | — | — | 1/38 (0/21 old split) | 2 | patch failed 29, tests failed 9 |
| 1 | 2026-12-02 | Qwen2.5-Coder-1.5B, QLoRA | 100-record release, `train.jsonl` | 52 | 2/21 (old split) | 2 | patch failed 22, tests failed 16 |
| 2b | 2026-12-04 | Qwen2.5-Coder-1.5B, QLoRA | 300-record release, `train.jsonl` | 222 | 1/38 (ckpt-28) | 4 | patch failed 17, tests failed 19 |
| 2 | 2026-12-04 | Qwen2.5-Coder-1.5B, QLoRA | 300-record release, `train_augmented.jsonl` | 444 | 2/38 (ckpt-56) | 2 | patch failed 21, tests failed 17 |
| 3-base | 2026-12-04 | Qwen2.5-Coder-3B, untrained | — | — | 0/38 | 3 | patch failed 30, tests failed 7 |
| 3 | 2026-12-04 | Qwen2.5-Coder-3B, QLoRA | 300-record release, `train.jsonl` | 222 | 4/38 (ckpt-28) | 6 | patch failed 17, tests failed 17 |
| 4 | 2026-12-04 | 1.5B and 3B, QLoRA, seeds 43 and 44 | 300-record release, `train.jsonl` | 222 | 1.5B: 1, 1 · 3B: 4, 4 | 1.5B: 3, 1 · 3B: 2, 6 | seed check; see entry |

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
- Checkpoints: moved on 2026-12-04 from `out/qwen-coder-1.5b-lora/` to
  `out/exp1-qwen1.5b-lora/` so later training does not overwrite them.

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

**Re-scored on the 40-record test split (2026-12-04)**

Same models, no retraining: the untrained model and `checkpoint-7`, greedy
generation, dataset generator commit `0659f8b`. The harness check scored the
reference fixes 40/40.

| Run | Resolved (/40) | Patch failed | Tests failed | On the original 27 | On the 13 new |
|---|---|---|---|---|---|
| Exp 0: untrained | 2 | 29 | 9 | 2 resolved, 19 / 6 | 0 resolved, 10 / 3 |
| Exp 1: checkpoint-7 | 2 | 22 | 16 | 2 resolved, 12 / 13 | 0 resolved, 10 / 3 |

- **Reproducible.** On the original 27 bugs both runs produced the same diffs
  as on 2026-12-02 (27/27 identical), so the status counts are unchanged.
- **Different bugs solved.** Exp 0 resolves records 021 and 070; Exp 1
  resolves 072 and 076. Same count, different bugs: more evidence that the
  difference between them is noise.
- **The 13 new test bugs** (from `salt/modules`, `salt/states` and more
  `salt/utils` files) are solved by neither run.
- Predictions: `predictions/exp0_test40.jsonl`, `predictions/exp1_test40.jsonl`;
  results: `results/exp0_test40/`, `results/exp1_test40/`,
  `results/reference_test40/`.

**Baseline for Exp 2b and Exp 2: 2/40 resolved.**

---

## Exp 2b — 300-record dataset, no augmentation (2026-12-04)

**Question.** Does training on more records (52 → 222) help, with everything
else as in Exp 1?

**Inputs**
- Code: sft-trial commit `4ce9d07` plus uncommitted `LAB_BOOK.md` / `.gitignore`
  changes; `train.py` unchanged.
- Dataset: generator commit `0659f8b`, `TRAIN_FILE=train.jsonl`
  (222 train / 38 validation / 40 test). Masking check: ok on 222 examples.
- Model and training settings: as Exp 1 (QLoRA r16/α32, lr 2e-4, cosine,
  batch 1 × accumulation 8, 4 epochs, seed 42) → 28 steps per epoch, 112 total.
- Checkpoints: `out/exp2b-qwen1.5b-lora/checkpoint-28`, `-56`, `-84`, `-112`.

**Training**
- 6 min 10 s, peak 2.11 GiB VRAM.
- Training loss 0.36 → 0.04. Validation loss by epoch: 0.140, **0.133**,
  0.146, 0.148 (lowest after epoch 2, then rising: overfitting begins).

**Checkpoint choice (validation, 38 bugs)**

| Checkpoint | Epoch | Resolved | Patch failed | Tests failed |
|---|---|---|---|---|
| checkpoint-28 | 1 | **1** (chosen) | 16 | 21 |
| checkpoint-56 | 2 | 0 | 23 | 15 |
| checkpoint-84 | 3 | 0 | 12 | 26 |
| checkpoint-112 | 4 | 0 | 14 | 24 |
| Untrained model, for context | — | 1 | 29 | 8 |

**Test (40 bugs, scored once with checkpoint-28)**

| Run | Resolved | Patch failed | Tests failed |
|---|---|---|---|
| Exp 0: untrained | 2 | 29 | 9 |
| Exp 1: 52 records | 2 | 22 | 16 |
| **Exp 2b: 222 records** | **4** | 17 | 19 |

- Resolved: records 012, 072, 076, 077. 072 and 076 were also solved by
  Exp 1.
- In both Exp 1 and Exp 2b, 6 of 40 diffs remove the same line as the
  reference fix, i.e. touch the buggy line.

**Observations**
- 4/40 vs 2/40 is a difference of two bugs: within noise for 40 examples.
- On validation, the best checkpoint (1/38) is no better than the untrained
  model (1/38).
- The format keeps improving with training (patches rejected: 29 → 22 → 17),
  but the model does not get better at finding the buggy line (6/40 in both
  runs). The extra records did not change that.
- The lowest validation loss (checkpoint-56) resolved 0/38: loss on the
  reference diff does not predict whether the model's own diff fixes the bug.

**Conclusion.** Four times more training records, at this model size and with
these settings, gave no clear improvement. The limit is finding the bug, not
writing the diff.

**Predictions and results:** `predictions/exp2b_ckpt*_validation.jsonl`,
`predictions/exp2b_ckpt28_test40.jsonl`, `predictions/exp0_validation38.jsonl`;
`results/exp2b_*`, `results/exp0_validation38/`.

---

## Exp 2 — 300-record dataset with augmentation (2026-12-04)

**Question.** Does augmentation (a wider-excerpt copy of each training record)
help, compared with Exp 2b?

**Inputs**
- Code: sft-trial commit `4ce9d07` plus uncommitted `LAB_BOOK.md` / `.gitignore`
  changes; `train.py` unchanged.
- Dataset: generator commit `0659f8b`, `train_augmented.jsonl`
  (444 rows = 222 records + 222 wider copies; 38 validation / 40 test).
  Masking check: ok on 444 examples.
- Model and training settings: as Exp 1 and 2b → 56 steps per epoch, 224 total.
- Checkpoints: `out/exp2-qwen1.5b-lora/checkpoint-56`, `-112`, `-168`, `-224`.

**Training**
- 15 min 55 s, peak 2.15 GiB VRAM.
- Training loss 0.34 → 0.03. Validation loss by epoch: **0.133**, 0.147,
  0.169, 0.179 (lowest after epoch 1, then rising steadily: overfitting).

**Checkpoint choice (validation, 38 bugs)**

| Checkpoint | Epoch | Resolved | Patch failed | Tests failed |
|---|---|---|---|---|
| checkpoint-56 | 1 | **2** (chosen) | 18 | 18 |
| checkpoint-112 | 2 | 0 | 19 | 19 |
| checkpoint-168 | 3 | 1 | 19 | 18 |
| checkpoint-224 | 4 | 0 | 21 | 17 |

`checkpoint-112` has had the same number of steps as Exp 2b's final
checkpoint; it resolved 0/38, like Exp 2b's.

**Test (40 bugs, scored once with checkpoint-56)**

| Run | Resolved | Patch failed | Tests failed | Touches the buggy line |
|---|---|---|---|---|
| Exp 0: untrained | 2 | 29 | 9 | 7 |
| Exp 1: 52 records | 2 | 22 | 16 | 6 |
| Exp 2b: 222 records | 4 | 17 | 19 | 6 |
| **Exp 2: 222 records + augmentation** | **2** | 21 | 17 | 7 |

- Resolved: records 076 (also solved by Exp 1 and 2b) and 191 (new).
- "Touches the buggy line" = the diff removes a line that the reference fix
  removes.

**Observations**
- 2/40 vs 4/40 (Exp 2b): within noise. Augmentation did not help.
- Every fine-tuned run scores 2–4/40, the same range as the untrained model.
- In all three fine-tuned runs the best checkpoint (on validation bugs
  resolved) was after the first epoch. In Exp 2b and Exp 2 the validation loss
  also rose after epoch 1 or 2: further epochs mostly memorise the training
  set.
- The model finds the buggy line in 6–7 of 40 bugs whatever the data. That is
  the bottleneck, not the output format.

**Conclusion.** With Qwen2.5-Coder-1.5B and these settings, neither more
records (Exp 2b) nor augmentation (Exp 2) improved bug fixing beyond noise.
The next variable to change is the model size (for example
Qwen2.5-Coder-3B with the same data and settings), and training for fewer
epochs (one or two), since the first epoch was always the best.

**Predictions and results:** `predictions/exp2_ckpt*_validation.jsonl`,
`predictions/exp2_ckpt56_test40.jsonl`; `results/exp2_*`.

---

## Exp 3 — 3B model (2026-12-04)

**Question.** Is the model size the limit? Same as Exp 2b (the best 1.5B run
on test) with one change: Qwen2.5-Coder-3B-Instruct instead of 1.5B.

**Inputs**
- Code: sft-trial commit `4ce9d07` plus uncommitted `LAB_BOOK.md` / `.gitignore`
  changes; `train.py` unchanged (its output folder is still named
  `out/qwen-coder-1.5b-lora`; moved afterwards).
- Model: Qwen2.5-Coder-3B-Instruct, downloaded 2026-12-04 to
  `models/qwen2.5-coder-3b-instruct` (license: Qwen Research, not Apache 2.0).
- Dataset: generator commit `0659f8b`, `TRAIN_FILE=train.jsonl`
  (222 / 38 / 40). Masking check: ok on 222 examples.
- Training settings: as Exp 2b → 28 steps per epoch, 112 total.
- Checkpoints: `out/exp3-qwen3b-lora/checkpoint-28`, `-56`, `-84`, `-112`.

**Training**
- 11 min 36 s, peak 3.37 GiB VRAM.
- Training loss 0.39 → 0.04. Validation loss by epoch: 0.121, **0.115**,
  0.123, 0.123 (lower than any 1.5B run, whose best was 0.133).

**Checkpoint choice (validation, 38 bugs)**

| Checkpoint | Epoch | Resolved | Patch failed | Tests failed |
|---|---|---|---|---|
| checkpoint-28 | 1 | **4** (chosen) | 16 | 18 |
| checkpoint-56 | 2 | 2 | 18 | 18 |
| checkpoint-84 | 3 | 1 | 21 | 16 |
| checkpoint-112 | 4 | 3 | 21 | 14 |
| Untrained 3B (Exp 3-base) | — | 0 | 24 | 14 |

Every 3B checkpoint resolved at least one validation bug; the best 1.5B
checkpoint of Exp 2b resolved 1.

**Test (40 bugs, scored once with checkpoint-28)**

| Run | Resolved | Patch failed | Tests failed | Touches the buggy line |
|---|---|---|---|---|
| Exp 0: 1.5B untrained | 2 | 29 | 9 | 7 |
| Exp 2b: 1.5B, 222 records | 4 | 17 | 19 | 6 |
| Exp 3-base: 3B untrained | 3 | 30 | 7 | 5 |
| **Exp 3: 3B, 222 records** | **6** | 17 | 17 | 6 |

- Resolved: records 021, 072, 076, 077, 191, 212. Four of them were solved by
  some 1.5B run (072, 076, 077 by Exp 2b; 191 by Exp 2); 021 and 212 by the
  untrained 3B model.
- Exp 3-base resolves 021, 059, 212.

**Observations**
- Best test score so far (6/40), but 6 vs 4 (Exp 2b) on 40 bugs is still
  within noise on its own.
- Validation and test point the same way: summed over both (78 bugs), the
  fine-tuned 3B resolves 10, Exp 2b 5, the untrained 3B 3. The validation
  number is slightly optimistic, since it was used to choose the checkpoint.
- Fine-tuning helped the 3B model more than the 1.5B: 3 → 6 on test and
  0 → 4 on validation, against 2 → 4 and 1 → 1 for the 1.5B.
- "Touches the buggy line" did not rise (6/40). The extra solved bugs come
  from writing correct fixes once the line is found, not from finding more
  buggy lines.
- Again the first epoch was the best checkpoint; validation loss was lowest
  after epoch 2.

**Conclusion.** The first result that looks like a real improvement over
the untrained model, but still within noise on 40 bugs. Model size matters
more than the amount of data so far. To be sure, a larger test set or several
seeds would be needed.

**Predictions and results:** `predictions/exp3base_*.jsonl`,
`predictions/exp3_ckpt*_validation.jsonl`, `predictions/exp3_ckpt28_test40.jsonl`;
`results/exp3base_*`, `results/exp3_*`.

---

## Exp 4 — repeat Exp 2b and Exp 3 with other seeds (2026-12-04)

**Question.** Is Exp 3's 6/40 vs Exp 2b's 4/40 a real difference, or the luck
of one training run? The seed changes the LoRA starting weights and the order
of the training examples; generation stays greedy.

**Plan**
- Same as Exp 2b (1.5B) and Exp 3 (3B): `train.jsonl` (222), same settings.
  Only the seed changes: 43 and 44 (Exp 2b and 3 used 42).
- Runner: `./run_seed.sh <name> <seed>`. `train.py` now reads `SEED` and `OUT`
  from the environment; the defaults (42, `out/qwen-coder-1.5b-lora`) are
  unchanged, so earlier runs are reproduced as before.
- Checkpoint choice, fixed before running: most validation bugs resolved; on a
  tie, the earliest checkpoint. Test scored once with it.
- Report mean and range over the three seeds (42, 43, 44) for each model.

**Results by seed** (validation /38 at the chosen checkpoint; test /40)

| Model | Seed | Chosen checkpoint | Validation | Test | Test: patch failed | Test: tests failed |
|---|---|---|---|---|---|---|
| 1.5B | 42 (Exp 2b) | 28 | 1 | 4 | 17 | 19 |
| 1.5B | 43 | 28 | 1 | 3 | 27 | 10 |
| 1.5B | 44 | 28 | 1 | 1 | 19 | 20 |
| 3B | 42 (Exp 3) | 28 | 4 | 6 | 17 | 17 |
| 3B | 43 | 56 | 4 | 2 | 20 | 18 |
| 3B | 44 | 56 | 4 | 6 | 13 | 21 |

| Model | Validation, mean (range) | Test, mean (range) | Untrained (val / test) |
|---|---|---|---|
| 1.5B | 1.0 (1–1) | 2.7 (1–4) | 1 / 2 |
| 3B | 4.0 (4–4) | 4.7 (2–6) | 0 / 3 |

- Training: 1.5B ~6 min and 2.11 GiB peak per run; 3B ~12 min and 3.37 GiB.
  Validation loss lowest after epoch 2 in all four runs.

**Correction during the run.** `run_seed.sh` first ordered checkpoints as
text (112, 28, 56, 84), so on a tie it did not take the earliest checkpoint as
the rule says. This affected only 1.5B seed 43 (checkpoints 28, 84 and 112 tied
at 1/38): it chose `checkpoint-112` and scored test 2/40. The script was fixed
(`sort -V`) and test was scored with the rule's choice, `checkpoint-28`:
3/40, the number used above. Both results are kept in `results/`.

**Observations**
- Validation separates the models clearly: the 3B resolves 4/38 in every seed,
  the 1.5B 1/38 in every seed (the same as the untrained 1.5B).
- On test the 3B is ahead on average (4.7 vs 2.7) but the ranges overlap:
  3B seed 43 scored 2/40, below the 1.5B's best. One training run moves the
  test score by up to ±2 bugs, so single runs cannot compare models of similar
  strength.
- Fine-tuning the 1.5B does not beat its untrained model (mean 2.7 vs 2 on
  test, 1 vs 1 on validation). Fine-tuning the 3B does (4.7 vs 3 on test,
  4 vs 0 on validation).
- The best checkpoint was epoch 1 for 1.5B and for 3B seed 42, but epoch 2
  for 3B seeds 43 and 44. Training for only one epoch is not supported.

**Conclusion.** Model size matters: the fine-tuned 3B is consistently better on
validation and better on average on test; the 1.5B gains nothing reliable from
fine-tuning. Test differences of 2 bugs between single runs are noise; compare
means over seeds.

**Predictions and results:** `predictions/exp4-*`, `results/exp4-*`; training
logs `exp4-*_train.log` (not committed); checkpoints `out/exp4-*`.

