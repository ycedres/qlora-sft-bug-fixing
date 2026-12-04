#!/usr/bin/env bash
# Train one model with one seed, choose a checkpoint on validation, score test once.
# Usage: ./run_seed.sh <name> <seed>     e.g. ./run_seed.sh exp4-3b 43
# Needs MODEL, DATASET_REPO, SALT_REF set and data/ prepared (prepare_data.py).
# Choice rule: most validation bugs resolved; on a tie, the earliest checkpoint.
set -euo pipefail
name=$1; seed=$2; run=${name}-s${seed}
out=out/$run
[ -e "$out" ] && { echo "$out exists"; exit 1; }
OUT=$out SEED=$seed python train.py > ${run}_train.log 2>&1
best=""; best_n=-1
for ck in $(ls -d $out/checkpoint-* | sort -V); do
  c=${ck##*-}
  python generate.py --split validation --adapter $ck --out predictions/${run}_ckpt${c}_validation.jsonl \
    > predictions/${run}_ckpt${c}_validation.gen.log 2>&1
  python3 evaluate.py --split validation --predictions predictions/${run}_ckpt${c}_validation.jsonl \
    --out results/${run}_ckpt${c}_validation > /dev/null 2>&1
  n=$(python3 -c "import json;print(json.load(open('results/${run}_ckpt${c}_validation/summary.json'))['resolved'])")
  echo "$run checkpoint-$c validation $n/38"
  if [ "$n" -gt "$best_n" ]; then best_n=$n; best=$c; fi
done
python generate.py --split test --adapter $out/checkpoint-$best --out predictions/${run}_ckpt${best}_test40.jsonl \
  > predictions/${run}_ckpt${best}_test40.gen.log 2>&1
python3 evaluate.py --split test --predictions predictions/${run}_ckpt${best}_test40.jsonl \
  --out results/${run}_ckpt${best}_test40 2>&1 | tail -1 | sed "s/^/$run checkpoint-$best test /"
