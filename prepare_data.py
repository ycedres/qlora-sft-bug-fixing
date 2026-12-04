import json, os, pathlib

# Training file from the dataset repo: train_augmented.jsonl (default; train
# records plus wide-excerpt copies) or train.jsonl (TRAIN_FILE=train.jsonl).
# Validation and test are never augmented.
train_file = os.environ.get("TRAIN_FILE", "train_augmented.jsonl")
src = pathlib.Path(os.environ["DATASET_REPO"]) / "data" / "sft"
dst = pathlib.Path("data"); dst.mkdir(exist_ok=True)
for split, name in (("train", train_file), ("validation", "validation.jsonl"),
                    ("test", "test.jsonl")):
    rows = [json.loads(l) for l in open(src / name)]
    with open(dst / f"{split}.jsonl", "w") as f:
        for r in rows:
            m = r["messages"]
            assert [x["role"] for x in m] == ["system", "user", "assistant"]
            f.write(json.dumps({"prompt": m[:2], "completion": m[2:]}) + "\n")
    print(split, name, len(rows))   # expect 444 / 38 / 40 (train.jsonl: 222)
