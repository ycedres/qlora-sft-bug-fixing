import json, os, pathlib

src = pathlib.Path(os.environ["DATASET_REPO"]) / "data" / "sft"
dst = pathlib.Path("data"); dst.mkdir(exist_ok=True)
for split in ("train", "validation", "test"):
    rows = [json.loads(l) for l in open(src / f"{split}.jsonl")]
    with open(dst / f"{split}.jsonl", "w") as f:
        for r in rows:
            m = r["messages"]
            assert [x["role"] for x in m] == ["system", "user", "assistant"]
            f.write(json.dumps({"prompt": m[:2], "completion": m[2:]}) + "\n")
    print(split, len(rows))   # expect 52 / 21 / 27
