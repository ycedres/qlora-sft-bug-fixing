import json, os
from datasets import load_dataset
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer

MODEL = os.environ["MODEL"]
tok = AutoTokenizer.from_pretrained(MODEL)
ds = load_dataset("json", data_files={"train": "data/train.jsonl"})["train"]

lengths = [len(tok.apply_chat_template(r["prompt"] + r["completion"], tokenize=True, return_dict=True)["input_ids"]) for r in ds]
print("longest example:", max(lengths), "tokens")   # must be under max_length

cfg = SFTConfig(output_dir="out/masking-check", max_length=2048,
                completion_only_loss=True, per_device_train_batch_size=1, report_to=[])
trainer = SFTTrainer(model=MODEL, args=cfg, train_dataset=ds, processing_class=tok)

targets = {r["completion"][0]["content"].strip() for r in ds}
checked = 0
for batch in trainer.get_train_dataloader():
    for ids, labels in zip(batch["input_ids"], batch["labels"]):
        trained = tok.decode(ids[labels != -100], skip_special_tokens=True).strip()
        assert trained in targets, "loss covers more than the diff:\n" + trained[:300]
        checked += 1
print("masking ok on", checked, "examples")   # expect 444 (222 with TRAIN_FILE=train.jsonl)
