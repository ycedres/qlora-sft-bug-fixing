import argparse, json, os, pathlib, sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

REPO = pathlib.Path(os.environ["DATASET_REPO"])
sys.path.insert(0, str(REPO))
from generator.prompt import render_user_prompt

ap = argparse.ArgumentParser()
ap.add_argument("--split", choices=["validation", "test"], required=True)
ap.add_argument("--adapter", help="LoRA adapter dir; omit for the untrained model")
ap.add_argument("--out", required=True)
a = ap.parse_args()

MODEL = os.environ["MODEL"]
tok = AutoTokenizer.from_pretrained(MODEL)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map={"": 0})
if a.adapter:
    model = PeftModel.from_pretrained(model, a.adapter)
model.eval()

recs = [json.loads(l) for l in open(REPO / "data/splits" / f"{a.split}.jsonl")]
chats = [json.loads(l)["messages"] for l in open(REPO / "data/sft" / f"{a.split}.jsonl")]
assert len(recs) == len(chats)
pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
with open(a.out, "w") as f:
    for rec, m in zip(recs, chats):
        assert m[1]["content"] == render_user_prompt(rec), rec["id"]
        enc = tok.apply_chat_template(m[:2], add_generation_prompt=True, return_tensors="pt", return_dict=True).to(0)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=512, do_sample=False)
        text = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        start = text.find("--- a/")
        diff = (text[start:] if start >= 0 else text).split("```")[0]
        diff = diff if diff.endswith("\n") else diff + "\n"
        f.write(json.dumps({"id": rec["id"], "raw": text, "diff": diff}) + "\n")
        print(rec["id"], "diff" if start >= 0 else "NO DIFF")
