import os, torch
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

MODEL = os.environ["MODEL"]
OUT = os.environ.get("OUT", "out/qwen-coder-1.5b-lora")
SEED = int(os.environ.get("SEED", "42"))

tok = AutoTokenizer.from_pretrained(MODEL)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb,
                                             device_map={"": 0}, dtype=torch.bfloat16)
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                  target_modules="all-linear", task_type="CAUSAL_LM")

ds = load_dataset("json", data_files={"train": "data/train.jsonl",
                                      "validation": "data/validation.jsonl"})

cfg = SFTConfig(
    output_dir=OUT,
    num_train_epochs=4,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_steps=0.1,            # a float below 1 is a ratio of total steps
    bf16=True,
    gradient_checkpointing=True,
    optim="paged_adamw_8bit",
    max_length=2048,
    completion_only_loss=True,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_steps=1,
    seed=SEED,
    report_to=[],
)

trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds["train"],
                     eval_dataset=ds["validation"], processing_class=tok, peft_config=lora)
trainer.train()
trainer.save_model(f"{OUT}/final")
print("peak VRAM GiB:", round(torch.cuda.max_memory_allocated() / 2**30, 2))
