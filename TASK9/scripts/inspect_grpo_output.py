
import torch

from datasets import load_from_disk
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_PATH = "TASK8/outputs/task8b_lora"
DATASET_PATH = "TASK9/dataset/grpo_hf"

torch.set_num_threads(4)

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

print("Loading base model...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float32,
    low_cpu_mem_usage=True
)

print("Loading GRPO adapter...")
model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_PATH
)

model.eval()

dataset = load_from_disk(DATASET_PATH)

prompt = dataset[0]["prompt"]
print("\nPROMPT START:")
print(prompt[:1000])

print("\nPROMPT END:")
print(prompt[-2000:])

print("\nPROMPT TOKEN COUNT:")
print(len(tokenizer.encode(prompt)))

print("\nEXPECTED TARGET:")
print(dataset[0]["target"])

inputs = tokenizer(
    prompt,
    return_tensors="pt",
    truncation=True,
    max_length=2048
)

print("\nGenerating two sample answers...")

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=True,
        temperature=0.7,
        num_return_sequences=2,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id
    )

for index, output in enumerate(outputs):
    generated_tokens = output[inputs["input_ids"].shape[1]:]

    answer = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    print(f"\n{'=' * 50}")
    print(f"GENERATED ANSWER {index + 1}")
    print(answer)
