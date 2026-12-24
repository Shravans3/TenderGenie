import time
import os
import psutil
import torch

from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

process = psutil.Process(os.getpid())

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

model.eval()

question = "What does EMD mean in a government tender?"

messages = [
    {"role": "user", "content": question}
]

inputs = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_tensors="pt",
    return_dict=True
)

start = time.time()

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=80,
        do_sample=False
    )

elapsed = time.time() - start

answer = tokenizer.decode(
    outputs[0][inputs["input_ids"].shape[1]:],
    skip_special_tokens=True
)

print("\nAnswer:", answer)
print("Inference time:", round(elapsed, 2), "seconds")
print(
    "Process RAM:",
    round(process.memory_info().rss / 1024**2, 2),
    "MB"
)
