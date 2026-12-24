
import os
import json
import re
import time

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


# 1. Configuration

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

TEST_FILE = os.path.join(
    BASE_DIR, "dataset", "task8b", "test.jsonl"
)

ADAPTER_DIR = os.path.join(
    BASE_DIR, "outputs", "task8b_lora"
)

RESULTS_DIR = os.path.join(
    BASE_DIR, "results"
)

os.makedirs(RESULTS_DIR, exist_ok=True)

OUTPUT_FILE = os.path.join(
    RESULTS_DIR, "task8b_lora_predictions.jsonl"
)


# 2. Load test dataset

rows = []

with open(TEST_FILE, "r", encoding="utf-8") as file:
    for line in file:
        rows.append(json.loads(line))

print("Test examples:", len(rows))


# 3. Load base model and LoRA adapter

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)

print("Loading base model...")

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float32
)

print("Loading trained LoRA adapter...")

model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_DIR
)

model.eval()


# 4. Generate predictions

results = []

start_time = time.time()

for index, row in enumerate(rows, start=1):

    messages = [
        {
            "role": "user",
            "content": row["input"]
        }
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
        truncation=True,
        max_length=2048
    )

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=160,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    generated = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    ).strip()

    results.append({
        "tender_id": row["tender_id"],
        "example_id": row["example_id"],
        "target": row["target"],
        "prediction_text": generated
    })

    print(
        f"Completed {index}/{len(rows)}: "
        f"{row['example_id']}"
    )


inference_time = time.time() - start_time


# 5. Parse generated JSON

def parse_json(text):

    try:
        return json.loads(text)

    except json.JSONDecodeError:

        match = re.search(
            r"\{.*\}",
            text,
            re.DOTALL
        )

        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass

    return None


# 6. Calculate exact-match accuracy

fields = [
    "tender_number",
    "bid_end_date",
    "emd_amount",
    "organisation"
]

correct_counts = {field: 0 for field in fields}

for result in results:

    prediction = parse_json(result["prediction_text"])
    target = result["target"]

    result["prediction"] = prediction

    if prediction is None:
        continue

    for field in fields:

        if (
            field in prediction
            and prediction[field] == target[field]
        ):
            correct_counts[field] += 1


# 7. Print results

print("\nTASK 8B LoRA FIELD EXACT MATCH")
print("-" * 45)

for field in fields:

    correct = correct_counts[field]
    accuracy = correct / len(results) * 100

    print(
        f"{field}: {correct}/{len(results)} "
        f"({accuracy:.2f}%)"
    )


# 8. Save predictions

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

    for result in results:

        file.write(
            json.dumps(result, ensure_ascii=False) + "\n"
        )


print("\nTotal inference time:", round(inference_time, 2), "seconds")
print("Predictions saved to:", OUTPUT_FILE)
