
import json
import os
import re
import time

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


# 1. Configuration
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TEST_FILE = os.path.join(
    BASE_DIR, "dataset", "task8b", "test.jsonl"
)

RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

OUTPUT_FILE = os.path.join(
    RESULTS_DIR, "task8b_baseline_predictions.jsonl"
)


# 2. Load test examples
rows = []

with open(TEST_FILE, "r", encoding="utf-8") as file:
    for line in file:
        rows.append(json.loads(line))

print("Test examples:", len(rows))


# 3. Load original model
print("\nLoading tokenizer and model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float32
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

    print(f"Completed {index}/{len(rows)}: {row['example_id']}")


# 5. Save predictions
with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    for result in results:
        file.write(json.dumps(result, ensure_ascii=False) + "\n")


# 6. Calculate per-field exact match
fields = [
    "tender_number",
    "bid_end_date",
    "emd_amount",
    "organisation"
]

def parse_json(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
    return None


parsed_results = []

for result in results:
    prediction = parse_json(result["prediction_text"])

    parsed_results.append({
        **result,
        "prediction": prediction
    })


print("\nBASELINE FIELD EXACT MATCH")
print("-" * 45)

for field in fields:
    correct = 0

    for result in parsed_results:
        prediction = result["prediction"]

        if (
            prediction is not None
            and field in prediction
            and prediction[field] == result["target"][field]
        ):
            correct += 1

    accuracy = correct / len(results) * 100

    print(
        f"{field}: {correct}/{len(results)} "
        f"({accuracy:.2f}%)"
    )


print("\nTotal inference time:", round(time.time() - start_time, 2), "seconds")
print("Predictions saved to:", OUTPUT_FILE)
