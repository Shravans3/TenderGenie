
import json
from datasets import Dataset

SOURCE = "TASK9/dataset/grpo_train.jsonl"
OUTPUT = "TASK9/dataset/grpo_hf"

records = []

with open(SOURCE, "r", encoding="utf-8") as file:
    for line in file:
        record = json.loads(line)

        records.append({
            "prompt": [
                {
                    "role": "user",
                    "content": record["input"]
                }
            ],
            "target": record["target"],
            "tender_id": record["tender_id"],
            "example_id": record["example_id"]
        })

dataset = Dataset.from_list(records)

dataset.save_to_disk(OUTPUT)

print("\nGRPO DATASET CREATED")
print("Number of examples:", len(dataset))
print("Columns:", dataset.column_names)

print("\nFIRST PROMPT:")
print(dataset[0]["prompt"])

print("\nFIRST TARGET:")
print(dataset[0]["target"])

print("\nFIRST EXAMPLE ID:")
print(dataset[0]["example_id"])
