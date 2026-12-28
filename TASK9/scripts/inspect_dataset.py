
import json

DATASET_PATH = "TASK8/dataset/task8b/train.jsonl"

with open(DATASET_PATH, "r", encoding="utf-8") as file:
    for index, line in enumerate(file):
        record = json.loads(line)

        print(f"\nExample {index + 1}")
        print("Tender ID:", record["tender_id"])
        print("Example ID:", record["example_id"])
        print("Input length:", len(record["input"]))
        print("Input preview:", record["input"][:250])
        print("Output:", record["output"])
        print("Target:", record["target"])

        if index == 1:
            break

