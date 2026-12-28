
import json
import re

DATASET_PATH = "TASK8/dataset/task8b/train.jsonl"

with open(DATASET_PATH, "r", encoding="utf-8") as file:
    for line in file:
        record = json.loads(line)

        if record["tender_id"] == "T001":
            print("\nExample:", record["example_id"])
            print("Target:", record["target"])

            matches = list(
                re.finditer(
                    r"GEM/\d{4}/B/\d+",
                    record["input"],
                    re.IGNORECASE
                )
            )

            print("Tender numbers found in input:")

            for match in matches:
                start = max(0, match.start() - 100)
                end = min(len(record["input"]), match.end() + 100)
                print(record["input"][start:end].replace("\n", " "))


