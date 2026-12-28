
import json
import os
import re

SOURCE = "TASK8/dataset/task8b/train.jsonl"
OUTPUT = "TASK9/dataset/grpo_train.jsonl"

os.makedirs("TASK9/dataset", exist_ok=True)

corrected = 0
total = 0

with open(SOURCE, "r", encoding="utf-8") as infile, \
     open(OUTPUT, "w", encoding="utf-8") as outfile:

    for line in infile:
        record = json.loads(line)
        total += 1

        if record["tender_id"] == "T001":

            numbers = list(dict.fromkeys(
                re.findall(
                    r"GEM/\d{4}/B/\d+",
                    record["input"],
                    re.IGNORECASE
                )
            ))

            if len(numbers) != 1:
                raise ValueError(
                    f"Cannot safely correct {record['example_id']}: "
                    f"{numbers}"
                )

            old_number = record["target"]["tender_number"]
            new_number = numbers[0]

            record["target"]["tender_number"] = new_number
            corrected += 1

            print(
                record["example_id"],
                old_number,
                "->",
                new_number
            )

        outfile.write(json.dumps(record) + "\n")

print("\nDATASET PREPARATION COMPLETE")
print("Total examples:", total)
print("Corrected targets:", corrected)
print("Output:", OUTPUT)

