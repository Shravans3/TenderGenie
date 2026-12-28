
import json
import re

FILES = [
    "TASK8/dataset/task8b/train.jsonl",
    "TASK8/dataset/task8b/test.jsonl"
]

pattern = re.compile(r"GEM/\d{4}/B/\d+", re.IGNORECASE)

total = 0
mismatches = 0

for path in FILES:
    print(f"\n{'=' * 60}")
    print("Checking:", path)

    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            total += 1

            target = record["target"]
            expected = target.get("tender_number")

            found = list(dict.fromkeys(
                pattern.findall(record["input"])
            ))

            if expected and expected.upper() not in [
                number.upper() for number in found
            ]:
                mismatches += 1

                print("\nMISMATCH FOUND")
                print("Tender:", record["tender_id"])
                print("Example:", record["example_id"])
                print("Target:", expected)
                print("Numbers in input:", found)

print("\n" + "=" * 60)
print("AUDIT SUMMARY")
print("Total examples:", total)
print("Potential mismatches:", mismatches)
print("Potentially matching examples:", total - mismatches)

