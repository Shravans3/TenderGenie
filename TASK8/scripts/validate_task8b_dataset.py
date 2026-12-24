
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "TASK8" / "dataset" / "task8b"

EXPECTED_KEYS = {
    "tender_number",
    "bid_end_date",
    "emd_amount",
    "organisation"
}


def load_jsonl(path):
    rows = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{path.name}, line {line_number}: {error}"
                )
    return rows


train = load_jsonl(DATA_DIR / "train.jsonl")
test = load_jsonl(DATA_DIR / "test.jsonl")

errors = []

# Check counts.
if len(train) != 35:
    errors.append(f"Expected 35 training examples, got {len(train)}")

if len(test) != 15:
    errors.append(f"Expected 15 testing examples, got {len(test)}")

# Check tender separation.
train_tenders = {row["tender_id"] for row in train}
test_tenders = {row["tender_id"] for row in test}

overlap = train_tenders.intersection(test_tenders)

if overlap:
    errors.append(f"Tender leakage detected: {overlap}")

# Check every target and example.
for split_name, rows in [("train", train), ("test", test)]:
    for row in rows:
        try:
            target = json.loads(row["output"])

            if set(target.keys()) != EXPECTED_KEYS:
                errors.append(
                    f"{row['example_id']}: incorrect target fields"
                )

            if not row.get("input", "").strip():
                errors.append(f"{row['example_id']}: empty input")

            if row["target"] != target:
                errors.append(
                    f"{row['example_id']}: target/output mismatch"
                )

        except (KeyError, json.JSONDecodeError) as error:
            errors.append(f"{row.get('example_id', 'unknown')}: {error}")

# Check five examples per tender.
all_rows = train + test
counts = Counter(row["tender_id"] for row in all_rows)

for tender_id, count in counts.items():
    if count != 5:
        errors.append(
            f"{tender_id}: expected 5 examples, got {count}"
        )

# Check that inputs are not exact duplicates.
input_counts = Counter(row["input"] for row in all_rows)
duplicate_inputs = sum(
    count - 1 for count in input_counts.values() if count > 1
)

print("TRAIN examples:", len(train))
print("TEST examples:", len(test))
print("TRAIN tenders:", len(train_tenders))
print("TEST tenders:", len(test_tenders))
print("Tender overlap:", overlap)
print("Unique inputs:", len(input_counts))
print("Exact duplicate inputs:", duplicate_inputs)

print("\nExamples per tender:")
for tender_id, count in sorted(counts.items()):
    print(f"{tender_id}: {count}")

if errors:
    print("\nVALIDATION FAILED")
    for error in errors:
        print("-", error)
else:
    print("\nSTRUCTURAL VALIDATION PASSED")
