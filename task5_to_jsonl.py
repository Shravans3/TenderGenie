
import csv
import json
from pathlib import Path

# Main dataset directory
BASE_DIR = Path("task5_tender_dataset")

# Input folders
LABELS_DIR = BASE_DIR / "labels"
QUESTIONS_DIR = BASE_DIR / "questions"

# Output files
LABELS_OUTPUT = LABELS_DIR / "page_labels.jsonl"
QUESTIONS_OUTPUT = QUESTIONS_DIR / "all_questions.jsonl"


def convert_csv_to_jsonl(csv_files, output_file):
    total_records = 0

    with output_file.open("w", encoding="utf-8") as jsonl_file:

        for csv_file in csv_files:
            with csv_file.open(
                "r", encoding="utf-8-sig", newline=""
            ) as input_file:

                reader = csv.DictReader(input_file)

                if not reader.fieldnames:
                    raise ValueError(
                        f"Missing CSV header: {csv_file.name}"
                    )

                for row in reader:

                    # Skip completely empty rows
                    if not any(
                        value and value.strip()
                        for value in row.values()
                        if value is not None
                    ):
                        continue

                    # Convert dictionary to JSON
                    json_line = json.dumps(
                        row,
                        ensure_ascii=False
                    )

                    # Write one JSON object per line
                    jsonl_file.write(json_line + "\n")

                    total_records += 1

    print(f"Created: {output_file}")
    print(f"Total records: {total_records}\n")

    return total_records


# 1. Convert all page labels into one JSONL file
label_csv_files = [LABELS_DIR / "page_labels.csv"]

label_count = convert_csv_to_jsonl(
    label_csv_files,
    LABELS_OUTPUT
)


# 2. Combine all 10 question CSV files into one JSONL file
question_csv_files = sorted(
    QUESTIONS_DIR.glob("T*_questions.csv")
)

if len(question_csv_files) != 10:
    raise ValueError(
        f"Expected 10 question CSV files, found {len(question_csv_files)}"
    )

question_count = convert_csv_to_jsonl(
    question_csv_files,
    QUESTIONS_OUTPUT
)


print("----- CONVERSION SUMMARY -----")
print(f"Total page labels: {label_count}")
print(f"Total questions: {question_count}")
print("JSONL conversion completed!")

