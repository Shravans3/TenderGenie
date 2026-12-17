
from pathlib import Path
import csv

BASE_DIR = Path(__file__).resolve().parent

QUESTION_DIR = (
    BASE_DIR / "task5_tender_dataset" / "questions"
)

REQUIRED_COLUMNS = {
    "tender_id",
    "question",
    "answer",
    "source_page",
    "supporting_passage",
}

total_questions = 0
errors = []

# Check all 10 tender question files
for tender_number in range(1, 11):

    tender_id = f"T{tender_number:03d}"

    csv_path = QUESTION_DIR / f"{tender_id}_questions.csv"

    if not csv_path.exists():
        errors.append(f"{tender_id}: File missing")
        continue

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames:
            errors.append(f"{tender_id}: Missing CSV header")
            continue

        missing_columns = REQUIRED_COLUMNS - set(reader.fieldnames)

        if missing_columns:
            errors.append(
                f"{tender_id}: Missing columns {missing_columns}"
            )
            continue

        rows = list(reader)

    question_count = len(rows)
    total_questions += question_count

    if question_count != 10:
        errors.append(
            f"{tender_id}: Expected 10 questions, found {question_count}"
        )

    for row_number, row in enumerate(rows, start=2):

        for column in REQUIRED_COLUMNS:
            if not (row.get(column) or "").strip():
                errors.append(
                    f"{tender_id}, row {row_number}: "
                    f"Empty {column}"
                )

        try:
            if int(row["source_page"]) < 1:
                raise ValueError
        except ValueError:
            errors.append(
                f"{tender_id}, row {row_number}: Invalid source page"
            )

    print(f"{tender_id}: {question_count} questions")

print("\n----- QUESTION VALIDATION SUMMARY -----")
print(f"Total questions: {total_questions}")
print(f"Expected questions: 100")
print(f"Errors found: {len(errors)}")

if errors:
    print("\n----- ERRORS -----")
    for error in errors:
        print(error)
else:
    print("\nAll question CSV files passed structural validation!")

