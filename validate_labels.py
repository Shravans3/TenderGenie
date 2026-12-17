
from pathlib import Path
import csv

BASE_DIR = Path(__file__).resolve().parent

LABEL_FILE = (
    BASE_DIR / "task5_tender_dataset"
    / "labels" / "page_labels.csv"
)

IMAGE_BASE = (
    BASE_DIR / "task5_tender_dataset"
    / "rendered_pages"
)

ALLOWED_LABELS = {
    "boq",
    "clauses",
    "stamps_signatures",
    "poor_scan",
    "form",
    "rotated",
    "other_script",
    "clean_text",
}

REQUIRED_COLUMNS = {
    "tender_id",
    "page_number",
    "image_filename",
    "label",
}

errors = []
seen_pages = set()
valid_count = 0

# Check whether CSV exists
if not LABEL_FILE.exists():
    raise FileNotFoundError(f"CSV not found: {LABEL_FILE}")

# Read CSV
with open(LABEL_FILE, "r", encoding="utf-8", newline="") as file:
    reader = csv.DictReader(file)

    # Check required columns
    if not reader.fieldnames:
        raise ValueError("CSV is empty or has no header.")

    missing_columns = REQUIRED_COLUMNS - set(reader.fieldnames)

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    rows = list(reader)

print(f"Total labelled pages: {len(rows)}")

# Validate each row
for row_number, row in enumerate(rows, start=2):

    tender_id = (row["tender_id"] or "").strip()
    page_number = (row["page_number"] or "").strip()
    image_filename = (row["image_filename"] or "").strip()
    label = (row["label"] or "").strip()

    # Check empty fields
    if not all([tender_id, page_number, image_filename, label]):
        errors.append(f"Row {row_number}: Empty field found.")
        continue

    # Check page number
    try:
        page_number_int = int(page_number)
        if page_number_int < 1:
            raise ValueError
    except ValueError:
        errors.append(f"Row {row_number}: Invalid page number.")
        continue

    # Check duplicate tender-page combination
    page_key = (tender_id, page_number_int)

    if page_key in seen_pages:
        errors.append(
            f"Row {row_number}: Duplicate page {tender_id}, {page_number}"
        )
        continue

    seen_pages.add(page_key)

    # Check label
    if label not in ALLOWED_LABELS:
        errors.append(
            f"Row {row_number}: Invalid label '{label}'"
        )
        continue

    # Check image
    image_path = IMAGE_BASE / tender_id / image_filename

    if not image_path.exists():
        errors.append(
            f"Row {row_number}: Missing image {image_path}"
        )
        continue

    valid_count += 1

# Final report
print("\n----- VALIDATION SUMMARY -----")
print(f"Total rows: {len(rows)}")
print(f"Valid rows: {valid_count}")
print(f"Errors found: {len(errors)}")

if errors:
    print("\n----- ERRORS -----")
    for error in errors:
        print(error)
else:
    print("\nAll labels and images are valid!")
