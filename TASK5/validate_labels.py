import csv
from pathlib import Path

import pymupdf

if __package__:
    from .task5_utils import find_tender_pdf, read_csv_rows
else:
    from task5_utils import find_tender_pdf, read_csv_rows


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR
LABEL_FILE = DATASET_DIR / "labels" / "page_labels.csv"
IMAGE_BASE = DATASET_DIR / "rendered_pages"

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
REQUIRED_COLUMNS = ("tender_id", "page_number", "image_filename", "label")


def validate_labels(
    dataset_dir: Path = DATASET_DIR,
) -> tuple[list[str], list[str], int]:
    label_file = dataset_dir / "labels" / "page_labels.csv"
    image_base = dataset_dir / "rendered_pages"
    errors = []
    warnings = []
    seen_pages = set()
    used_labels = set()
    valid_count = 0

    if not label_file.is_file():
        return [f"CSV not found: {label_file}"], warnings, valid_count

    try:
        headers, rows = read_csv_rows(label_file)
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        return [f"Cannot read labels CSV: {error}"], warnings, valid_count

    if not headers:
        return ["CSV is empty or has no header"], warnings, valid_count
    if len(headers) != len(set(headers)):
        return ["Duplicate CSV columns"], warnings, valid_count
    if set(headers) != set(REQUIRED_COLUMNS):
        missing = set(REQUIRED_COLUMNS) - set(headers)
        extra = set(headers) - set(REQUIRED_COLUMNS)
        return [
            f"Invalid CSV columns; missing={sorted(missing)}, "
            f"extra={sorted(extra)}"
        ], warnings, valid_count
    if not rows:
        return ["No page label rows found"], warnings, valid_count

    page_counts = {}
    for row_number, row in enumerate(rows, start=2):
        if None in row:
            errors.append(f"Row {row_number}: Extra CSV values")
            continue
        if any(row.get(column) is None for column in REQUIRED_COLUMNS):
            errors.append(f"Row {row_number}: Short CSV row")
            continue

        tender_id = (row["tender_id"] or "").strip()
        page_number_text = (row["page_number"] or "").strip()
        image_filename = (row["image_filename"] or "").strip()
        label = (row["label"] or "").strip()
        if not all((tender_id, page_number_text, image_filename, label)):
            errors.append(f"Row {row_number}: Empty field found")
            continue

        if tender_id not in {f"T{number:03d}" for number in range(1, 11)}:
            errors.append(f"Row {row_number}: Unknown tender_id {tender_id!r}")
            continue

        try:
            page_number = int(page_number_text)
        except ValueError:
            errors.append(f"Row {row_number}: Invalid page number")
            continue
        if page_number < 1:
            errors.append(f"Row {row_number}: Invalid page number")
            continue

        page_key = (tender_id, page_number)
        if page_key in seen_pages:
            errors.append(
                f"Row {row_number}: Duplicate page {tender_id}, "
                f"{page_number}"
            )
            continue
        seen_pages.add(page_key)

        expected_filename = f"page_{page_number:03d}.png"
        if image_filename != expected_filename:
            errors.append(
                f"Row {row_number}: image_filename must be "
                f"{expected_filename!r} for page_number {page_number}"
            )
            continue

        if label not in ALLOWED_LABELS:
            errors.append(f"Row {row_number}: Invalid label {label!r}")
            continue

        if tender_id not in page_counts:
            pdf_path = find_tender_pdf(dataset_dir, tender_id)
            if pdf_path is None:
                page_counts[tender_id] = None
            else:
                try:
                    with pymupdf.open(pdf_path) as document:
                        page_counts[tender_id] = len(document)
                except (pymupdf.FileDataError, OSError, RuntimeError) as error:
                    errors.append(
                        f"Row {row_number}: Cannot open {pdf_path.name}: "
                        f"{error}"
                    )
                    page_counts[tender_id] = None

        page_count = page_counts[tender_id]
        if page_count is None:
            errors.append(f"Row {row_number}: Source PDF missing or unreadable")
            continue
        if page_number > page_count:
            errors.append(
                f"Row {row_number}: Page {page_number} is outside "
                f"{tender_id}'s 1..{page_count} pages"
            )
            continue

        image_path = image_base / tender_id / expected_filename
        if not image_path.is_file():
            errors.append(f"Row {row_number}: Missing image {image_path}")
            continue

        valid_count += 1
        used_labels.add(label)

    unused_labels = sorted(ALLOWED_LABELS - used_labels)
    if unused_labels:
        warnings.append(
            "No labeled examples for: " + ", ".join(unused_labels)
        )
    return errors, warnings, valid_count


def main() -> int:
    errors, warnings, valid_count = validate_labels()
    print("\n----- LABEL VALIDATION SUMMARY -----")
    print(f"Valid rows: {valid_count}")
    print(f"Errors found: {len(errors)}")
    print(f"Warnings: {len(warnings)}")

    for message in errors:
        print(f"ERROR: {message}")
    for message in warnings:
        print(f"WARNING: {message}")

    if errors:
        return 1
    if warnings:
        print("\nLabel rows passed validation, but label coverage is incomplete.")
    else:
        print("\nAll labels and images are valid.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
