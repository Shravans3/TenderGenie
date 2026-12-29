import csv
from pathlib import Path

import pymupdf

if __package__:
    from .task5_utils import (
        answer_is_supported,
        evidence_is_supported,
        find_tender_pdf,
        read_csv_rows,
    )
else:
    from task5_utils import (
        answer_is_supported,
        evidence_is_supported,
        find_tender_pdf,
        read_csv_rows,
    )


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR
QUESTION_DIR = DATASET_DIR / "questions"
REQUIRED_COLUMNS = (
    "tender_id",
    "question",
    "answer",
    "source_page",
    "supporting_passage",
)
EXPECTED_QUESTION_COUNT = 10


def validate_questions(
    dataset_dir: Path = DATASET_DIR,
) -> tuple[list[str], list[str], int]:
    question_dir = dataset_dir / "questions"
    errors = []
    warnings = []
    total_questions = 0

    for tender_number in range(1, 11):
        tender_id = f"T{tender_number:03d}"
        csv_path = question_dir / f"{tender_id}_questions.csv"
        if not csv_path.is_file():
            errors.append(f"{tender_id}: File missing")
            continue

        try:
            headers, rows = read_csv_rows(csv_path)
        except (OSError, UnicodeDecodeError, csv.Error) as error:
            errors.append(f"{tender_id}: Cannot read CSV: {error}")
            continue

        if not headers:
            errors.append(f"{tender_id}: Missing CSV header")
            continue
        if len(headers) != len(set(headers)):
            errors.append(f"{tender_id}: Duplicate CSV columns")
            continue
        if set(headers) != set(REQUIRED_COLUMNS):
            missing = set(REQUIRED_COLUMNS) - set(headers)
            extra = set(headers) - set(REQUIRED_COLUMNS)
            errors.append(
                f"{tender_id}: Invalid CSV columns; missing={sorted(missing)}, "
                f"extra={sorted(extra)}"
            )
            continue

        total_questions += len(rows)
        if len(rows) != EXPECTED_QUESTION_COUNT:
            errors.append(
                f"{tender_id}: Expected {EXPECTED_QUESTION_COUNT} questions, "
                f"found {len(rows)}"
            )

        pdf_path = find_tender_pdf(dataset_dir, tender_id)
        if pdf_path is None:
            errors.append(f"{tender_id}: Source PDF missing or ambiguous")
            continue
        try:
            document = pymupdf.open(pdf_path)
        except (pymupdf.FileDataError, OSError, RuntimeError) as error:
            errors.append(f"{tender_id}: Cannot open source PDF: {error}")
            continue

        with document:
            if len(document) == 0:
                errors.append(f"{tender_id}: Source PDF has no pages")
                continue

            warned_pages = set()
            for row_number, row in enumerate(rows, start=2):
                if None in row:
                    errors.append(
                        f"{tender_id}, row {row_number}: Extra CSV values"
                    )
                    continue
                missing_values = [
                    column for column in REQUIRED_COLUMNS
                    if row.get(column) is None
                ]
                if missing_values:
                    errors.append(
                        f"{tender_id}, row {row_number}: Short CSV row; "
                        f"missing values for {missing_values}"
                    )
                    continue

                values = {
                    column: (row[column] or "").strip()
                    for column in REQUIRED_COLUMNS
                }
                empty_columns = [
                    column for column, value in values.items() if not value
                ]
                if empty_columns:
                    errors.append(
                        f"{tender_id}, row {row_number}: Empty fields "
                        f"{empty_columns}"
                    )
                    continue

                if values["tender_id"] != tender_id:
                    errors.append(
                        f"{tender_id}, row {row_number}: tender_id must be "
                        f"{tender_id}, found {values['tender_id']!r}"
                    )

                try:
                    page_number = int(values["source_page"])
                except ValueError:
                    errors.append(
                        f"{tender_id}, row {row_number}: Invalid source page"
                    )
                    continue

                if not 1 <= page_number <= len(document):
                    errors.append(
                        f"{tender_id}, row {row_number}: source_page "
                        f"{page_number} is outside 1..{len(document)}"
                    )
                    continue

                page_text = document[page_number - 1].get_text().strip()
                if len(page_text) < 20:
                    if page_number not in warned_pages:
                        warnings.append(
                            f"{tender_id}, page {page_number}: No usable text "
                            "layer; OCR is required to verify questions"
                        )
                        warned_pages.add(page_number)
                    continue

                if not evidence_is_supported(
                    values["supporting_passage"], page_text
                ):
                    errors.append(
                        f"{tender_id}, row {row_number}: supporting_passage "
                        "is not supported by the cited PDF page"
                    )
                if not answer_is_supported(values["answer"], page_text):
                    errors.append(
                        f"{tender_id}, row {row_number}: answer is not "
                        "supported by the cited PDF page"
                    )

    return errors, warnings, total_questions


def main() -> int:
    errors, warnings, total_questions = validate_questions()
    print("\n----- QUESTION VALIDATION SUMMARY -----")
    print(f"Total questions: {total_questions}")
    print(f"Expected questions: 100")
    print(f"Errors found: {len(errors)}")
    print(f"Warnings: {len(warnings)}")

    for message in errors:
        print(f"ERROR: {message}")
    for message in warnings:
        print(f"WARNING: {message}")

    if errors:
        return 1
    if warnings:
        print("\nStructural validation passed; some source text needs OCR.")
    else:
        print("\nAll question records and source evidence passed validation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
