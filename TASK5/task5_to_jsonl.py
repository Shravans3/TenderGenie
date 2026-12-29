import json
from pathlib import Path

if __package__:
    from .task5_utils import read_csv_rows
else:
    from task5_utils import read_csv_rows


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR
LABELS_DIR = DATASET_DIR / "labels"
QUESTIONS_DIR = DATASET_DIR / "questions"
LABELS_OUTPUT = LABELS_DIR / "page_labels.jsonl"
QUESTIONS_OUTPUT = QUESTIONS_DIR / "all_questions.jsonl"


def convert_csv_to_jsonl(csv_files: list[Path], output_file: Path) -> int:
    records = []
    for csv_file in csv_files:
        headers, rows = read_csv_rows(csv_file)
        if not headers:
            raise ValueError(f"Missing CSV header: {csv_file.name}")
        if len(headers) != len(set(headers)):
            raise ValueError(f"Duplicate CSV columns: {csv_file.name}")

        for row_number, row in enumerate(rows, start=2):
            if None in row:
                raise ValueError(
                    f"{csv_file.name}, row {row_number}: extra CSV values"
                )
            if all(not (value or "").strip() for value in row.values()):
                continue
            missing = [
                column for column, value in row.items() if value is None
            ]
            if missing:
                raise ValueError(
                    f"{csv_file.name}, row {row_number}: short CSV row"
                )
            records.append(json.dumps(row, ensure_ascii=False))

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(
        "".join(record + "\n" for record in records),
        encoding="utf-8",
    )
    print(f"Created: {output_file}")
    print(f"Total records: {len(records)}\n")
    return len(records)


def convert_dataset(dataset_dir: Path = DATASET_DIR) -> tuple[int, int]:
    labels_dir = dataset_dir / "labels"
    questions_dir = dataset_dir / "questions"
    label_csv = labels_dir / "page_labels.csv"
    question_csvs = sorted(questions_dir.glob("T*_questions.csv"))
    if not label_csv.is_file():
        raise FileNotFoundError(f"Label CSV not found: {label_csv}")
    if len(question_csvs) != 10:
        raise ValueError(
            f"Expected 10 question CSV files, found {len(question_csvs)}"
        )

    label_count = convert_csv_to_jsonl(
        [label_csv], labels_dir / "page_labels.jsonl"
    )
    question_count = convert_csv_to_jsonl(
        question_csvs, questions_dir / "all_questions.jsonl"
    )
    return label_count, question_count


def main() -> int:
    label_count, question_count = convert_dataset()
    print("----- CONVERSION SUMMARY -----")
    print(f"Total page labels: {label_count}")
    print(f"Total questions: {question_count}")
    print("JSONL conversion completed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
