import csv
import json
import tempfile
import unittest
from pathlib import Path

import pymupdf

from TASK5.task5_render_pages import render_all
from TASK5.task5_to_jsonl import convert_csv_to_jsonl
from TASK5.validate_labels import REQUIRED_COLUMNS as LABEL_COLUMNS
from TASK5.validate_labels import validate_labels
from TASK5.validate_questions import REQUIRED_COLUMNS as QUESTION_COLUMNS
from TASK5.validate_questions import validate_questions


class Task5RegressionTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.dataset_dir = Path(self.temp_dir.name) / "dataset"
        self.questions_dir = self.dataset_dir / "questions"
        self.labels_dir = self.dataset_dir / "labels"
        self.images_dir = self.dataset_dir / "rendered_pages"
        self.questions_dir.mkdir(parents=True)
        self.labels_dir.mkdir(parents=True)
        (self.dataset_dir / "gem").mkdir()
        (self.dataset_dir / "cppp").mkdir()

        for number in range(1, 11):
            tender_id = f"T{number:03d}"
            folder = "gem" if number <= 5 else "cppp"
            self._create_pdf(
                self.dataset_dir / folder / f"{tender_id}.pdf",
                tender_id,
            )
            self._write_questions(tender_id, self._valid_question_rows(tender_id))

    @staticmethod
    def _create_pdf(path, tender_id):
        document = pymupdf.open()
        page = document.new_page()
        page.insert_text(
            (72, 72),
            f"Tender ID: {tender_id}\nTender title: Sample\nTender fee: INR 1000",
        )
        document.save(path)
        document.close()

    @staticmethod
    def _valid_question_rows(tender_id):
        return [
            [
                tender_id,
                f"Question {number}?",
                "Sample",
                "1",
                "Tender title: Sample",
            ]
            for number in range(10)
        ]

    def _write_questions(self, tender_id, rows, headers=QUESTION_COLUMNS, encoding="utf-8"):
        path = self.questions_dir / f"{tender_id}_questions.csv"
        with path.open("w", encoding=encoding, newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(headers)
            writer.writerows(rows)
        return path

    def test_question_validator_rejects_bad_ids_pages_passages_and_rows(self):
        rows = self._valid_question_rows("T001")
        rows[0][0] = "T002"
        rows[1][3] = "999"
        rows[2][4] = "Invented unrelated evidence"
        rows[3] = rows[3][:-1]
        rows[4].append("unexpected value")
        rows[5][2] = "INR 999999"
        rows[5][4] = "Tender fee INR 999999"
        self._write_questions("T001", rows)

        errors, _, _ = validate_questions(self.dataset_dir)

        joined_errors = "\n".join(errors)
        self.assertIn("tender_id must be T001", joined_errors)
        self.assertIn("outside 1..1", joined_errors)
        self.assertIn("supporting_passage is not supported", joined_errors)
        self.assertIn("Short CSV row", joined_errors)
        self.assertIn("Extra CSV values", joined_errors)
        self.assertIn("answer is not supported", joined_errors)

    def test_question_validator_rejects_extra_header_column(self):
        self._write_questions(
            "T001",
            self._valid_question_rows("T001"),
            headers=(*QUESTION_COLUMNS, "unexpected"),
        )

        errors, _, _ = validate_questions(self.dataset_dir)

        self.assertTrue(any("extra=['unexpected']" in error for error in errors))

    def test_question_validator_reads_windows_1252_csv(self):
        rows = self._valid_question_rows("T001")
        rows[0][1] = "What is the bidder’s name?"
        self._write_questions("T001", rows, encoding="cp1252")

        errors, warnings, _ = validate_questions(self.dataset_dir)

        self.assertEqual(errors, [])
        self.assertEqual(warnings, [])

    def test_label_validator_rejects_empty_file_and_filename_page_mismatch(self):
        label_path = self.labels_dir / "page_labels.csv"
        with label_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(LABEL_COLUMNS)

        errors, _, _ = validate_labels(self.dataset_dir)
        self.assertIn("No page label rows found", errors)

        with label_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(LABEL_COLUMNS)
            writer.writerow(["T001", "1", "page_002.png", "clean_text"])
        image_path = self.images_dir / "T001" / "page_001.png"
        image_path.parent.mkdir(parents=True)
        image_path.touch()

        errors, _, _ = validate_labels(self.dataset_dir)

        self.assertTrue(
            any("must be 'page_001.png'" in error for error in errors)
        )

    def test_converter_writes_utf8_jsonl_with_quoted_commas(self):
        source = self.questions_dir / "quoted.csv"
        with source.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(QUESTION_COLUMNS)
            writer.writerow(
                ["T001", "EMD amount?", "INR 49,500", "1", "EMD amount"]
            )
        output = self.questions_dir / "result.jsonl"

        count = convert_csv_to_jsonl([source], output)

        self.assertEqual(count, 1)
        record = json.loads(output.read_text(encoding="utf-8").strip())
        self.assertEqual(record["answer"], "INR 49,500")

    def test_page_renderer_continues_after_corrupt_pdf(self):
        input_dir = Path(self.temp_dir.name) / "pdfs"
        input_dir.mkdir()
        self._create_pdf(input_dir / "valid.pdf", "T001")
        (input_dir / "corrupt.pdf").write_bytes(b"not a PDF")
        output_dir = Path(self.temp_dir.name) / "rendered"

        errors = render_all([input_dir], output_dir)

        self.assertEqual(len(errors), 1)
        self.assertIn("corrupt.pdf", errors[0])
        self.assertTrue((output_dir / "valid" / "page_001.png").is_file())


if __name__ == "__main__":
    unittest.main()
