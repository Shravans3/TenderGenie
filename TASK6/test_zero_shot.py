import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf
import torch

from TASK6.zero_shot_final import (
    build_run_key,
    build_summary,
    evaluate_fields,
    extract_page_text,
    output_validation_errors,
    resolve_device,
    select_images,
)


class Task6RegressionTests(unittest.TestCase):
    def test_run_key_changes_when_model_or_prompt_changes(self):
        baseline = build_run_key(
            "model-a",
            "commit-a",
            torch.device("cuda"),
            {"qa": "prompt-a"},
            {"max_new_tokens": 10},
            [("T001", "page_001", "input-a")],
        )
        changed_model = build_run_key(
            "model-b",
            "commit-a",
            torch.device("cuda"),
            {"qa": "prompt-a"},
            {"max_new_tokens": 10},
            [("T001", "page_001", "input-a")],
        )
        changed_prompt = build_run_key(
            "model-a",
            "commit-a",
            torch.device("cuda"),
            {"qa": "prompt-b"},
            {"max_new_tokens": 10},
            [("T001", "page_001", "input-a")],
        )

        self.assertNotEqual(baseline, changed_model)
        self.assertNotEqual(baseline, changed_prompt)

    def test_validator_rejects_prompt_echo_wrong_email_and_numbers(self):
        source = (
            "HOD Email: buyer.correct@example.gov.in "
            "Bid End Date: 04-12-2026 EMD Amount: INR 49,500"
        )
        echoed = (
            "Delivery period and payment terms\n"
            "EMD and ePBG amounts, percentages and duration\n"
            "Eligibility and experience requirements"
        )
        errors = output_validation_errors(echoed, source)
        self.assertIn("output echoes prompt instructions", errors)

        wrong_values = (
            "HOD Email: buyer.wrong@example.gov.in "
            "Bid End Date: 05-12-2026 EMD Amount: INR 48,500"
        )
        errors = output_validation_errors(wrong_values, source)
        self.assertTrue(any("email(s) absent" in error for error in errors))
        self.assertTrue(any("number token(s) absent" in error for error in errors))

    def test_validator_accepts_date_components_with_spaced_separators(self):
        source = (
            "Bid End Date: 04-12-2026; Bid Opening: 05-12-2026; "
            "Document Date: 06-11-2026"
        )
        generated = (
            "Bid End Date: 04 / 12 / 2026; Bid Opening: 05 / 12 / 2026; "
            "Document Date: 06 / 11 / 2026"
        )

        errors = output_validation_errors(generated, source)

        self.assertFalse(any("number token(s) absent" in e for e in errors))

    def test_validator_still_rejects_an_unsupported_date_year(self):
        errors = output_validation_errors(
            "Bid End Date: 04 / 12 / 2009",
            "Bid End Date: 04-12-2026",
        )

        self.assertTrue(any("2009" in error for error in errors))

    def test_field_accuracy_requires_answer_and_correct_field_label(self):
        gold = [{
            "question": "What is the bid end date and time?",
            "answer": "04-12-2026 at 13:00",
            "supporting_passage": "Bid End Date/Time: 04-12-2026 13:00",
        }]

        correct = evaluate_fields(
            "- Bid End Date/Time: 04-12-2026 13:00",
            gold,
        )
        wrong_field = evaluate_fields(
            "- Bid Opening Date/Time: 04-12-2026 13:00",
            gold,
        )

        self.assertEqual(correct["fields_matched"], 1)
        self.assertEqual(wrong_field["fields_matched"], 0)

    def test_select_images_obeys_tender_and_page_arguments(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for tender_id, count in (("T001", 2), ("T002", 2)):
                folder = root / tender_id
                folder.mkdir()
                for page_number in range(1, count + 1):
                    (folder / f"page_{page_number:03d}.png").touch()

            selected = select_images(root, ["T002"], max_pages=1)

        self.assertEqual(
            [path.name for path in selected],
            ["page_001.png"],
        )
        self.assertEqual(selected[0].parent.name, "T002")

    def test_incomplete_summary_does_not_report_timing_averages(self):
        summary = build_summary(
            "model",
            "revision",
            torch.device("cuda"),
            "run-key",
            2,
            [{
                "tender_id": "T001",
                "page": "page_001",
                "task": "markdown",
                "status": "success",
                "seconds": "12.0",
                "fields_checked": "1",
                "fields_matched": "1",
                "gpu_peak_allocated_bytes": "100",
            }],
            1024,
        )

        self.assertIn("Status: INCOMPLETE", summary)
        self.assertIn("No timing averages are reported", summary)
        self.assertNotIn("Average Markdown time:", summary)

    def test_cuda_request_fails_fast_without_a_device(self):
        with patch("TASK6.zero_shot_final.torch.cuda.is_available",
                   return_value=False):
            with self.assertRaisesRegex(RuntimeError, "Colab/Kaggle"):
                resolve_device("cuda")

    def test_pdf_text_layer_is_preferred_without_running_ocr(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_path = Path(temp_dir) / "text.pdf"
            document = pymupdf.open()
            page = document.new_page()
            page.insert_text((72, 72), "Tender ID: T001; Amount: INR 1000")
            document.save(pdf_path)
            document.close()

            text, source_kind = extract_page_text(
                pdf_path,
                1,
                ocr_mode="auto",
            )

        self.assertEqual(source_kind, "pdf_text")
        self.assertIn("Tender ID: T001", text)


if __name__ == "__main__":
    unittest.main()
