import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf

from TASK1.main import create_inventory


class CreateInventoryTests(unittest.TestCase):
    def test_records_error_for_unreadable_pdf(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pdf_folder = Path(temp_dir) / "pdf"
            pdf_folder.mkdir()
            (pdf_folder / "broken.pdf").write_bytes(b"")
            output_file = Path(temp_dir) / "inventory.jsonl"

            create_inventory(pdf_folder, output_file)

            records = [
                json.loads(line)
                for line in output_file.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["file"], "broken.pdf")
            self.assertIn("error", records[0])
            self.assertNotIn(str(pdf_folder), records[0]["error"])

    def test_page_number_alone_does_not_count_as_text_layer(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pdf_folder = Path(temp_dir) / "pdf"
            pdf_folder.mkdir()
            pdf_path = pdf_folder / "pages.pdf"
            with pymupdf.open() as document:
                page_number_only = document.new_page()
                page_number_only.insert_text((72, 72), "7")
                readable_page = document.new_page()
                readable_page.insert_text(
                    (72, 72),
                    "This page contains enough readable text to count.",
                )
                document.save(pdf_path)
            output_file = Path(temp_dir) / "inventory.jsonl"

            create_inventory(pdf_folder, output_file)

            records = [
                json.loads(line)
                for line in output_file.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(
                [record["has_text_layer"] for record in records],
                [False, True],
            )


if __name__ == "__main__":
    unittest.main()
