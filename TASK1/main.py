
import json
from pathlib import Path
import pymupdf


MIN_TEXT_CHARACTERS = 20


def create_inventory(pdf_folder: Path, output_file: Path) -> None:

    pdf_files = sorted(pdf_folder.iterdir())

    with output_file.open("w", encoding="utf-8") as output:

        for pdf_file in pdf_files:

            if pdf_file.suffix.lower() != ".pdf":
                continue

            try:
                with pymupdf.open(pdf_file) as document:

                    for page_number, page in enumerate(document, start=1):
                        page_text = page.get_text().strip()

                        record: dict[str, str | int | float | bool] = {
                            "file": pdf_file.name,
                            "page": page_number,
                            "width": round(page.rect.width, 2),
                            "height": round(page.rect.height, 2),
                            "has_text_layer": len(page_text) >= MIN_TEXT_CHARACTERS,
                        }

                        output.write(
                            json.dumps(record, ensure_ascii=False) + "\n"
                        )

                print(f"Processed: {pdf_file.name}")

            except Exception as error:
                print(f"Error processing {pdf_file.name}: {error}")
                error_message = str(error).replace(
                    str(pdf_file).replace("\\", "\\\\"), pdf_file.name
                )
                error_message = error_message.replace(str(pdf_file), pdf_file.name)
                error_record: dict[str, str] = {
                    "file": pdf_file.name,
                    "error": f"{type(error).__name__}: {error_message}",
                }
                output.write(json.dumps(error_record, ensure_ascii=False) + "\n")

    print(f"\nInventory saved at: {output_file}")


if __name__ == "__main__":

    project_folder = Path(__file__).parent

    pdf_folder = project_folder / "pdf"
    output_file = project_folder / "inventory.jsonl"

    create_inventory(pdf_folder, output_file)
