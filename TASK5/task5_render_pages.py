from pathlib import Path

import pymupdf


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR
TENDER_FOLDERS = [
    DATASET_DIR / "gem",
    DATASET_DIR / "cppp",
]
OUTPUT_BASE = DATASET_DIR / "rendered_pages"
DPI = 200


def render_tender(pdf_path: Path, output_base: Path = OUTPUT_BASE) -> int:
    output_folder = output_base / pdf_path.stem
    output_folder.mkdir(parents=True, exist_ok=True)

    with pymupdf.open(pdf_path) as document:
        if len(document) == 0:
            raise ValueError("PDF contains no pages")
        for page_number, page in enumerate(document, start=1):
            pixmap = page.get_pixmap(dpi=DPI)
            image_path = output_folder / f"page_{page_number:03d}.png"
            pixmap.save(image_path)
        return len(document)


def render_all(
    tender_folders: list[Path] = TENDER_FOLDERS,
    output_base: Path = OUTPUT_BASE,
) -> list[str]:
    errors = []
    for folder in tender_folders:
        if not folder.is_dir():
            message = f"Folder not found: {folder}"
            print(message)
            errors.append(message)
            continue

        for pdf_path in sorted(folder.glob("*.pdf")):
            try:
                page_count = render_tender(pdf_path, output_base)
            except (
                pymupdf.FileDataError,
                OSError,
                RuntimeError,
                ValueError,
            ) as error:
                message = f"Failed to render {pdf_path.name}: {error}"
                print(message)
                errors.append(message)
                continue
            print(f"Rendered {pdf_path.name}: {page_count} pages")
    return errors


def main() -> int:
    errors = render_all()
    if errors:
        print(f"\nRendering completed with {len(errors)} error(s).")
        return 1
    print("\nAll tender PDFs processed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
