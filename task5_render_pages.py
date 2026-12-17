
from pathlib import Path
import pymupdf

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Folders containing tender PDFs
TENDER_FOLDERS = [
    BASE_DIR / "task5_tender_dataset" / "gem",
    BASE_DIR / "task5_tender_dataset" / "cppp",
]

# Output folder for rendered images
OUTPUT_BASE = (
    BASE_DIR / "task5_tender_dataset"
    / "rendered_pages"
)

# Rendering resolution
DPI = 200


def render_tender(pdf_path):
    # Use the PDF filename as the tender ID
    tender_id = pdf_path.stem

    # Create a separate output folder for each tender
    output_folder = OUTPUT_BASE / tender_id
    output_folder.mkdir(parents=True, exist_ok=True)

    # Open PDF
    document = pymupdf.open(pdf_path)

    print(f"\nProcessing: {tender_id}")
    print(f"Total pages: {len(document)}")

    # Render every page
    for page_number, page in enumerate(document, start=1):
        pix = page.get_pixmap(dpi=DPI)

        image_path = output_folder / f"page_{page_number:03d}.png"
        pix.save(image_path)

        print(f"Rendered: {image_path.name}")

    document.close()
    print(f"Completed: {tender_id}")


# Process every PDF in both folders
for folder in TENDER_FOLDERS:
    if not folder.exists():
        print(f"Folder not found: {folder}")
        continue

    for pdf_path in sorted(folder.glob("*.pdf")):
        render_tender(pdf_path)

print("\nAll tender PDFs processed!")
