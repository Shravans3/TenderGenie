
import pymupdf
from pathlib import Path


import re

def keep_english_text(text):

    # Repair incorrectly decoded UTF-8 text
    try:
        text = text.encode("latin1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass

    text = text.replace("₹", "Rs.")

    cleaned_lines = []

    for line in text.splitlines():

        # Keep only ASCII characters
        english_line = "".join(
            char for char in line
            if ord(char) < 128
        )

        # Ignore lines without English letters or numbers
        if not re.search(r"[A-Za-z0-9]", english_line):
            continue

        # Remove unwanted symbols at the beginning
        english_line = re.sub(
            r"^[^A-Za-z0-9]+",
            "",
            english_line
        )

        english_line = english_line.strip()

        if english_line:
            cleaned_lines.append(english_line)

    return "\n".join(cleaned_lines)


# 1. Define project paths
BASE_DIR = Path(__file__).resolve().parents[1]

OLD_GEM_DIR = BASE_DIR / "dataset" / "old_gem"
NEW_GEM_DIR = BASE_DIR / "dataset" / "new_gem"

OUTPUT_DIR = BASE_DIR / "dataset" / "extracted_text"


# 2. Create output folders
for folder in ["old_gem", "new_gem"]:
    (OUTPUT_DIR / folder).mkdir(parents=True, exist_ok=True)


# 3. Extract text from PDF files
def extract_text_from_folder(input_folder, output_folder):

    pdf_files = sorted(input_folder.glob("*.pdf"))

    for pdf_path in pdf_files:

        doc = pymupdf.open(pdf_path)

        extracted_pages = []

        for page_number, page in enumerate(doc, start=1):

            page_text = page.get_text("text")
            page_text = keep_english_text(page_text)
            extracted_pages.append(
                f"\n--- PAGE {page_number} ---\n{page_text}"
            )

        doc.close()

        # Combine all pages into one text document
        full_text = "\n".join(extracted_pages)

        # Save extracted text
        output_path = output_folder / f"{pdf_path.stem}.txt"

        output_path.write_text(full_text, encoding="utf-8")

        print(
            f"{pdf_path.name} | "
            f"Pages: {len(extracted_pages)} | "
            f"Characters: {len(full_text)} | "
            f"Saved: {output_path.name}"
        )


# 4. Process old and new GeM tenders
extract_text_from_folder(
    OLD_GEM_DIR,
    OUTPUT_DIR / "old_gem"
)

extract_text_from_folder(
    NEW_GEM_DIR,
    OUTPUT_DIR / "new_gem"
)

print("\nText extraction completed!")
