
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEXT_DIR = ROOT / "TASK8" / "dataset" / "extracted_text"
OUT_DIR = ROOT / "TASK8" / "dataset" / "task8b"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Verified ground-truth values from the original tender documents.
TENDERS = {
    "T001": {
        "folder": "old_gem",
        "file": "T001.txt",
        "split": "train",
        "tender_number": "GEM/2026/B/8132074",
        "bid_end_date": "04-12-2026 13:00:00",
        "emd_amount": 49500,
        "organisation": "Office Of Dg (ace)"
    },
    "T002": {
        "folder": "old_gem",
        "file": "T002.txt",
        "split": "train",
        "tender_number": "GEM/2026/B/8347735",
        "bid_end_date": "18-12-2026 14:00:00",
        "emd_amount": None,
        "organisation": "Centre For Development Of Advanced Computing (c-dac)"
    },
    "T003": {
        "folder": "old_gem",
        "file": "T003.txt",
        "split": "train",
        "tender_number": "GEM/2026/B/8079635",
        "bid_end_date": "27-11-2026 16:00:00",
        "emd_amount": 1500000,
        "organisation": "Office Of Dg (ecs)"
    },
    "T004": {
        "folder": "old_gem",
        "file": "T004.txt",
        "split": "train",
        "tender_number": "GEM/2026/B/8343233",
        "bid_end_date": "23-12-2026 15:00:00",
        "emd_amount": None,
        "organisation": "Earth Sciences Secretariate"
    },
    "T005": {
        "folder": "old_gem",
        "file": "T005.txt",
        "split": "train",
        "tender_number": "GEM/2026/B/8236989",
        "bid_end_date": "07-12-2026 11:00:00",
        "emd_amount": 1150000,
        "organisation": "National Institute Of Pharmaceutical Education And Research (niper) Rae Bareli"
    },
    "T006": {
        "folder": "new_gem",
        "file": "GeM-Bidding-10067275.txt",
        "split": "train",
        "tender_number": "GEM/2026/B/8188600",
        "bid_end_date": "12-11-2026 16:00:00",
        "emd_amount": 120000,
        "organisation": "Aligarh Muslim University (amu)"
    },
    "T007": {
        "folder": "new_gem",
        "file": "GeM-Bidding-10120731.txt",
        "split": "train",
        "tender_number": "GEM/2026/B/8234701",
        "bid_end_date": "24-11-2026 11:00:00",
        "emd_amount": 292478,
        "organisation": "Indian Army"
    },
    "T008": {
        "folder": "new_gem",
        "file": "GeM-Bidding-10192070.txt",
        "split": "test",
        "tender_number": "GEM/2026/B/8296715",
        "bid_end_date": "30-11-2026 15:00:00",
        "emd_amount": None,
        "organisation": "Bharat Earth Movers Limited (beml)"
    },
    "T009": {
        "folder": "new_gem",
        "file": "GeM-Bidding-10198702.txt",
        "split": "test",
        "tender_number": "GEM/2026/B/8302403",
        "bid_end_date": "01-12-2026 15:00:00",
        "emd_amount": None,
        "organisation": "Chandrapur Ferro Alloy Plant"
    },
    "T010": {
        "folder": "new_gem",
        "file": "GeM-Bidding-9830361.txt",
        "split": "test",
        "tender_number": "GEM/2026/B/7981854",
        "bid_end_date": "28-10-2026 09:00:00",
        "emd_amount": 120000,
        "organisation": "Indian Army"
    }
}

FIELD_PATTERNS = [
    r"GEM/\d{4}/B/\d+",
    r"Bid End Date/Time",
    r"EMD Detail",
    r"EMD Amount",
    r"Organisation Name"
]


def extract_metadata_evidence(text, tender_id, emd_amount):
    """Collect source text around the four target fields."""
    evidence = []

    for pattern in FIELD_PATTERNS:
        matches = list(re.finditer(pattern, text, re.IGNORECASE))

        # For EMD, use the relevant source field:
        # EMD Detail when not required; EMD Amount when an amount exists.
        if pattern == r"EMD Detail" and emd_amount is not None:
            continue
        if pattern == r"EMD Amount" and emd_amount is None:
            continue

        if not matches:
            raise ValueError(
                f"{tender_id}: source evidence missing for {pattern}"
            )

        match = matches[0]
        start = max(0, match.start() - 100)
        end = min(len(text), match.end() + 450)
        evidence.append(text[start:end].strip())

    return "\n\n".join(evidence)


def get_page_excerpts(text):
    """Split the extracted tender text into original page sections."""
    pages = re.split(r"---\s*PAGE\s+\d+\s*---", text, flags=re.IGNORECASE)
    pages = [page.strip() for page in pages if page.strip()]

    if len(pages) >= 5:
        return pages

    # If fewer than five page sections exist, split the source text
    # into five consecutive sections without inventing any text.
    chunk_size = max(1, len(text) // 5)
    chunks = [
        text[i:i + chunk_size].strip()
        for i in range(0, len(text), chunk_size)
    ]
    return [chunk for chunk in chunks if chunk]


def main():
    train_rows = []
    test_rows = []
    manifest = []

    for tender_id, record in TENDERS.items():
        source_path = TEXT_DIR / record["folder"] / record["file"]

        if not source_path.exists():
            raise FileNotFoundError(f"Missing source file: {source_path}")

        text = source_path.read_text(encoding="utf-8", errors="ignore")

        metadata_evidence = extract_metadata_evidence(
            text, tender_id, record["emd_amount"]
        )

        pages = get_page_excerpts(text)

        # Five distinct source-page contexts per tender.
        selected_pages = [
            pages[round(i * (len(pages) - 1) / 4)]
            for i in range(5)
        ]

        answer = {
            "tender_number": record["tender_number"],
            "bid_end_date": record["bid_end_date"],
            "emd_amount": record["emd_amount"],
            "organisation": record["organisation"]
        }

        for index, page_text in enumerate(selected_pages, start=1):
            prompt = (
                "Extract the following four fields from the tender document. "
                "Use only the supplied source evidence. "
                "Return valid JSON with exactly these keys: "
                "tender_number, bid_end_date, emd_amount, organisation. "
                "Use null for emd_amount only when the tender states "
                "that EMD is not required. Do not guess.\n\n"
                f"Tender ID: {tender_id}\n\n"
                "VERIFIED BID-DETAILS SOURCE EXCERPTS:\n"
                f"{metadata_evidence}\n\n"
                f"ADDITIONAL ORIGINAL TENDER PAGE CONTEXT {index}:\n"
                f"{page_text[:2500]}"
            )

            row = {
                "tender_id": tender_id,
                "example_id": f"{tender_id}_ex{index}",
                "input": prompt,
                "output": json.dumps(answer, ensure_ascii=False),
                "target": answer
            }

            if record["split"] == "train":
                train_rows.append(row)
            else:
                test_rows.append(row)

            manifest.append({
                "tender_id": tender_id,
                "example_id": row["example_id"],
                "split": record["split"],
                "source_file": str(source_path.relative_to(ROOT))
            })

    def write_jsonl(path, rows):
        with path.open("w", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")

    write_jsonl(OUT_DIR / "train.jsonl", train_rows)
    write_jsonl(OUT_DIR / "test.jsonl", test_rows)

    with (OUT_DIR / "manifest.json").open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, ensure_ascii=False)

    print("\nTASK 8B DATASET BUILD COMPLETE")
    print("-" * 40)
    print("Training examples:", len(train_rows))
    print("Testing examples:", len(test_rows))
    print("Total examples:", len(train_rows) + len(test_rows))
    print("Training tenders:", len({
        row["tender_id"] for row in train_rows
    }))
    print("Testing tenders:", len({
        row["tender_id"] for row in test_rows
    }))
    print("Output folder:", OUT_DIR)

    assert len(train_rows) == 35
    assert len(test_rows) == 15
    assert len(manifest) == 50

    print("\nAll dataset-count checks passed.")


if __name__ == "__main__":
    main()

    