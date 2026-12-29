import csv
import io
import re
from decimal import Decimal
from pathlib import Path


MONTHS = {
    "january": "01",
    "jan": "01",
    "february": "02",
    "feb": "02",
    "march": "03",
    "mar": "03",
    "april": "04",
    "apr": "04",
    "may": "05",
    "june": "06",
    "jun": "06",
    "july": "07",
    "jul": "07",
    "august": "08",
    "aug": "08",
    "september": "09",
    "sep": "09",
    "october": "10",
    "oct": "10",
    "november": "11",
    "nov": "11",
    "december": "12",
    "dec": "12",
}

EVIDENCE_STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "in",
    "is",
    "must",
    "of",
    "on",
    "or",
    "per",
    "subject",
    "the",
    "to",
    "what",
    "when",
    "which",
    "who",
    "within",
}


def read_csv_rows(path: Path) -> tuple[list[str] | None, list[dict]]:
    raw_text = path.read_bytes()
    try:
        text = raw_text.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw_text.decode("cp1252")

    reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
    return reader.fieldnames, list(reader)


def find_tender_pdf(dataset_dir: Path, tender_id: str) -> Path | None:
    matches = [
        folder / f"{tender_id}.pdf"
        for folder in (dataset_dir / "gem", dataset_dir / "cppp")
        if (folder / f"{tender_id}.pdf").is_file()
    ]
    if len(matches) == 1:
        return matches[0]
    return None


def evidence_tokens(value: str) -> list[str]:
    normalized = value.casefold()
    for month, number in MONTHS.items():
        normalized = re.sub(rf"\b{month}\b", number, normalized)

    def normalize_number(match: re.Match[str]) -> str:
        number = match.group(0)
        if re.fullmatch(r"\d{1,2}:\d{2}:00", number):
            hour, minute, _ = number.split(":")
            return f"{int(hour):02d}{minute}"
        if re.fullmatch(r"\d+\.\d+", number):
            return format(Decimal(number).normalize(), "f")
        return re.sub(r"[,./:-]", "", number)

    normalized = re.sub(
        r"\d[\d,./:-]*\d|\d+",
        normalize_number,
        normalized,
    )
    return re.findall(r"[a-z]+|\d+(?:\.\d+)?", normalized)


def evidence_coverage(evidence: str, source_text: str) -> float:
    tokens = evidence_tokens(evidence)
    evidence_terms = {
        token
        for token in tokens
        if token not in EVIDENCE_STOP_WORDS
    }
    if not evidence_terms:
        evidence_terms = set(tokens)
    if not evidence_terms:
        return 0.0
    source_terms = set(evidence_tokens(source_text))
    return len(evidence_terms & source_terms) / len(evidence_terms)


def numeric_evidence_is_supported(evidence: str, source_text: str) -> bool:
    numbers = {
        token for token in evidence_tokens(evidence) if any(c.isdigit() for c in token)
    }
    source_numbers = {
        token
        for token in evidence_tokens(source_text)
        if any(c.isdigit() for c in token)
    }
    return numbers.issubset(source_numbers)


def evidence_is_supported(evidence: str, source_text: str) -> bool:
    normalized_evidence = " ".join(evidence.casefold().split())
    normalized_source = " ".join(source_text.casefold().split())
    return (
        numeric_evidence_is_supported(evidence, source_text)
        and (
            normalized_evidence in normalized_source
            or evidence_coverage(evidence, source_text) >= 0.6
        )
    )


def answer_is_supported(answer: str, source_text: str) -> bool:
    return (
        numeric_evidence_is_supported(answer, source_text)
        and evidence_coverage(answer, source_text) >= 0.5
    )
