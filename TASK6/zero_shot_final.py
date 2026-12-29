import argparse
import csv
import hashlib
import io
import json
import re
import threading
import time
from collections import Counter
from decimal import Decimal
from pathlib import Path

import psutil
import pymupdf
import torch
from PIL import Image
from transformers import AutoModelForMultimodalLM, AutoProcessor


TASK6_DIR = Path(__file__).resolve().parent
REPO_DIR = TASK6_DIR.parent
DATASET_DIR = REPO_DIR / "TASK5"
DEFAULT_IMAGE_DIR = DATASET_DIR / "rendered_pages"
DEFAULT_PDF_DIR = DATASET_DIR
DEFAULT_OUTPUT_DIR = TASK6_DIR / "zero_shot_final"
MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"

MARKDOWN_PROMPT = (
    "Transcribe this tender page into concise Markdown. Preserve visible "
    "wording, table structure, field labels, email addresses, dates, and "
    "amounts exactly. Use the supplied PDF/OCR text as authoritative for "
    "spelling and values. Do not infer missing information. Return only the "
    "page content, not these instructions."
)
QUESTION_PROMPT = (
    "Extract the important tender fields visible on this page. Return concise "
    "bullets in Field: value form; preserve field-to-value associations, "
    "emails, dates, and amounts exactly. Omit absent fields and do not invent "
    "values or repeat instructions. Return only extracted fields."
)
PROMPT_ECHO_MARKERS = (
    "delivery period and payment terms",
    "emd and epbg amounts, percentages and duration",
    "eligibility and experience requirements",
    "important dates and deadlines",
    "required documents and certificates",
    "other important instructions",
    "give only actual details found on this page",
    "write the field name followed by its exact value",
    "if a category is not present, leave it out",
    "use short bullet points",
)
GENERATION_OPTIONS = {
    "do_sample": False,
    "max_new_tokens": 350,
    "repetition_penalty": 1.15,
    "no_repeat_ngram_size": 4,
}
METRIC_FIELDS = (
    "run_key",
    "input_hash",
    "tender_id",
    "page",
    "task",
    "attempt",
    "status",
    "seconds",
    "gpu_peak_allocated_bytes",
    "fields_checked",
    "fields_matched",
    "field_accuracy",
    "validation_errors",
    "output_file",
)
VALUE_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "in", "is", "of", "on", "or", "the", "to", "within", "after",
    "subject", "must", "per", "days", "day", "percent", "inr", "rs",
}
LABEL_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "bid", "by", "date",
    "details", "for", "from", "how", "in", "is", "of", "on", "or",
    "period", "the", "time", "to", "tender", "what", "when", "which",
    "who", "within",
}
MONTHS = {
    "january": "01", "jan": "01", "february": "02", "feb": "02",
    "march": "03", "mar": "03", "april": "04", "apr": "04",
    "may": "05", "june": "06", "jun": "06", "july": "07",
    "jul": "07", "august": "08", "aug": "08", "september": "09",
    "sep": "09", "october": "10", "oct": "10", "november": "11",
    "nov": "11", "december": "12", "dec": "12",
}
EMAIL_PATTERN = re.compile(
    r"\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b",
    re.IGNORECASE,
)
DATE_COMPONENT_PATTERN = re.compile(
    r"(?<!\d)(\d{1,2})\s*[-/.]\s*(\d{1,2})\s*[-/.]\s*(\d{2,4})(?!\d)"
)
TIME_COMPONENT_PATTERN = re.compile(
    r"(?<!\d)(\d{1,2})\s*:\s*(\d{2})(?:\s*:\s*(\d{2}))?(?!\d)"
)


class OCRUnavailableError(RuntimeError):
    pass


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run resumable zero-shot tender page extraction."
    )
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--pdf-dir", type=Path, default=DEFAULT_PDF_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--ground-truth-dir", type=Path,
                        default=DATASET_DIR / "questions")
    parser.add_argument("--tender-ids", nargs="+")
    parser.add_argument("--max-pages", type=int)
    parser.add_argument("--device", choices=("cuda", "cpu", "auto"),
                        default="cuda")
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--model-revision", default="main")
    parser.add_argument("--max-new-tokens", type=int, default=350)
    parser.add_argument("--ocr-mode", choices=("auto", "required", "none"),
                        default="auto")
    parser.add_argument("--ocr-language", default="eng")
    parser.add_argument(
        "--evaluate-legacy",
        action="store_true",
        help="Score the existing unversioned metrics.csv without inference.",
    )
    return parser.parse_args(argv)


def select_images(image_dir, tender_ids=None, max_pages=None):
    if max_pages is not None and max_pages < 1:
        raise ValueError("--max-pages must be at least 1")
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    available = sorted(
        path.name for path in image_dir.iterdir() if path.is_dir()
    )
    selected_ids = tender_ids or available
    unknown_ids = sorted(set(selected_ids) - set(available))
    if unknown_ids:
        raise ValueError(f"Tender image folders not found: {unknown_ids}")

    images = []
    for tender_id in selected_ids:
        tender_dir = image_dir / tender_id
        images.extend(sorted(tender_dir.glob("page_*.png")))
    if max_pages is not None:
        images = images[:max_pages]
    if not images:
        raise ValueError("No matching rendered page images were found")
    return images


def find_pdf(pdf_dir, tender_id):
    candidates = [
        pdf_dir / f"{tender_id}.pdf",
        pdf_dir / "gem" / f"{tender_id}.pdf",
        pdf_dir / "cppp" / f"{tender_id}.pdf",
    ]
    matches = [path for path in candidates if path.is_file()]
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one source PDF for {tender_id} under {pdf_dir}, "
            f"found {len(matches)}"
        )
    return matches[0]


def extract_page_text(pdf_path, page_number, ocr_mode="auto", language="eng"):
    with pymupdf.open(pdf_path) as document:
        if not 1 <= page_number <= len(document):
            raise ValueError(
                f"Page {page_number} is outside {pdf_path.name}'s "
                f"1..{len(document)} pages"
            )
        page = document[page_number - 1]
        text = page.get_text().strip()
        if len(text) >= 20:
            return text, "pdf_text"
        if ocr_mode == "none":
            return "", "image_only"
        try:
            text_page = page.get_textpage_ocr(
                language=language,
                dpi=300,
                full=True,
            )
            text = page.get_text(textpage=text_page).strip()
        except (pymupdf.FileDataError, OSError, RuntimeError, ValueError) as error:
            if ocr_mode == "required":
                raise OCRUnavailableError(
                    f"OCR failed for {pdf_path.name} page {page_number}: "
                    f"{error}. Install Tesseract or use a stronger OCR model."
                ) from error
            return "", "ocr_unavailable"
        if len(text) < 20:
            if ocr_mode == "required":
                raise OCRUnavailableError(
                    f"OCR returned no usable text for {pdf_path.name} "
                    f"page {page_number}"
                )
            return "", "ocr_unavailable"
        return text, "ocr"


def build_prompt(task_name, source_text):
    prompt = MARKDOWN_PROMPT if task_name == "markdown" else QUESTION_PROMPT
    if source_text:
        prompt += (
            "\n\nAuthoritative text extracted from this exact PDF page:\n"
            f"{source_text}"
        )
    return prompt


def canonical_tokens(value):
    normalized = value.casefold()
    for month, number in MONTHS.items():
        normalized = re.sub(rf"\b{month}\b", number, normalized)
    normalized = re.sub(
        r"(?<!\d)(\d{1,2}):(\d{2}):00(?!\d)",
        r"\1:\2",
        normalized,
    )

    def normalize_number(match):
        number = match.group(0)
        if re.fullmatch(r"\d{1,2}:\d{2}", number):
            hour, minute = number.split(":")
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


def critical_number_tokens(value):
    tokens = set()
    for token in canonical_tokens(value):
        if not any(character.isdigit() for character in token):
            continue
        tokens.add(str(int(token)) if token.isdigit() else token)
    for pattern in (DATE_COMPONENT_PATTERN, TIME_COMPONENT_PATTERN):
        for match in pattern.finditer(value):
            parts = [str(int(part)) for part in match.groups() if part]
            tokens.update(parts)
            tokens.add("".join(parts))
    return tokens


def critical_value_errors(generated_text, source_text):
    if not source_text:
        return []
    errors = []
    source_emails = {
        email.casefold() for email in EMAIL_PATTERN.findall(source_text)
    }
    generated_emails = {
        email.casefold() for email in EMAIL_PATTERN.findall(generated_text)
    }
    unknown_emails = sorted(generated_emails - source_emails)
    if unknown_emails:
        errors.append("email(s) absent from source: " + ", ".join(unknown_emails))

    source_numbers = critical_number_tokens(source_text)
    generated_numbers = critical_number_tokens(generated_text)
    unknown_numbers = sorted(generated_numbers - source_numbers)
    if unknown_numbers:
        errors.append(
            "date/amount/number token(s) absent from source: "
            + ", ".join(unknown_numbers)
        )
    return errors


def output_validation_errors(generated_text, source_text):
    errors = []
    normalized_output = " ".join(generated_text.casefold().split())
    echoed_markers = [
        marker for marker in PROMPT_ECHO_MARKERS
        if marker in normalized_output
    ]
    if len(echoed_markers) >= 2:
        errors.append("output echoes prompt instructions")

    tokens = re.findall(r"[a-z0-9]+", generated_text.casefold())
    if len(tokens) >= 8:
        ngrams = Counter(
            tuple(tokens[index:index + 8])
            for index in range(len(tokens) - 7)
        )
        if any(count >= 3 for count in ngrams.values()):
            errors.append("output contains a repeated text loop")
    return errors + critical_value_errors(generated_text, source_text)


def answer_matches_line(answer, line):
    answer_tokens = set(canonical_tokens(answer))
    line_tokens = set(canonical_tokens(line))
    numeric_tokens = {
        token for token in answer_tokens
        if any(character.isdigit() for character in token)
    }
    if not numeric_tokens.issubset(line_tokens):
        return False
    text_tokens = answer_tokens - numeric_tokens - VALUE_STOP_WORDS
    if not text_tokens:
        return bool(numeric_tokens) or bool(answer_tokens & line_tokens)
    overlap = len(text_tokens & line_tokens) / len(text_tokens)
    return overlap >= 0.8


def field_label_tokens(row):
    passage = row.get("supporting_passage", "")
    label = passage.split(":", 1)[0] if ":" in passage else ""
    if not label or len(label) > 90:
        label = row.get("question", "")
    tokens = set(canonical_tokens(label)) - LABEL_STOP_WORDS
    if not tokens:
        tokens = set(canonical_tokens(row.get("question", ""))) - LABEL_STOP_WORDS
    return tokens


def evaluate_fields(output_text, ground_truth_rows):
    lines = [line.strip(" |-*\t") for line in output_text.splitlines()]
    lines = [line for line in lines if line]
    details = []
    matched_count = 0

    for row in ground_truth_rows:
        expected_labels = field_label_tokens(row)
        matched = any(
            answer_matches_line(row.get("answer", ""), line)
            and bool(expected_labels & set(canonical_tokens(line)))
            for line in lines
        )
        matched_count += int(matched)
        details.append({
            "question": row.get("question", ""),
            "answer": row.get("answer", ""),
            "matched": matched,
        })

    total = len(ground_truth_rows)
    return {
        "fields_checked": total,
        "fields_matched": matched_count,
        "field_accuracy": matched_count / total if total else None,
        "details": details,
    }


def read_csv_rows(path):
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    reader = csv.DictReader(io.StringIO(text, newline=""))
    return list(reader)


def load_ground_truth(ground_truth_dir, tender_id, page_number):
    path = ground_truth_dir / f"{tender_id}_questions.csv"
    if not path.is_file():
        return []
    return [
        row for row in read_csv_rows(path)
        if row.get("source_page", "").strip().isdigit()
        and int(row["source_page"]) == page_number
    ]


def build_run_key(
    model_id,
    resolved_revision,
    device,
    prompts,
    options,
    input_fingerprints=(),
):
    fingerprint = {
        "model_id": model_id,
        "resolved_revision": resolved_revision,
        "device": str(device),
        "prompts": prompts,
        "generation_options": options,
        "validation_version": 2,
        "inputs": input_fingerprints,
    }
    encoded = json.dumps(
        fingerprint,
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def existing_successful_keys(metric_rows):
    keys = set()
    for row in metric_rows:
        if row.get("status") != "success":
            continue
        output_path = Path(row.get("output_file", ""))
        if not output_path.is_file():
            continue
        keys.add((
            row.get("tender_id"),
            row.get("page"),
            row.get("task"),
            row.get("input_hash"),
        ))
    return keys


def upsert_result(results, new_result):
    key = (
        new_result["tender_id"],
        new_result["page"],
        new_result["task"],
    )
    existing = results["results"]
    for index, result in enumerate(existing):
        if (
            result["tender_id"],
            result["page"],
            result["task"],
        ) == key:
            existing[index] = new_result
            return
    existing.append(new_result)


def hash_inputs(image_path, source_text):
    digest = hashlib.sha256()
    digest.update(image_path.read_bytes())
    digest.update(source_text.encode("utf-8"))
    return digest.hexdigest()


def resolve_device(requested):
    cuda_available = torch.cuda.is_available()
    if requested == "cuda" and not cuda_available:
        raise RuntimeError(
            "CUDA was requested but this PyTorch installation has no "
            "available CUDA device. Use a Colab/Kaggle GPU runtime."
        )
    if requested == "auto":
        return torch.device("cuda" if cuda_available else "cpu")
    return torch.device(requested)


def run_vlm(model, processor, image, prompt, device, max_new_tokens):
    messages = [{
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": prompt},
        ],
    }]
    formatted_prompt = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
    )
    inputs = processor(
        text=formatted_prompt,
        images=[image],
        return_tensors="pt",
    ).to(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    start = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            **{**GENERATION_OPTIONS, "max_new_tokens": max_new_tokens},
        )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        gpu_peak = torch.cuda.max_memory_allocated(device)
    else:
        gpu_peak = 0
    elapsed = time.perf_counter() - start

    new_tokens = generated[0, inputs["input_ids"].shape[-1]:]
    text = processor.decode(new_tokens, skip_special_tokens=True).strip()
    return text, elapsed, gpu_peak


def read_metrics(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def append_metric(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=METRIC_FIELDS)
        if needs_header:
            writer.writeheader()
        writer.writerow(row)


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def latest_successful_rows(metric_rows):
    latest = {}
    for row in metric_rows:
        if row.get("status") == "success":
            key = (row["tender_id"], row["page"], row["task"])
            latest[key] = row
    return list(latest.values())


def build_summary(
    model_id,
    resolved_revision,
    device,
    run_key,
    planned_tasks,
    metric_rows,
    peak_ram_bytes,
):
    successes = latest_successful_rows(metric_rows)
    completed = len(successes)
    status = "COMPLETE" if completed == planned_tasks else "INCOMPLETE"
    lines = [
        "TASK 6 - ZERO-SHOT VLM EXPERIMENT",
        "",
        f"Status: {status}",
        f"Run key: {run_key}",
        f"Model: {model_id}",
        f"Resolved revision: {resolved_revision}",
        f"Device: {device}",
        f"Planned tasks: {planned_tasks}",
        f"Successful tasks: {completed}",
        f"Recorded attempts: {len(metric_rows)}",
        f"Peak process RAM: {peak_ram_bytes / (1024 ** 3):.2f} GB",
    ]

    checked = sum(int(row.get("fields_checked") or 0) for row in successes)
    matched = sum(int(row.get("fields_matched") or 0) for row in successes)
    lines.append(
        f"Field-level ground-truth accuracy: "
        f"{matched}/{checked} ({matched / checked:.1%})"
        if checked else "Field-level ground-truth accuracy: N/A (no checked fields)"
    )

    if status == "COMPLETE":
        markdown = [
            float(row["seconds"]) for row in successes
            if row["task"] == "markdown"
        ]
        question_answer = [
            float(row["seconds"]) for row in successes
            if row["task"] == "question_answer"
        ]
        gpu_peaks = [
            int(row["gpu_peak_allocated_bytes"]) for row in successes
            if row.get("gpu_peak_allocated_bytes")
        ]
        lines.extend([
            f"Average Markdown time: "
            f"{sum(markdown) / len(markdown):.2f} seconds/task"
            if markdown else "Average Markdown time: N/A",
            f"Average question-answer time: "
            f"{sum(question_answer) / len(question_answer):.2f} seconds/task"
            if question_answer else "Average question-answer time: N/A",
            f"Peak allocated GPU memory: "
            f"{max(gpu_peaks) / (1024 ** 3):.2f} GB"
            if gpu_peaks else "Peak allocated GPU memory: N/A",
        ])
    else:
        lines.append(
            "No timing averages are reported until every planned task succeeds."
        )
    return "\n".join(lines) + "\n"


def write_summary(output_dir, summary):
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.txt").write_text(summary, encoding="utf-8")


def prepare_page_records(image_paths, pdf_dir, ground_truth_dir, ocr_mode,
                         ocr_language):
    records = []
    for image_path in image_paths:
        tender_id = image_path.parent.name
        match = re.fullmatch(r"page_(\d+)", image_path.stem)
        if match is None:
            raise ValueError(f"Unexpected page image name: {image_path.name}")
        page_number = int(match.group(1))
        pdf_path = find_pdf(pdf_dir, tender_id)
        source_text, source_kind = extract_page_text(
            pdf_path,
            page_number,
            ocr_mode=ocr_mode,
            language=ocr_language,
        )
        records.append({
            "image_path": image_path,
            "tender_id": tender_id,
            "page": image_path.stem,
            "page_number": page_number,
            "pdf_path": pdf_path,
            "source_text": source_text,
            "source_kind": source_kind,
            "input_hash": hash_inputs(image_path, source_text),
            "ground_truth": load_ground_truth(
                ground_truth_dir,
                tender_id,
                page_number,
            ),
        })
    return records


def run_experiment(args):
    device = resolve_device(args.device)
    image_paths = select_images(
        args.image_dir,
        tender_ids=args.tender_ids,
        max_pages=args.max_pages,
    )
    page_records = prepare_page_records(
        image_paths,
        args.pdf_dir,
        args.ground_truth_dir,
        args.ocr_mode,
        args.ocr_language,
    )
    processor = AutoProcessor.from_pretrained(
        args.model_id,
        revision=args.model_revision,
    )
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model_id,
        revision=args.model_revision,
        torch_dtype=dtype,
        attn_implementation="eager",
    )
    model.to(device)
    model.eval()

    resolved_revision = (
        getattr(model.config, "_commit_hash", None)
        or getattr(processor, "_commit_hash", None)
        or args.model_revision
    )
    options = {**GENERATION_OPTIONS, "max_new_tokens": args.max_new_tokens}
    prompts = {
        "markdown": MARKDOWN_PROMPT,
        "question_answer": QUESTION_PROMPT,
    }
    run_key = build_run_key(
        args.model_id,
        resolved_revision,
        device,
        prompts,
        options,
        [
            (
                record["tender_id"],
                record["page"],
                record["input_hash"],
            )
            for record in page_records
        ],
    )
    run_dir = args.output_dir / "runs" / run_key
    outputs_dir = run_dir / "outputs"
    rejected_dir = run_dir / "rejected"
    metrics_path = run_dir / "metrics.csv"
    results_path = run_dir / "all_outputs.json"
    planned_tasks = len(page_records) * 2
    metrics = read_metrics(metrics_path)
    successful_keys = existing_successful_keys(metrics)
    if results_path.is_file():
        results = json.loads(results_path.read_text(encoding="utf-8"))
    else:
        results = {
            "run_key": run_key,
            "model_id": args.model_id,
            "resolved_revision": resolved_revision,
            "results": [],
        }
    page_records_by_key = {
        (record["tender_id"], record["page"]): record
        for record in page_records
    }
    for metric in metrics:
        identity = (
            metric.get("tender_id"),
            metric.get("page"),
            metric.get("task"),
            metric.get("input_hash"),
        )
        if identity not in successful_keys:
            continue
        page_record = page_records_by_key.get(identity[:2])
        output_path = Path(metric["output_file"])
        if page_record is None or not output_path.is_file():
            continue
        saved_text = output_path.read_text(encoding="utf-8")
        upsert_result(results, {
            "tender_id": identity[0],
            "page": identity[1],
            "task": identity[2],
            "source_kind": page_record["source_kind"],
            "output": saved_text,
            "field_evaluation": evaluate_fields(
                saved_text,
                page_record["ground_truth"],
            ),
        })
    save_json(results_path, results)

    process = psutil.Process()
    peak_ram = [process.memory_info().rss]
    stop_monitor = threading.Event()

    def monitor_ram():
        while not stop_monitor.is_set():
            peak_ram[0] = max(peak_ram[0], process.memory_info().rss)
            stop_monitor.wait(0.1)

    monitor = threading.Thread(target=monitor_ram, daemon=True)
    monitor.start()
    write_summary(
        args.output_dir,
        build_summary(
            args.model_id,
            resolved_revision,
            device,
            run_key,
            planned_tasks,
            metrics,
            peak_ram[0],
        ),
    )

    try:
        for index, record in enumerate(page_records, start=1):
            image_path = record["image_path"]
            tender_id = record["tender_id"]
            page_name = record["page"]
            input_hash = record["input_hash"]
            print(f"Page {index}/{len(page_records)}: {tender_id} {page_name}")

            for task_name in ("markdown", "question_answer"):
                identity = (tender_id, page_name, task_name, input_hash)
                if identity in successful_keys:
                    print(f"Skipping successful task: {task_name}")
                    continue

                prompt = build_prompt(task_name, record["source_text"])
                with Image.open(image_path) as original:
                    image = original.convert("RGB")
                try:
                    output_text, elapsed, gpu_peak = run_vlm(
                        model,
                        processor,
                        image,
                        prompt,
                        device,
                        args.max_new_tokens,
                    )
                finally:
                    image.close()
                errors = output_validation_errors(
                    output_text,
                    record["source_text"],
                )
                if not record["source_text"]:
                    errors.append(
                        "PDF/OCR text unavailable; critical values cannot "
                        "be verified"
                    )
                field_result = evaluate_fields(
                    output_text,
                    record["ground_truth"],
                )
                attempt = 1 + sum(
                    row.get("tender_id") == tender_id
                    and row.get("page") == page_name
                    and row.get("task") == task_name
                    and row.get("input_hash") == input_hash
                    for row in metrics
                )
                status = "rejected" if errors else "success"
                output_path = (
                    outputs_dir / f"{tender_id}_{page_name}_{task_name}.md"
                    if status == "success"
                    else rejected_dir / f"{tender_id}_{page_name}_{task_name}_attempt_{attempt}.md"
                )
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(output_text, encoding="utf-8")
                row = {
                    "run_key": run_key,
                    "input_hash": input_hash,
                    "tender_id": tender_id,
                    "page": page_name,
                    "task": task_name,
                    "attempt": attempt,
                    "status": status,
                    "seconds": f"{elapsed:.2f}",
                    "gpu_peak_allocated_bytes": gpu_peak,
                    "fields_checked": field_result["fields_checked"],
                    "fields_matched": field_result["fields_matched"],
                    "field_accuracy": (
                        f"{field_result['field_accuracy']:.6f}"
                        if field_result["field_accuracy"] is not None
                        else ""
                    ),
                    "validation_errors": " | ".join(errors),
                    "output_file": str(output_path),
                }
                append_metric(metrics_path, row)
                metrics.append(row)

                if status == "success":
                    successful_keys.add(identity)
                    upsert_result(results, {
                        "tender_id": tender_id,
                        "page": page_name,
                        "task": task_name,
                        "source_kind": record["source_kind"],
                        "output": output_text,
                        "field_evaluation": field_result,
                    })
                    save_json(results_path, results)
                    print(
                        f"{task_name} accepted in {elapsed:.2f}s; "
                        f"saved to {output_path}"
                    )
                else:
                    print(
                        f"{task_name} rejected; saved to {output_path}: "
                        + "; ".join(errors)
                    )

                write_summary(
                    args.output_dir,
                    build_summary(
                        args.model_id,
                        resolved_revision,
                        device,
                        run_key,
                        planned_tasks,
                        metrics,
                        peak_ram[0],
                    ),
                )
                del image

    finally:
        stop_monitor.set()
        monitor.join()

    summary = build_summary(
        args.model_id,
        resolved_revision,
        device,
        run_key,
        planned_tasks,
        metrics,
        peak_ram[0],
    )
    write_summary(args.output_dir, summary)
    print(summary)
    return 0 if len(successful_keys) == planned_tasks else 1


def evaluate_legacy_outputs(
    metrics_path=DEFAULT_OUTPUT_DIR / "metrics.csv",
    output_dir=DEFAULT_OUTPUT_DIR / "outputs",
    pdf_dir=DEFAULT_PDF_DIR,
    ground_truth_dir=DATASET_DIR / "questions",
):
    rows = read_metrics(metrics_path)
    evaluation_path = metrics_path.parent / "legacy_field_accuracy.csv"
    fields = (
        "tender_id",
        "page",
        "task",
        "fields_checked",
        "fields_matched",
        "field_accuracy",
        "prompt_echo",
        "critical_value_errors",
    )
    evaluations = []
    for row in rows:
        tender_id = row["tender_id"]
        page_name = row["page"]
        page_number = int(page_name.rsplit("_", 1)[1])
        task_name = row["task"]
        output_path = output_dir / (
            f"{tender_id}_{page_name}_{task_name}.md"
        )
        if not output_path.is_file():
            continue
        output_text = output_path.read_text(encoding="utf-8")
        pdf_path = find_pdf(pdf_dir, tender_id)
        source_text, _ = extract_page_text(
            pdf_path,
            page_number,
            ocr_mode="none",
        )
        validation_errors = output_validation_errors(output_text, source_text)
        field_result = evaluate_fields(
            output_text,
            load_ground_truth(ground_truth_dir, tender_id, page_number),
        )
        evaluations.append({
            "tender_id": tender_id,
            "page": page_name,
            "task": task_name,
            "fields_checked": field_result["fields_checked"],
            "fields_matched": field_result["fields_matched"],
            "field_accuracy": (
                f"{field_result['field_accuracy']:.6f}"
                if field_result["field_accuracy"] is not None
                else ""
            ),
            "prompt_echo": "yes" if any(
                "prompt" in error or "loop" in error
                for error in validation_errors
            ) else "no",
            "critical_value_errors": " | ".join(
                error for error in validation_errors
                if "email" in error or "number token" in error
            ),
        })

    with evaluation_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(evaluations)

    checked = sum(int(row["fields_checked"]) for row in evaluations)
    matched = sum(int(row["fields_matched"]) for row in evaluations)
    echo_count = sum(row["prompt_echo"] == "yes" for row in evaluations)
    critical_count = sum(
        bool(row["critical_value_errors"]) for row in evaluations
    )
    print(f"Legacy task records evaluated: {len(evaluations)}")
    print(f"Checked fields matched: {matched}/{checked}")
    print(f"Field accuracy: {matched / checked:.1%}" if checked else "Field accuracy: N/A")
    print(f"Prompt-echo/loop outputs: {echo_count}")
    print(f"Outputs with critical-value errors: {critical_count}")
    print(f"Details: {evaluation_path}")
    return evaluation_path


def main(argv=None):
    args = parse_args(argv)
    if args.evaluate_legacy:
        evaluate_legacy_outputs()
        return 0
    try:
        return run_experiment(args)
    except (FileNotFoundError, OCRUnavailableError, RuntimeError, ValueError) as error:
        print(f"Task 6 run failed: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
