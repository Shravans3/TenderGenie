
from pathlib import Path
import json
import re

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
OLD_TEXT_DIR = DATASET_DIR / "extracted_text" / "old_gem"
NEW_TEXT_DIR = DATASET_DIR / "extracted_text" / "new_gem"

OUTPUT_DIR = DATASET_DIR / "context_aware"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILES = {
    "train_T001.jsonl": OLD_TEXT_DIR / "T001.txt",
    "train_T002.jsonl": OLD_TEXT_DIR / "T002.txt",
    "train_T003.jsonl": OLD_TEXT_DIR / "T003.txt",
    "train_T004.jsonl": OLD_TEXT_DIR / "T004.txt",
    "train_T005.jsonl": OLD_TEXT_DIR / "T005.txt",
}

VALIDATION_FILES = {
    "validation_10067275.jsonl": NEW_TEXT_DIR / "GeM-Bidding-10067275.txt",
    "validation_10120731.jsonl": NEW_TEXT_DIR / "GeM-Bidding-10120731.txt",
    "validation_10192070.jsonl": NEW_TEXT_DIR / "GeM-Bidding-10192070.txt",
    "validation_10198702.jsonl": NEW_TEXT_DIR / "GeM-Bidding-10198702.txt",
    "validation_9830361.jsonl": NEW_TEXT_DIR / "GeM-Bidding-9830361.txt",
}

STOP_WORDS = {
    "what", "which", "where", "when", "does", "are",
    "the", "and", "for", "from", "with", "this", "that",
    "must", "required", "give", "given", "tell", "please",
    "does", "there", "their", "have", "has", "was", "were",
    "how", "many", "much", "can", "will", "would", "should",
    "into", "under", "over", "about", "between", "criteria",
}

GENERIC_ANSWERS = {
    "yes", "no", "not specified", "not mentioned",
    "not applicable", "na", "n/a",
}


def load_jsonl(path):
    records = []

    with open(path, "r", encoding="utf-8-sig") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    return records


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


QUESTION_KEYWORDS = {
    "packaging": ["packing", "marking", "hdpe", "jerry-can"],
    "turnover relaxation": [
        "mse",
        "relaxation for turnover",
        "complete relaxation",
        "turnover"
    ],
}


def get_keywords(text):
    return {
        word for word in tokenize(text)
        if len(word) > 2 and word not in STOP_WORDS
    }


def find_evidence(text, question, window_lines=12):
    lines = text.splitlines()
    if "turnover relaxation" in question.lower():
        for i, line in enumerate(lines):
            if "Relaxation for Turnover" in line:
                start = max(0, i - 2)
                end = min(len(lines), i + 3)
                return "\n".join(lines[start:end]).strip(), 10

    question_words = get_keywords(question)
    for key, keywords in QUESTION_KEYWORDS.items():
        if key in question.lower() or all(word in question.lower() for word in key.split()):
            question_words.update(keywords)

    best_score = 0
    best_start = 0
    best_end = 0

    for start in range(len(lines)):
        end = min(len(lines), start + window_lines)
        passage = "\n".join(lines[start:end])
        passage_lower = passage.lower()

        passage_words = set(tokenize(passage))

        question_score = len(question_words & passage_words) * 2

    
    

        score = question_score 

        if score > best_score:
            best_score = score
            best_start = start
            best_end = end

    if best_score < 2:
        return "", best_score

    evidence = "\n".join(lines[best_start:best_end]).strip()

    return evidence, best_score


def process_files(file_map, split_name):
    all_examples = []
    weak_examples = []

    for filename, text_path in file_map.items():
        jsonl_path = DATASET_DIR / filename

        if not jsonl_path.exists() or not text_path.exists():
            raise FileNotFoundError(
                f"Missing source file: {jsonl_path} or {text_path}"
            )

        records = load_jsonl(jsonl_path)
        tender_text = text_path.read_text(
            encoding="utf-8-sig",
            errors="replace"
        )

        tender_id = text_path.stem

        for index, record in enumerate(records, start=1):
            question = record["prompt"]
            answer = record["completion"]

            evidence, score = find_evidence(
                tender_text,
                question
            )

            if not evidence:
                weak_examples.append(
                    (filename, index, question, score)
                )
                evidence = (
                    "No reliable evidence passage was found. "
                    "The answer must be checked against the source tender."
                )

            prompt = (
                f"Tender: {tender_id}\n\n"
                f"Tender Evidence:\n{evidence}\n\n"
                f"Question: {question}\n"
                f"Answer:"
            )

            all_examples.append({
                "prompt": prompt,
                "completion": answer
            })

    output_path = OUTPUT_DIR / f"{split_name}_context.jsonl"

    with open(output_path, "w", encoding="utf-8") as file:
        for example in all_examples:
            file.write(json.dumps(example, ensure_ascii=False) + "\n")

    print(f"\n{split_name.upper()} DATASET")
    print(f"Examples created: {len(all_examples)}")
    print(f"Weak evidence matches: {len(weak_examples)}")
    print(f"Saved: {output_path}")

    if weak_examples:
        print("\nExamples requiring review:")
        for filename, index, question, score in weak_examples[:15]:
            print(
                f"{filename}, example {index}, "
                f"score={score}: {question}"
            )

    return len(all_examples), len(weak_examples)


if __name__ == "__main__":
    print("Building context-aware TenderGenie datasets...")

    train_count, train_weak = process_files(
        TRAIN_FILES, "train"
    )

    validation_count, validation_weak = process_files(
        VALIDATION_FILES, "validation"
    )

    print("\n========== FINAL SUMMARY ==========")
    print(f"Training examples: {train_count}")
    print(f"Validation examples: {validation_count}")
    print(f"Total examples: {train_count + validation_count}")
    print(f"Weak matches: {train_weak + validation_weak}")
    print("Dataset generation completed.")
