
import json
import time
import gc
import torch

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

TEST_FILE = "TASK8/dataset/task8b/test.jsonl"

MODELS = {
    "Original LoRA": "TASK8/outputs/task8b_lora",
    "GRPO": "TASK9/outputs/grpo_model"
}

FIELDS = [
    "tender_number",
    "bid_end_date",
    "emd_amount",
    "organisation"
]

MAX_NEW_TOKENS = 256


def load_test_data():
    records = []

    with open(TEST_FILE, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    return records


def extract_json(text):
    decoder = json.JSONDecoder()

    start = text.find("{")

    if start == -1:
        return None

    try:
        result, _ = decoder.raw_decode(text[start:])
        return result if isinstance(result, dict) else None
    except json.JSONDecodeError:
        return None


def load_model(adapter_path):
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.float32,
        low_cpu_mem_usage=True
    )

    model = PeftModel.from_pretrained(
        base_model,
        adapter_path
    )

    model.eval()
    return model


def generate_answer(model, tokenizer, prompt):
    messages = [
        {
            "role": "user",
            "content": prompt
        }
    ]

    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        formatted_prompt,
        return_tensors="pt"
    )

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]

    return tokenizer.decode(
        new_tokens,
        skip_special_tokens=True
    ).strip()


def evaluate_model(model_name, adapter_path, records, tokenizer):
    print("\n" + "=" * 60)
    print("EVALUATING:", model_name)
    print("=" * 60)

    model = load_model(adapter_path)

    correct = {field: 0 for field in FIELDS}
    total_time = 0

    for index, record in enumerate(records, start=1):
        prompt = record["input"]
        expected = record["target"]

        start_time = time.time()

        answer = generate_answer(
            model,
            tokenizer,
            prompt
        )

        elapsed = time.time() - start_time
        total_time += elapsed

        predicted = extract_json(answer)

        print(f"\nExample {index}/{len(records)}: {record.get('example_id', 'Unknown')}")

        if predicted is None:
            print("Invalid JSON output")
            continue

        for field in FIELDS:
            predicted_value = predicted.get(field)
            expected_value = expected.get(field)

            if predicted_value == expected_value:
                correct[field] += 1

        print("Inference time:", round(elapsed, 2), "seconds")

    print("\nFIELD EXACT MATCH RESULTS")
    print("-" * 45)

    for field in FIELDS:
        accuracy = correct[field] / len(records) * 100

        print(
            f"{field}: "
            f"{correct[field]}/{len(records)} "
            f"({accuracy:.2f}%)"
        )

    total_correct = sum(correct.values())
    total_fields = len(records) * len(FIELDS)

    overall_accuracy = total_correct / total_fields * 100

    print("\nOverall field accuracy:", round(overall_accuracy, 2), "%")
    print("Total inference time:", round(total_time, 2), "seconds")

    del model
    gc.collect()

    return correct, total_time


def main():
    print("Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "left"

    records = load_test_data()

    print("Test examples:", len(records))

    results = {}

    for model_name, adapter_path in MODELS.items():
        correct, elapsed = evaluate_model(
            model_name,
            adapter_path,
            records,
            tokenizer
        )

        results[model_name] = {
            "correct": correct,
            "inference_time": elapsed
        }

    print("\n\n" + "=" * 60)
    print("FINAL MODEL COMPARISON")
    print("=" * 60)

    for model_name, result in results.items():
        print("\n", model_name)

        for field in FIELDS:
            accuracy = (
                result["correct"][field] / len(records)
            ) * 100

            print(f"{field}: {accuracy:.2f}%")

        print(
            "Inference time:",
            round(result["inference_time"], 2),
            "seconds"
        )

    print("\nEVALUATION COMPLETE")


if __name__ == "__main__":
    main()
