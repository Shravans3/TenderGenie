
import os
import json
import time
import gc
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)

from peft import PeftModel


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

LORA_DIR = os.path.join(BASE_DIR, "outputs", "lora")
QLORA_DIR = os.path.join(BASE_DIR, "outputs", "qlora")

RESULTS_DIR = os.path.join(BASE_DIR, "results")

TENDER_FILE = os.path.join(
    BASE_DIR,
    "dataset",
    "extracted_text",
    "new_gem",
    "GeM-Bidding-10067275.txt"
)

os.makedirs(RESULTS_DIR, exist_ok=True)


# --------------------------------------------------
# 2. Read tender document
# --------------------------------------------------

print("Reading tender document...")

with open(TENDER_FILE, "r", encoding="utf-8") as file:
    tender_text = file.read()

print("Tender characters:", len(tender_text))


# --------------------------------------------------
# 3. Test questions and expected answers
# --------------------------------------------------

test_cases = [
    {
        "question": "What is the bid number?",
        "expected_answer": "GEM/2026/B/8188600"
    },
    {
        "question": "What is the bid end date and time?",
        "expected_answer": "12-11-2026 16:00:00"
    },
    {
        "question": "What is the bid opening date and time?",
        "expected_answer": "13-11-2026 16:00:00"
    },
    {
        "question": "What is the bid validity period?",
        "expected_answer": "120 days"
    },
    {
        "question": "What is the EMD amount?",
        "expected_answer": "INR 1,20,000"
    },
    {
        "question": "What is the ePBG percentage?",
        "expected_answer": "5%"
    },
    {
        "question": "What is the minimum average annual turnover required from the bidder?",
        "expected_answer": "INR 30 lakh"
    },
    {
        "question": "What is the minimum past experience required?",
        "expected_answer": "3 years"
    }
]


# --------------------------------------------------
# 4. Load tokenizer
# --------------------------------------------------

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


# --------------------------------------------------
# 5. Generate answer using tender context
# --------------------------------------------------

def generate_answer(model, question):

    prompt = (
        "Use the following tender document to answer the question.\n"
        "Answer only using information present in the document.\n"
        "If the information is not available, say Not mentioned.\n\n"
        f"TENDER DOCUMENT:\n{tender_text}\n\n"
        f"QUESTION: {question}\n"
        "ANSWER:"
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    )

    start_time = time.time()

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=80,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    elapsed = time.time() - start_time

    new_tokens = outputs[0][
        inputs["input_ids"].shape[1]:
    ]

    answer = tokenizer.decode(
        new_tokens,
        skip_special_tokens=True
    ).strip()

    return answer, elapsed


# --------------------------------------------------
# 6. Evaluate one model
# --------------------------------------------------

def evaluate_model(model, model_name):

    print(f"\n{'=' * 55}")
    print(f"Testing {model_name}")
    print(f"{'=' * 55}")

    model_results = []

    for index, case in enumerate(test_cases, start=1):

        question = case["question"]

        print(f"\nQuestion {index}: {question}")

        answer, elapsed = generate_answer(
            model,
            question
        )

        print("Expected:", case["expected_answer"])
        print("Generated:", answer)
        print("Time:", round(elapsed, 2), "seconds")

        model_results.append({
            "question": question,
            "expected_answer": case["expected_answer"],
            "generated_answer": answer,
            "inference_time_seconds": round(elapsed, 2)
        })

    average_time = sum(
        item["inference_time_seconds"]
        for item in model_results
    ) / len(model_results)

    print(
        f"\n{model_name} average inference time:",
        round(average_time, 2),
        "seconds"
    )

    return {
        "model": model_name,
        "results": model_results,
        "average_inference_time_seconds": round(average_time, 2)
    }


# --------------------------------------------------
# 7. Load and test LoRA
# --------------------------------------------------

print("\nLoading LoRA model...")

base_lora = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float32
)

lora_model = PeftModel.from_pretrained(
    base_lora,
    LORA_DIR
)

lora_model.eval()

lora_results = evaluate_model(
    lora_model,
    "LoRA"
)

# Release LoRA memory before loading QLoRA
del lora_model
del base_lora

gc.collect()


# --------------------------------------------------
# 8. Load and test QLoRA
# --------------------------------------------------

print("\nLoading QLoRA model...")

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float32,
    bnb_4bit_use_double_quant=True
)

base_qlora = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=quant_config,
    device_map={"": "cpu"}
)

qlora_model = PeftModel.from_pretrained(
    base_qlora,
    QLORA_DIR
)

qlora_model.eval()

qlora_results = evaluate_model(
    qlora_model,
    "QLoRA"
)

del qlora_model
del base_qlora

gc.collect()


# --------------------------------------------------
# 9. Save comparison results
# --------------------------------------------------

final_results = {
    "model_name": MODEL_NAME,
    "tender_file": os.path.basename(TENDER_FILE),
    "tender_character_count": len(tender_text),
    "test_question_count": len(test_cases),
    "lora": lora_results,
    "qlora": qlora_results
}

result_file = os.path.join(
    RESULTS_DIR,
    "grounded_lora_qlora_comparison.json"
)

with open(result_file, "w", encoding="utf-8") as file:
    json.dump(
        final_results,
        file,
        indent=4,
        ensure_ascii=False
    )

print("\nGrounded inference comparison completed!")
print("Results saved to:", result_file)
