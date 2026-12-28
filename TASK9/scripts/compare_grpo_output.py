
import gc
import json
import torch

from datasets import load_from_disk
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

DATASET_PATH = "TASK9/dataset/grpo_hf"

ORIGINAL_ADAPTER = "TASK8/outputs/task8b_lora"
GRPO_ADAPTER = "TASK9/outputs/grpo_model"

MAX_NEW_TOKENS = 256


def load_model(adapter_path):
    print(f"\nLoading adapter: {adapter_path}")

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


def compare_fields(predicted_text, expected):
    try:
        predicted = json.loads(predicted_text)
    except json.JSONDecodeError:
        print("Invalid JSON. Cannot compare fields.")
        return

    print("\nFIELD-BY-FIELD COMPARISON")

    for field, expected_value in expected.items():
        predicted_value = predicted.get(field)

        match = predicted_value == expected_value

        print(
            f"{field}: "
            f"{'CORRECT' if match else 'INCORRECT'}"
        )
        print("  Expected:", expected_value)
        print("  Predicted:", predicted_value)


def main():
    print("Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = load_from_disk(DATASET_PATH)

    # Use the first T001 example.
    sample = dataset[0]

    prompt = sample["prompt"][0]["content"]
    expected = sample["target"]

    print("\nExample ID:", sample["example_id"])
    print("\nExpected output:")
    print(json.dumps(expected, indent=4))

    # Test original Task 8B LoRA.
    original_model = load_model(ORIGINAL_ADAPTER)

    print("\nGenerating original LoRA answer...")
    original_answer = generate_answer(
        original_model,
        tokenizer,
        prompt
    )

    print("\n" + "=" * 55)
    print("ORIGINAL TASK 8B LoRA OUTPUT")
    print("=" * 55)
    print(original_answer)

    compare_fields(original_answer, expected)

    import gc

    del original_model
    gc.collect()

    # Test GRPO adapter.
    grpo_model = load_model(GRPO_ADAPTER)

    print("\nGenerating GRPO answer...")
    grpo_answer = generate_answer(
        grpo_model,
        tokenizer,
        prompt
    )

    print("\n" + "=" * 55)
    print("GRPO MODEL OUTPUT")
    print("=" * 55)
    print(grpo_answer)

    compare_fields(grpo_answer, expected)

    print("\nCOMPARISON COMPLETE")


if __name__ == "__main__":
    main()
