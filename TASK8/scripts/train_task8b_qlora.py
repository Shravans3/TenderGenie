
import os
import json
import time
import threading
import psutil
import torch

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training
)


# 1. Configuration

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

TRAIN_FILE = os.path.join(
    BASE_DIR, "dataset", "task8b", "train.jsonl"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "outputs", "task8b_qlora"
)

RESULTS_DIR = os.path.join(
    BASE_DIR, "results"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

MAX_LENGTH = 2048
LEARNING_RATE = 1e-4
EPOCHS = 1


# 2. Monitor peak RAM

process = psutil.Process(os.getpid())

peak_ram_mb = 0
monitoring = True


def monitor_ram():
    global peak_ram_mb

    while monitoring:
        ram = process.memory_info().rss / (1024 ** 2)
        peak_ram_mb = max(peak_ram_mb, ram)
        time.sleep(0.2)


ram_thread = threading.Thread(
    target=monitor_ram,
    daemon=True
)

ram_thread.start()


# 3. Load tokenizer

print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


# 4. Load Task 8B training data

print("Loading Task 8B training dataset...")

dataset = load_dataset(
    "json",
    data_files={"train": TRAIN_FILE}
)

print("Training examples:", len(dataset["train"]))


# 5. Prepare input and target tokens

def preprocess(example):

    messages = [
        {
            "role": "user",
            "content": example["input"]
        }
    ]

    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    prompt_ids = tokenizer(
        prompt_text,
        add_special_tokens=False
    )["input_ids"]

    answer_ids = tokenizer(
        example["output"] + tokenizer.eos_token,
        add_special_tokens=False
    )["input_ids"]

    if len(answer_ids) >= MAX_LENGTH:
        raise ValueError("Target answer exceeds MAX_LENGTH")

    available_prompt_length = MAX_LENGTH - len(answer_ids)

    if len(prompt_ids) > available_prompt_length:
        prompt_ids = prompt_ids[-available_prompt_length:]

    input_ids = prompt_ids + answer_ids

    labels = (
        [-100] * len(prompt_ids)
        + answer_ids
    )

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels
    }


print("Tokenizing training examples...")

tokenized_dataset = dataset.map(
    preprocess,
    remove_columns=dataset["train"].column_names
)["train"]


# 6. Padding collator

def data_collator(features):

    max_length = max(
        len(item["input_ids"])
        for item in features
    )

    input_ids = []
    attention_masks = []
    labels = []

    for item in features:

        padding_length = max_length - len(item["input_ids"])

        input_ids.append(
            item["input_ids"]
            + [tokenizer.pad_token_id] * padding_length
        )

        attention_masks.append(
            item["attention_mask"]
            + [0] * padding_length
        )

        labels.append(
            item["labels"]
            + [-100] * padding_length
        )

    return {
        "input_ids": torch.tensor(input_ids),
        "attention_mask": torch.tensor(attention_masks),
        "labels": torch.tensor(labels)
    }


# 7. Configure 4-bit NF4 quantization

print("\nConfiguring 4-bit NF4 quantization...")

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float32,
    bnb_4bit_use_double_quant=True
)


# 8. Load base model in 4-bit CPU mode

print("\nLoading Qwen in 4-bit NF4 CPU mode...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=quant_config,
    device_map={"": "cpu"}
)

model.config.use_cache = False
model.config.pad_token_id = tokenizer.pad_token_id

print("Model loaded in 4-bit:", model.is_loaded_in_4bit)


# 9. Prepare model for QLoRA

print("\nPreparing model for k-bit training...")

model = prepare_model_for_kbit_training(model)


# 10. Configure LoRA adapters

print("Attaching QLoRA adapters...")

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj"
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)

model.print_trainable_parameters()


# 11. Training configuration

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=1,
    learning_rate=LEARNING_RATE,
    logging_steps=1,
    save_strategy="no",
    report_to="none",
    use_cpu=True,
    dataloader_num_workers=0,
    optim="adamw_torch",
    max_grad_norm=1.0
)


# 12. Trainer

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator
)


# 13. Train QLoRA

print("\nStarting Task 8B QLoRA training...")

start_time = time.time()

train_result = trainer.train()

training_time = time.time() - start_time

print("\nTask 8B QLoRA training completed!")


# 14. Save adapter and tokenizer

trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)


# 15. Save measurements

monitoring = False
ram_thread.join(timeout=2)

result = {
    "model": MODEL_NAME,
    "task": "8B",
    "method": "QLoRA",
    "quantization": "NF4 4-bit",
    "device": "CPU",
    "training_examples": len(tokenized_dataset),
    "epochs": EPOCHS,
    "training_steps": train_result.global_step,
    "training_time_seconds": training_time,
    "average_step_time_seconds": (
        training_time / train_result.global_step
        if train_result.global_step > 0
        else None
    ),
    "peak_process_ram_mb": peak_ram_mb,
    "trainable_parameters": sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )
}

result_file = os.path.join(
    RESULTS_DIR,
    "task8b_qlora_results.json"
)

with open(result_file, "w", encoding="utf-8") as file:
    json.dump(result, file, indent=4)

print("\nFINAL TASK 8B QLoRA RESULTS")
print(json.dumps(result, indent=4))

print("\nResults saved to:", result_file)
