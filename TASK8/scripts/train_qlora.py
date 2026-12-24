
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
    Trainer,
    TrainerCallback
)
from peft import LoraConfig, get_peft_model


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TRAIN_FILE = os.path.join(
    BASE_DIR, "dataset", "train_all.jsonl"
)

VALIDATION_FILE = os.path.join(
    BASE_DIR, "dataset", "validation_all.jsonl"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "outputs", "qlora"
)

RESULTS_DIR = os.path.join(
    BASE_DIR, "results"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

MAX_LENGTH = 512
LEARNING_RATE = 1e-4
EPOCHS = 1


# --------------------------------------------------
# 2. Measure peak process RAM
# --------------------------------------------------

process = psutil.Process(os.getpid())

peak_ram_mb = 0
monitoring = True


def monitor_ram():
    global peak_ram_mb

    while monitoring:
        ram = process.memory_info().rss / (1024 ** 2)

        if ram > peak_ram_mb:
            peak_ram_mb = ram

        time.sleep(0.2)


ram_thread = threading.Thread(
    target=monitor_ram,
    daemon=True
)

ram_thread.start()


# --------------------------------------------------
# 3. Load tokenizer
# --------------------------------------------------

print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

tokenizer.padding_side = "right"


# --------------------------------------------------
# 4. Load datasets
# --------------------------------------------------

print("Loading training and validation data...")

dataset = load_dataset(
    "json",
    data_files={
        "train": TRAIN_FILE,
        "validation": VALIDATION_FILE
    }
)

print("Training examples:", len(dataset["train"]))
print("Validation examples:", len(dataset["validation"]))


# --------------------------------------------------
# 5. Tokenize and mask question tokens
# --------------------------------------------------

def preprocess(example):

    prompt_text = (
        f"Question: {example['prompt']}\n"
        "Answer:"
    )

    full_text = (
        prompt_text
        + " "
        + example["completion"]
        + tokenizer.eos_token
    )

    prompt_tokens = tokenizer(
        prompt_text,
        add_special_tokens=True
    )["input_ids"]

    full_tokens = tokenizer(
        full_text,
        add_special_tokens=True,
        truncation=True,
        max_length=MAX_LENGTH
    )["input_ids"]

    prompt_length = min(
        len(prompt_tokens),
        len(full_tokens)
    )

    labels = full_tokens.copy()

    labels[:prompt_length] = [-100] * prompt_length

    return {
        "input_ids": full_tokens,
        "attention_mask": [1] * len(full_tokens),
        "labels": labels
    }


print("Preprocessing datasets...")

tokenized_dataset = dataset.map(
    preprocess,
    remove_columns=dataset["train"].column_names
)


# --------------------------------------------------
# 6. Padding collator
# --------------------------------------------------

def data_collator(features):

    max_length = max(
        len(item["input_ids"])
        for item in features
    )

    input_ids = []
    attention_masks = []
    labels = []

    for item in features:

        padding_length = (
            max_length - len(item["input_ids"])
        )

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


# --------------------------------------------------
# 7. Configure NF4 quantization
# --------------------------------------------------

print("Configuring 4-bit NF4 quantization...")

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float32,
    bnb_4bit_use_double_quant=True
)


# --------------------------------------------------
# 8. Load model
# --------------------------------------------------

print("Loading Qwen in 4-bit CPU mode...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=quant_config,
    device_map={"": "cpu"}
)

model.config.use_cache = False


# --------------------------------------------------
# 9. Attach LoRA adapters
# --------------------------------------------------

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

model = get_peft_model(
    model,
    lora_config
)

model.print_trainable_parameters()


# --------------------------------------------------
# 10. Training configuration
# --------------------------------------------------

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=1,
    learning_rate=LEARNING_RATE,
    logging_steps=1,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=1,
    report_to="none",
    use_cpu=True,
    dataloader_num_workers=0,
    optim="adamw_torch",
    max_grad_norm=1.0
)


# --------------------------------------------------
# 11. Trainer
# --------------------------------------------------

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["validation"],
    data_collator=data_collator
)


# --------------------------------------------------
# 12. Train
# --------------------------------------------------

print("\nStarting QLoRA training...")

start_time = time.time()

train_result = trainer.train()

training_time = time.time() - start_time

print("\nQLoRA training completed!")

# Save adapter
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)


# --------------------------------------------------
# 13. Evaluate
# --------------------------------------------------

print("\nRunning validation...")

evaluation = trainer.evaluate()

validation_loss = evaluation["eval_loss"]

print("Validation loss:", validation_loss)


# --------------------------------------------------
# 14. Save measurements
# --------------------------------------------------

monitoring = False
ram_thread.join(timeout=2)

result = {
    "model": MODEL_NAME,
    "method": "QLoRA",
    "quantization": "NF4 4-bit",
    "device": "CPU",
    "training_examples": len(dataset["train"]),
    "validation_examples": len(dataset["validation"]),
    "epochs": EPOCHS,
    "training_time_seconds": training_time,
    "average_step_time_seconds": (
        training_time / train_result.global_step
        if train_result.global_step > 0
        else None
    ),
    "training_steps": train_result.global_step,
    "validation_loss": validation_loss,
    "peak_process_ram_mb": peak_ram_mb,
    "trainable_parameters": 1081344
}

result_file = os.path.join(
    RESULTS_DIR,
    "qlora_results.json"
)

with open(
    result_file,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        result,
        file,
        indent=4
    )

print("\nFinal QLoRA results:")
print(json.dumps(result, indent=4))
print("\nResults saved to:", result_file)
