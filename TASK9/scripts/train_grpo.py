
import os
import json
import torch

from datasets import load_from_disk
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from trl import GRPOConfig, GRPOTrainer

from grpo_reward_functions import (
    valid_json_reward,
    no_repetition_reward,
    fields_correct_reward,
    exact_schema_reward_batch
)


# --------------------------------------------------
# 1. Paths and model configuration
# --------------------------------------------------

ADAPTER_PATH = "TASK8/outputs/task8b_lora"
DATASET_PATH = "TASK9/dataset/grpo_hf"
OUTPUT_PATH = "TASK9/outputs/grpo_model_5steps"

REWARD_OUTPUT = "TASK9/results/grpo_reward_history.json"

os.makedirs(OUTPUT_PATH, exist_ok=True)
os.makedirs("TASK9/results", exist_ok=True)

torch.set_num_threads(4)

# Read original base model from adapter configuration
with open(
    os.path.join(ADAPTER_PATH, "adapter_config.json"),
    "r",
    encoding="utf-8"
) as file:
    adapter_config = json.load(file)

BASE_MODEL = adapter_config["base_model_name_or_path"]

print("Base model:", BASE_MODEL)
print("Device: CPU")


# --------------------------------------------------
# 2. Load tokenizer
# --------------------------------------------------

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

tokenizer.padding_side = "left"


# --------------------------------------------------
# 3. Load base model and Task 8B LoRA adapter
# --------------------------------------------------

print("\nLoading base model...")

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float32,
    low_cpu_mem_usage=True
)

print("\nLoading Task 8B LoRA adapter...")

model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_PATH,
    is_trainable=True
)

model.config.use_cache = False

model.print_trainable_parameters()


# --------------------------------------------------
# 4. Load GRPO dataset
# --------------------------------------------------

print("\nLoading GRPO dataset...")

dataset = load_from_disk(DATASET_PATH)

print("Training examples:", len(dataset))
print("Dataset columns:", dataset.column_names)

assert "prompt" in dataset.column_names
assert "target" in dataset.column_names

print("First target:", dataset[0]["target"])


# --------------------------------------------------
# 5. Configure GRPO
# --------------------------------------------------

training_args = GRPOConfig(
    output_dir=OUTPUT_PATH,

    learning_rate=5e-7,

    per_device_train_batch_size=2,
    gradient_accumulation_steps=1,

    num_generations=2,
    max_completion_length=256,

    # Run five optimizer steps
    max_steps=5,

    beta=0.04,

    reward_weights=[
        0.10,
        0.05,
        0.65,
        0.20
    ],

    temperature=0.7,

    optim="adamw_torch",

    use_cpu=True,
    fp16=False,
    bf16=False,

    gradient_checkpointing=True,

    logging_strategy="steps",
    logging_steps=1,

    log_completions=True,
    num_completions_to_print=2,

    save_strategy="no",
    report_to="none",
    seed=42
)


# --------------------------------------------------
# 6. Create GRPO trainer
# --------------------------------------------------

print("\nCreating GRPO trainer...")

trainer = GRPOTrainer(
    model=model,

    reward_funcs=[
        valid_json_reward,
        no_repetition_reward,
        fields_correct_reward,
        exact_schema_reward_batch
    ],

    args=training_args,

    train_dataset=dataset,

    processing_class=tokenizer
)


# --------------------------------------------------
# 7. Start training
# --------------------------------------------------

print("\nStarting five-step GRPO training...")

train_result = trainer.train()

print("\nGRPO TRAINING COMPLETE")

print("\nConfigured max steps:", trainer.args.max_steps)
print("Actual completed steps:", trainer.state.global_step)

print("\nTraining metrics:")
print(train_result.metrics)


# --------------------------------------------------
# 8. Extract mean reward history
# --------------------------------------------------

reward_history = []

for log in trainer.state.log_history:

    if "reward" in log:

        reward_history.append({
            "step": log.get("step"),
            "mean_reward": log["reward"]
        })


# Save reward history
with open(
    REWARD_OUTPUT,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        reward_history,
        file,
        indent=4
    )


print("\nMEAN REWARD HISTORY")

for item in reward_history:
    print(item)

print("\nReward history saved at:", REWARD_OUTPUT)


# --------------------------------------------------
# 9. Save trained GRPO adapter
# --------------------------------------------------

trainer.save_model(OUTPUT_PATH)
tokenizer.save_pretrained(OUTPUT_PATH)

print("\nGRPO model saved at:", OUTPUT_PATH)

print("\nFIVE-STEP GRPO EXPERIMENT COMPLETE")
