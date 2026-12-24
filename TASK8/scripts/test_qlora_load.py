
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model
from torch.optim import AdamW

# 1. Model name
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

# 2. Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# 3. Configure 4-bit NF4 quantization
quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float32,
    bnb_4bit_use_double_quant=True
)

# 4. Load the quantized model on CPU
print("Loading Qwen in 4-bit NF4 mode on CPU...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=quant_config,
    device_map={"": "cpu"}
)

print("Model loaded successfully!")
print("Device:", next(model.parameters()).device)
print("4-bit quantization:", model.is_loaded_in_4bit)

# 5. Configure LoRA adapters
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# 6. Attach LoRA adapters
model = get_peft_model(model, lora_config)

print("\nQLoRA adapter attached successfully!")
model.print_trainable_parameters()

# 7. Check trainable and frozen parameters
trainable = sum(p.requires_grad for p in model.parameters())
frozen = sum(not p.requires_grad for p in model.parameters())

print("Trainable parameter tensors:", trainable)
print("Frozen parameter tensors:", frozen)

# 8. Prepare two training examples
samples = [
    {
        "prompt": "What is the bid end date and time?",
        "completion": "The bid ends on 04-12-2026 at 13:00:00."
    },
    {
        "prompt": "What is the bid opening date and time?",
        "completion": "The bid opens on 05-12-2026 at 13:00:00."
    }
]

# 9. Set model to training mode
model.train()

# 10. Create optimizer for LoRA parameters only
optimizer = AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=1e-4
)

print("\nStarting tiny QLoRA training test...")

# 11. Train on two examples
for step, sample in enumerate(samples, start=1):

    text = (
        f"Question: {sample['prompt']}\n"
        f"Answer: {sample['completion']}"
    )

    inputs = tokenizer(
        text,
        return_tensors="pt"
    )

    inputs = {
        key: value.to("cpu")
        for key, value in inputs.items()
    }

    outputs = model(
        **inputs,
        labels=inputs["input_ids"]
    )

    loss = outputs.loss

    loss.backward()

    optimizer.step()
    optimizer.zero_grad()

    print(f"Step {step} | Training loss: {loss.item():.4f}")

print("\nTiny QLoRA training test completed!")
