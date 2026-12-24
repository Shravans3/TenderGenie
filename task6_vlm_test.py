import torch
from transformers import AutoProcessor, AutoModelForMultimodalLM

MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"

print("Loading processor...")

processor = AutoProcessor.from_pretrained(MODEL_ID)

print("Loading model...")

model = AutoModelForMultimodalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float32,
    attn_implementation="eager"
)

model.eval()

print("Model loaded successfully!")
print("Device: CPU")
print("Model:", MODEL_ID)