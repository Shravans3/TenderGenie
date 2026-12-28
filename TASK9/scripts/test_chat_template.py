
from transformers import AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

prompt = """Extract the following four fields from the tender document.
Return valid JSON with exactly these keys:
tender_number, bid_end_date, emd_amount, organisation.

Tender document:
Bid Number: GEM/2026/B/8245993
Bid End Date/Time: 04-12-2026 13:00:00
EMD Amount: INR 49,500
Organisation Name: Office Of Dg (ace)
"""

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

print("\nCHAT-TEMPLATE PROMPT:\n")
print(formatted_prompt)

tokens = tokenizer(
    formatted_prompt,
    return_tensors="pt"
)

print("\nTOKEN COUNT:", tokens["input_ids"].shape[1])
