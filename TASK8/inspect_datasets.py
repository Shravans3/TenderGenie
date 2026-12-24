
import json
import glob

questions = set()

files = glob.glob("dataset/train_T*.jsonl")

for file_path in files:
    with open(file_path, "r", encoding="utf-8-sig") as file:
        for line in file:
            if line.strip():
                item = json.loads(line)
                questions.add(item["prompt"])

print("Unique training questions:", len(questions))

for question in sorted(questions):
    print(question)
