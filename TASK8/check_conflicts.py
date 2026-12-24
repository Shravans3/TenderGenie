
import json
from collections import defaultdict

files = [
    "dataset/train_all.jsonl",
    "dataset/validation_all.jsonl"
]

for file_path in files:
    answers = defaultdict(set)

    with open(file_path, "r", encoding="utf-8-sig") as file:
        for line in file:
            item = json.loads(line)
            question = item["prompt"]
            answer = item["completion"]
            answers[question].add(answer)

    conflicts = {
        question: values
        for question, values in answers.items()
        if len(values) > 1
    }

    print("\nFILE:", file_path)
    print("Unique questions:", len(answers))
    print("Questions with conflicting answers:", len(conflicts))

    for question, values in list(conflicts.items())[:5]:
        print("\nQUESTION:", question)
        for answer in values:
            print("ANSWER:", answer)
