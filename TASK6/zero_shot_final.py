import json
import csv
import time
import threading
import psutil
import torch

from pathlib import Path
from PIL import Image
from transformers import AutoProcessor, AutoModelForMultimodalLM


# ==================================================
# 1. CONFIGURATION
# ==================================================

MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"

BASE_DIR = Path(__file__).resolve().parent

IMAGE_DIR = (
    BASE_DIR.parent
    / "task5_tender_dataset"
    / "rendered_pages"
)

FINAL_DIR = BASE_DIR / "zero_shot_final"
OUTPUT_DIR = FINAL_DIR / "outputs"
JSON_FILE = FINAL_DIR / "all_outputs.json"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

METRICS_FILE = FINAL_DIR / "metrics.csv"
SUMMARY_FILE = FINAL_DIR / "summary.txt"

all_outputs = []

if JSON_FILE.exists():

    with open(JSON_FILE, "r", encoding="utf-8") as file:
        all_outputs = json.load(file)


def save_json():

    with open(JSON_FILE, "w", encoding="utf-8") as file:

        json.dump(
            all_outputs,
            file,
            indent=4,
            ensure_ascii=False
        )


def update_json_result(tender_id, page_name, task_name, generated_text):

    page_result = next(
        (
            item for item in all_outputs
            if item["tender_id"] == tender_id
            and item["page"] == page_name
        ),
        None
    )

    if page_result is None:
        page_result = {
            "tender_id": tender_id,
            "page": page_name,
            "markdown_generation": {
                "output": ""
            },
            "question_answering": {
                "question": QUESTION,
                "answer": ""
            }
        }

        all_outputs.append(page_result)

    if task_name == "markdown":
        page_result["markdown_generation"]["output"] = generated_text

    elif task_name == "question_answer":
        page_result["question_answering"]["question"] = QUESTION
        page_result["question_answering"]["answer"] = generated_text

    save_json()
# ==================================================
# 2. PROMPTS
# ==================================================

MARKDOWN_PROMPT = """
Read the tender document page in the image.

Convert all visible content into structured Markdown.

Instructions:
- Preserve the original wording and meaning.
- Preserve headings, paragraphs and bullet points.
- Convert visible tables into Markdown tables.
- Preserve exact amounts, dates, percentages and names.
- Keep table labels connected to their correct values.
- Do not invent or assume missing information.
- Do not repeat headings or information.
- Do not create empty headings.
- Mark genuinely unreadable text as [illegible].
- Maintain the original order of information.

Return only the Markdown content.
"""



QUESTION = """
Read this tender page and extract the important information visible on it.

Focus on:
- Bid details and conditions
- Delivery period and payment terms
- EMD and ePBG amounts, percentages and duration
- Eligibility and experience requirements
- Important dates and deadlines
- Required documents and certificates
- Other important instructions

Rules:
1. Give only actual details found on this page.
2. Write the field name followed by its exact value.
3. Preserve all amounts, dates, percentages and names accurately.
4. Do not guess, explain or add general information.
5. Do not repeat any information.
6. If a category is not present, leave it out.
7. If no relevant detail is visible, write: "No relevant details found."

Use short bullet points. Keep the answer factual and concise.
"""



# ==================================================
# 3. SELECT 20 PAGES
# ==================================================

image_paths = []

for tender_id in ["T001", "T002", "T003"]:

    tender_folder = IMAGE_DIR / tender_id

    pages = sorted(tender_folder.glob("*.png"))

    image_paths.extend(pages)

image_paths = image_paths[:20]

if len(image_paths) != 20:
    raise ValueError(
        f"Expected 20 pages, found {len(image_paths)}."
    )

print("Total pages selected:", len(image_paths))


# ==================================================
# 4. RAM MONITOR
# ==================================================

process = psutil.Process()

peak_ram = [process.memory_info().rss]

stop_monitor = threading.Event()


def monitor_ram():

    while not stop_monitor.is_set():

        current_ram = process.memory_info().rss

        peak_ram[0] = max(
            peak_ram[0],
            current_ram
        )

        stop_monitor.wait(0.1)


monitor = threading.Thread(target=monitor_ram)
monitor.start()


# ==================================================
# 5. LOAD MODEL
# ==================================================

try:

    print("\nLoading processor...")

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


    # ==================================================
    # 6. INFERENCE FUNCTION
    # ==================================================

    def run_vlm(image, prompt):

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt}
                ]
            }
        ]

        formatted_prompt = processor.apply_chat_template(
            messages,
            add_generation_prompt=True
        )

        start_time = time.perf_counter()

        inputs = processor(
            text=formatted_prompt,
            images=[image],
            return_tensors="pt"
        )

        with torch.inference_mode():

            outputs = model.generate(
                **inputs,
                max_new_tokens=350,
                do_sample=False
            )

        generated_tokens = outputs[
            0, inputs["input_ids"].shape[-1]:
        ]

        generated_text = processor.decode(
            generated_tokens,
            skip_special_tokens=True
        )

        elapsed = time.perf_counter() - start_time

        return generated_text, elapsed


    # ==================================================
    # 7. LOAD COMPLETED TASKS
    # ==================================================

    completed = set()

    if METRICS_FILE.exists():

        with open(
            METRICS_FILE,
            "r",
            newline="",
            encoding="utf-8"
        ) as file:

            reader = csv.DictReader(file)

            for row in reader:

                output_file = (
                    OUTPUT_DIR
                    / f"{row['tender_id']}_{row['page']}_{row['task']}.md"
                )

                if output_file.exists():

                    completed.add((
                        row["tender_id"],
                        row["page"],
                        row["task"]
                    ))

    print("Previously completed runs:", len(completed))

    # Rebuild/update JSON entries for tasks completed in earlier runs.
    # This avoids rerunning inference just to populate all_outputs.json.
    for tender_id, page_name, task_name in completed:

        output_file = (
            OUTPUT_DIR
            / f"{tender_id}_{page_name}_{task_name}.md"
        )

        with open(output_file, "r", encoding="utf-8") as file:
            saved_text = file.read()

        update_json_result(
            tender_id,
            page_name,
            task_name,
            saved_text
        )

    # ==================================================
    # 8. PROCESS 20 PAGES
    # ==================================================

    for index, image_path in enumerate(
        image_paths,
        start=1
    ):

        tender_id = image_path.parent.name
        page_name = image_path.stem

        print(
            f"\nPage {index}/20:",
            tender_id,
            page_name
        )

        with Image.open(image_path) as original_image:

            image = original_image.convert("RGB")

        tasks = [
            ("markdown", MARKDOWN_PROMPT),
            ("question_answer", QUESTION)
        ]

        for task_name, prompt in tasks:

            task_key = (
                tender_id,
                page_name,
                task_name
            )

            if task_key in completed:

                print(
                    f"Skipping completed task: {task_name}"
                )

                continue

            print(f"Running {task_name}...")

            generated_text, elapsed = run_vlm(
                image,
                prompt
            )

            output_file = (
                OUTPUT_DIR
                / f"{tender_id}_{page_name}_{task_name}.md"
            )

            # Save output immediately.
            with open(
                output_file,
                "w",
                encoding="utf-8"
            ) as file:

                file.write(generated_text)

            # Add the newly generated result to the consolidated JSON file.
            update_json_result(
                tender_id,
                page_name,
                task_name,
                generated_text
            )

            # Save timing immediately.
            file_exists = METRICS_FILE.exists()

            with open(
                METRICS_FILE,
                "a",
                newline="",
                encoding="utf-8"
            ) as file:

                writer = csv.DictWriter(
                    file,
                    fieldnames=[
                        "tender_id",
                        "page",
                        "task",
                        "seconds"
                    ]
                )

                if not file_exists:

                    writer.writeheader()

                writer.writerow({
                    "tender_id": tender_id,
                    "page": page_name,
                    "task": task_name,
                    "seconds": round(elapsed, 2)
                })

            completed.add(task_key)

            print(
                f"{task_name} completed in "
                f"{elapsed:.2f} seconds"
            )

        image.close()


    # ==================================================
    # 9. CALCULATE FINAL SUMMARY
    # ==================================================

    with open(
        METRICS_FILE,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        rows = list(csv.DictReader(file))

    markdown_times = [
        float(row["seconds"])
        for row in rows
        if row["task"] == "markdown"
    ]

    question_times = [
        float(row["seconds"])
        for row in rows
        if row["task"] == "question_answer"
    ]

    average_markdown = (
        sum(markdown_times) / len(markdown_times)
        if markdown_times else 0
    )

    average_question = (
        sum(question_times) / len(question_times)
        if question_times else 0
    )

    peak_ram_gb = peak_ram[0] / (1024 ** 3)

    summary = f"""
TASK 6 - ZERO-SHOT VLM EXPERIMENT

Model: {MODEL_ID}
Device: CPU
Pages selected: 20
Markdown runs completed: {len(markdown_times)}
Question-answering runs completed: {len(question_times)}

Average Markdown time:
{average_markdown:.2f} seconds/page

Average Question Answering time:
{average_question:.2f} seconds/page

Peak process RAM:
{peak_ram_gb:.2f} GB

Peak GPU memory:
N/A - CPU inference on Intel Iris system.

Metrics file: {METRICS_FILE}
"""

    with open(
        SUMMARY_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(summary)

    print(summary)

    if len(markdown_times) == 20 and len(question_times) == 20:

        print("TASK 6 EXPERIMENT COMPLETED!")

    else:

        print("Some inference runs are still incomplete.")


finally:

    stop_monitor.set()
    monitor.join()