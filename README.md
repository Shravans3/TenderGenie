# TenderGenie

This repository contains six task folders. Run commands from the repository
root unless the command says otherwise.

## Task 1: PDF inventory

```powershell
py -m pip install -r TASK1\requirements.txt
py TASK1\main.py
```

Reads PDFs from `TASK1\pdf\` and writes `TASK1\inventory.jsonl`.

## Tasks 2 and 3: FashionMNIST classifier and API

Train the classifier (or use the included checkpoint):

```powershell
py -m pip install -r TASK2\requirements.txt
py -m TASK2.train
```

Training data, checkpoint, and log stay under `TASK2\`. The model and image
preprocessing modules at the repository root are shared by training, the API,
and the container.

To run the API locally, set a private key and start Uvicorn:

```powershell
$env:API_KEY = "replace-with-a-private-key"
py -m uvicorn TASK3.main3:app --host 127.0.0.1 --port 8000
```

`GET /health` checks readiness. `POST /predict` requires `X-API-Key` and
accepts images up to 10 MiB and 20 megapixels. This classifier is trained for
FashionMNIST, not arbitrary image understanding; validate with representative
production negatives before relying on its rejection behavior.

## Task 4: Container deployment

The image uses CPU-only PyTorch, excludes datasets and checkpoints from its
build context, and has a health check. Compose mounts the trained checkpoint
read-only and restarts the service unless stopped.

```powershell
$env:API_KEY = "replace-with-a-private-key"
docker compose -f TASK4\docker-compose.yml up --build -d
docker compose -f TASK4\docker-compose.yml ps
```

## Task 5: Tender dataset and validation

PDFs, labels, questions, rendered pages, and pipeline scripts are organized
under `TASK5\`.

```powershell
py -m pip install -r TASK5\requirements.txt
py -m TASK5.validate_questions
py -m TASK5.validate_labels
py -m TASK5.task5_to_jsonl
py -m TASK5.task5_render_pages
py -m unittest -v TASK5.test_task5
```

T010 has pages without a usable text layer and requires OCR for text-based
evidence verification. The label dataset currently has examples for only two
of its eight classes.

## Task 6: Zero-shot tender extraction

The runner reads source PDFs and rendered pages from `TASK5\`, and stores its
outputs under `TASK6\zero_shot_final\`. Install `TASK6\requirements.txt` in a
CUDA-enabled Colab or Kaggle runtime, retaining that runtime's CUDA-enabled
PyTorch. Follow [the Task 6 run guide](./TASK6/README.md) to run the planned
40 tasks and inspect metrics.

## Layout

```text
TASK1/  PDF inventory
TASK2/  classifier training, data, checkpoint, and log
TASK3/  prediction API
TASK4/  Docker deployment
TASK5/  tender PDFs, labels, questions, rendered pages, and data pipeline
TASK6/  zero-shot extraction, tests, metrics, and run guide
```
