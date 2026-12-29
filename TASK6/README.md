# Task 6: Zero-shot tender extraction

The runner accepts page-image and PDF directories, tender IDs, and a page
limit as command-line options. The page limit is not fixed in the script.
Before scoring, validate the question ground truth with
`python -m TASK5.validate_questions` from the repository root.

## Run the planned 40 tasks on a GPU

Use a Colab or Kaggle runtime with a CUDA GPU enabled. Keep its preinstalled
CUDA-enabled PyTorch; `requirements.txt` intentionally does not install or
replace `torch`.

```bash
python -m pip install -r TASK6/requirements.txt
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
python TASK6/zero_shot_final.py \
  --device cuda \
  --tender-ids T001 T002 T003 \
  --max-pages 20
```

The selected folders contain 21 pages; `--max-pages 20` selects the same first
20 pages as the original experiment, for 40 model tasks (Markdown and
question-answering per page). The script fails fast if CUDA is unavailable.
For scanned PDFs, install Tesseract in the runtime; automatic OCR is attempted
when a PDF page has no usable text layer. Use `--ocr-mode required` to fail
instead of continuing without OCR.

Each run is isolated under `TASK6/zero_shot_final/runs/<run-key>/`. The key
includes the resolved model revision, prompts, generation settings, device,
and hashes of the selected inputs. Successful tasks resume only when their
hashed input and output are still present. The old unversioned `metrics.csv`
is retained as legacy evidence and is not reused for new prompts.

Per-task metrics include elapsed time, CUDA peak allocated memory, and exact
field-level matches against the validated Task 5 question answers for that
page. Email and numeric values are checked against the PDF/OCR text. A run
summary reports timing averages only after all planned tasks succeed; rejected
or incomplete tasks keep it explicitly incomplete. Every generated response
is saved: validated responses go under `outputs/`, and responses that need
review go under `rejected/` with validation reasons recorded in `metrics.csv`.

Score the existing partial outputs without loading the model:

```bash
python TASK6/zero_shot_final.py --evaluate-legacy
```

This writes `legacy_field_accuracy.csv` alongside the original metrics.
