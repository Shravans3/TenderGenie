# Python script exported from Task_7.ipynb
# Markdown cells have been omitted; code cells are preserved in order.

from pathlib import Path

import pandas as pd
import torch

TASK_DIR = Path(__file__).resolve().parent
PDF_DIR = TASK_DIR / "raw data"


def show(value):
    if isinstance(value, pd.DataFrame):
        print(value.to_string(index=False))
    else:
        print(value.to_string())

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("Running on CPU")

df = pd.read_csv(TASK_DIR / "question.csv")

print("Total questions:", len(df))
print("\nColumns:")
print(df.columns.tolist())

print("\nFirst five questions:")
show(df.head())


import os
import re
import fitz
import pandas as pd

def clean_text(text):
    text = re.sub(r"\s+", " ", str(text))
    return text.strip()

def make_chunks(pdf_path, chunk_size=200, overlap=40):

    doc = fitz.open(pdf_path)

    full_text = ""

    for page in doc:
        full_text += page.get_text() + " "

    doc.close()

    words = clean_text(full_text).split()

    chunks = []

    step = chunk_size - overlap

    for start in range(0, len(words), step):

        chunk_words = words[start:start + chunk_size]

        if not chunk_words:
            break

        chunks.append(" ".join(chunk_words))

        if start + chunk_size >= len(words):
            break

    return chunks


# Find all tender PDFs
pdf_paths = sorted(
    str(path)
    for path in PDF_DIR.rglob("*")
    if path.is_file() and path.suffix.lower() == ".pdf"
)

print("Total PDFs found:", len(pdf_paths))

# Create chunk records
all_chunks = []

for pdf_path in pdf_paths:

    tender_name = os.path.basename(pdf_path)

    chunks = make_chunks(pdf_path)

    for chunk_id, chunk_text in enumerate(chunks):

        all_chunks.append({
            "tender": tender_name,
            "chunk_id": chunk_id,
            "text": chunk_text
        })

chunks_df = pd.DataFrame(all_chunks)

print("\nTotal chunks:", len(chunks_df))
print("\nChunks per tender:")

print(chunks_df.groupby("tender").size())

show(chunks_df.head(3))


chunks_df.to_csv("tender_chunks.csv", index=False)

print("Chunks saved successfully!")


import importlib
import numpy as np

try:
    sentence_transformers = importlib.import_module("sentence_transformers")
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "Missing dependency 'sentence-transformers'. Install it with: "
        "python -m pip install sentence-transformers"
    ) from exc

SentenceTransformer = sentence_transformers.SentenceTransformer
CrossEncoder = sentence_transformers.CrossEncoder
InputExample = sentence_transformers.InputExample

embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")

# Generate embeddings for all 257 chunks
chunk_texts = chunks_df["text"].tolist()

chunk_embeddings = embedder.encode(
    chunk_texts,
    normalize_embeddings=True,
    show_progress_bar=True
)

print("Embedding shape:", chunk_embeddings.shape)


def normalize_name(name):
    return str(name).strip().lower()

chunks_df["tender_key"] = chunks_df["tender"].apply(normalize_name)
df["tender_key"] = df["tender"].apply(normalize_name)

candidate_rows = []

for qid, row in df.iterrows():

    question = str(row["question"]).strip()
    tender = row["tender_key"]

    matching_indices = chunks_df.index[
        chunks_df["tender_key"] == tender
    ].tolist()

    if not matching_indices:
        print("Tender not found:", row["tender"])
        continue

    question_embedding = embedder.encode(
        question,
        normalize_embeddings=True
    )

    scores = chunk_embeddings[matching_indices] @ question_embedding

    ranked = np.argsort(scores)[::-1][:5]

    for rank, position in enumerate(ranked, start=1):

        idx = matching_indices[position]

        candidate_rows.append({
            "question_id": qid,
            "tender": row["tender"],
            "question": question,
            "answer": row["answer"],
            "chunk_id": chunks_df.loc[idx, "chunk_id"],
            "chunk_text": chunks_df.loc[idx, "text"],
            "similarity": float(scores[position]),
            "rank": rank
        })

candidates_df = pd.DataFrame(candidate_rows)

print("Candidate rows:", len(candidates_df))

show(candidates_df.head(10))

import re

def normalize_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


positive_records = []
unmatched_questions = []

for qid, row in df.iterrows():

    tender = row["tender_key"]
    answer = normalize_text(row["answer"])

    tender_chunks = chunks_df[
        chunks_df["tender_key"] == tender
    ]

    matches = []

    if answer:
        for _, chunk in tender_chunks.iterrows():

            chunk_text = normalize_text(chunk["text"])

            if answer in chunk_text:
                matches.append(chunk)

    if matches:

        for chunk in matches:
            positive_records.append({
                "question_id": qid,
                "tender": row["tender"],
                "chunk_id": chunk["chunk_id"],
                "text": chunk["text"],
                "label": 1,
                "verification": "Exact answer match - review"
            })

    else:
        unmatched_questions.append(qid)


positive_df = pd.DataFrame(positive_records)

print("Questions with exact answer matches:",
      positive_df["question_id"].nunique())

print("Unmatched questions:",
      len(unmatched_questions))

print("\nFirst positive records:")
show(positive_df.head(10))

import re
import pandas as pd

def normalize_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


positive_records = []
unmatched_questions = []

for qid, row in df.iterrows():

    tender = row["tender_key"]
    answer = normalize_text(row["answer"])

    tender_chunks = chunks_df[
        chunks_df["tender_key"] == tender
    ]

    matches = []

    for _, chunk in tender_chunks.iterrows():

        chunk_text = normalize_text(chunk["text"])

        if answer and answer in chunk_text:
            matches.append(chunk)

    if matches:
        for chunk in matches:
            positive_records.append({
                "question_id": qid,
                "tender": row["tender"],
                "chunk_id": chunk["chunk_id"],
                "question": row["question"],
                "answer": row["answer"],
                "chunk_text": chunk["text"]
            })

    else:
        unmatched_questions.append(qid)


positive_df = pd.DataFrame(positive_records)

print("Questions with exact answer matches:",
      positive_df["question_id"].nunique())

print("Unmatched questions:",
      len(unmatched_questions))

show(positive_df.head(10))

# Count unique questions with positive matches
matched_questions = positive_df["question_id"].nunique()

total_questions = len(df)

unmatched_count = len(unmatched_questions)

multiple_positive = (
    positive_df.groupby("question_id")
    .size()
)

print("Total questions:", total_questions)
print("Questions with positive matches:", matched_questions)
print("Questions without positive matches:", unmatched_count)
print("Questions with multiple positive chunks:",
      (multiple_positive > 1).sum())

print("\nUnmatched question IDs:")
print(unmatched_questions)

print("\nPositive chunks per question:")
show(multiple_positive.value_counts().sort_index())

import numpy as np
import pandas as pd

hard_negatives = []

for qid, row in df.iterrows():

    question = str(row["question"])

    # Retrieve all chunk similarities for this question
    question_embedding = embedder.encode(
        question,
        normalize_embeddings=True
    )

    similarities = np.dot(
        chunk_embeddings,
        question_embedding
    )

    # Exclude confirmed positive chunks for this question
    positive_ids = set(
        positive_df[
            positive_df["question_id"] == qid
        ]["chunk_id"].tolist()
    )

    positive_tenders = set(
        positive_df[
            positive_df["question_id"] == qid
        ]["tender"].tolist()
    )

    positive_pairs = set(
        zip(positive_tenders, positive_ids)
    )

    ranked_indices = np.argsort(similarities)[::-1]

    count = 0

    for idx in ranked_indices:

        chunk = chunks_df.iloc[idx]

        chunk_identity = (
            chunk["tender"],
            chunk["chunk_id"]
        )

        if chunk_identity in positive_pairs:
            continue

        hard_negatives.append({
            "question_id": qid,
            "question": question,
            "tender": row["tender"],
            "negative_tender": chunk["tender"],
            "negative_chunk_id": chunk["chunk_id"],
            "negative_text": chunk["text"],
            "similarity": float(similarities[idx]),
            "label": 0
        })

        count += 1

        if count == 20:
            break

hard_negatives_df = pd.DataFrame(hard_negatives)

print("Total hard negatives:", len(hard_negatives_df))
print("Questions covered:", hard_negatives_df["question_id"].nunique())
print("Negatives per question:")
print(hard_negatives_df.groupby("question_id").size().value_counts().sort_index())

# Get the 10 unique tenders
tenders = sorted(chunks_df["tender"].unique())

# Reproducibly split 7 tenders for training and 3 for testing.
# This mirrors a shuffled 42-seed split without requiring scikit-learn.
split_rng = np.random.RandomState(42)
permuted_indices = split_rng.permutation(len(tenders))
test_indices = permuted_indices[:3]
train_indices = permuted_indices[3:]
train_tenders = [tenders[index] for index in train_indices]
test_tenders = [tenders[index] for index in test_indices]

print("Training tenders:", sorted(train_tenders))
print("Testing tenders:", sorted(test_tenders))

print("\nTraining tender count:", len(train_tenders))
print("Testing tender count:", len(test_tenders))

# Identify questions belonging to training and testing tenders
train_question_ids = df[
    df["tender"].isin(train_tenders)
].index

test_question_ids = df[
    df["tender"].isin(test_tenders)
].index

# Split questions
train_questions = df.loc[train_question_ids].copy()
test_questions = df.loc[test_question_ids].copy()

# Keep hard negatives only from their respective tender split
train_negatives = hard_negatives_df[
    hard_negatives_df["question_id"].isin(train_question_ids) &
    hard_negatives_df["negative_tender"].isin(train_tenders)
].copy()

test_negatives = hard_negatives_df[
    hard_negatives_df["question_id"].isin(test_question_ids) &
    hard_negatives_df["negative_tender"].isin(test_tenders)
].copy()

print("Training questions:", len(train_questions))
print("Testing questions:", len(test_questions))

print("\nTraining hard negatives:", len(train_negatives))
print("Testing hard negatives:", len(test_negatives))

print("\nTraining tenders:", train_questions["tender"].nunique())
print("Testing tenders:", test_questions["tender"].nunique())

def mine_split_negatives(questions, allowed_tenders):

    negatives = []
    allowed_mask = chunks_df["tender"].isin(allowed_tenders).to_numpy()
    allowed_indices = np.where(allowed_mask)[0]

    for qid, row in questions.iterrows():

        question_embedding = embedder.encode(
            str(row["question"]),
            normalize_embeddings=True
        )

        similarities = np.dot(
            chunk_embeddings[allowed_indices],
            question_embedding
        )

        positive_rows = positive_df[
            positive_df["question_id"] == qid
        ]

        positive_pairs = set(
            zip(positive_rows["tender"], positive_rows["chunk_id"])
        )

        ranked = np.argsort(similarities)[::-1]

        count = 0

        for rank_idx in ranked:

            idx = allowed_indices[rank_idx]
            chunk = chunks_df.iloc[idx]

            identity = (chunk["tender"], chunk["chunk_id"])

            if identity in positive_pairs:
                continue

            negatives.append({
                "question_id": qid,
                "question": row["question"],
                "negative_tender": chunk["tender"],
                "negative_chunk_id": chunk["chunk_id"],
                "negative_text": chunk["text"],
                "similarity": float(similarities[rank_idx]),
                "label": 0
            })

            count += 1

            if count == 20:
                break

    return pd.DataFrame(negatives)


train_negatives = mine_split_negatives(
    train_questions, train_tenders
)

test_negatives = mine_split_negatives(
    test_questions, test_tenders
)

print("Training negatives:", len(train_negatives))
print("Testing negatives:", len(test_negatives))

print("Training questions covered:",
      train_negatives["question_id"].nunique())

print("Testing questions covered:",
      test_negatives["question_id"].nunique())

# Prepare positive examples for each split
train_positives = positive_df[
    positive_df["question_id"].isin(train_questions.index) &
    positive_df["tender"].isin(train_tenders)
].copy()

test_positives = positive_df[
    positive_df["question_id"].isin(test_questions.index) &
    positive_df["tender"].isin(test_tenders)
].copy()

# Convert positive examples into question-chunk pairs
train_positive_pairs = pd.DataFrame({
    "question": train_positives["question"],
    "chunk_text": train_positives["chunk_text"],
    "label": 1
})

test_positive_pairs = pd.DataFrame({
    "question": test_positives["question"],
    "chunk_text": test_positives["chunk_text"],
    "label": 1
})

# Convert negative examples into question-chunk pairs
train_negative_pairs = pd.DataFrame({
    "question": train_negatives["question"],
    "chunk_text": train_negatives["negative_text"],
    "label": 0
})

test_negative_pairs = pd.DataFrame({
    "question": test_negatives["question"],
    "chunk_text": test_negatives["negative_text"],
    "label": 0
})

# Combine positives and negatives
train_pairs = pd.concat(
    [train_positive_pairs, train_negative_pairs],
    ignore_index=True
).sample(frac=1, random_state=42).reset_index(drop=True)

test_pairs = pd.concat(
    [test_positive_pairs, test_negative_pairs],
    ignore_index=True
).sample(frac=1, random_state=42).reset_index(drop=True)

print("Training pairs:", len(train_pairs))
print("Testing pairs:", len(test_pairs))

print("\nTraining labels:")
print(train_pairs["label"].value_counts())

print("\nTesting labels:")
print(test_pairs["label"].value_counts())

print("\nSample training pairs:")
show(train_pairs.head(3))

CrossEncoder = sentence_transformers.CrossEncoder

# Load pretrained cross-encoder
cross_encoder = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
    num_labels=1
)

print("Pretrained cross-encoder loaded successfully!")

# Prepare positive evaluation candidates
eval_positives = test_positives[
    ["question_id", "question", "chunk_text"]
].copy()

eval_positives["label"] = 1

# Prepare negative evaluation candidates
eval_negatives = test_negatives[
    ["question_id", "question", "negative_text"]
].copy()

eval_negatives = eval_negatives.rename(
    columns={"negative_text": "chunk_text"}
)

eval_negatives["label"] = 0

# Combine both
eval_df = pd.concat(
    [eval_positives, eval_negatives],
    ignore_index=True
)

# Keep only questions with at least one verified positive
valid_qids = set(
    eval_df.loc[eval_df["label"] == 1, "question_id"]
)

eval_df = eval_df[
    eval_df["question_id"].isin(valid_qids)
].copy()

print("Evaluation questions:", len(valid_qids))
print("Evaluation candidate pairs:", len(eval_df))

# Score using pretrained cross-encoder
pairs = list(zip(eval_df["question"], eval_df["chunk_text"]))

eval_df["zero_shot_score"] = cross_encoder.predict(
    pairs,
    batch_size=16,
    show_progress_bar=True
)

print("\nZero-shot scoring completed!")
show(eval_df.head())


def ndcg_at_k(relevance, k=10):
    """Calculate NDCG for a binary relevance list already ranked by score."""
    relevance = np.asarray(relevance, dtype=float)

    if relevance.size == 0:
        return 0.0

    top_k = relevance[:k]
    discounts = np.log2(np.arange(2, top_k.size + 2))
    dcg = np.sum(top_k / discounts)

    ideal = np.sort(relevance)[::-1][:k]
    ideal_discounts = np.log2(np.arange(2, ideal.size + 2))
    idcg = np.sum(ideal / ideal_discounts)

    return float(dcg / idcg) if idcg > 0 else 0.0


def calculate_metrics(data, score_column):

    recalls = []
    mrrs = []
    ndcgs = []

    for qid, group in data.groupby("question_id"):

        group = group.sort_values(
            score_column, ascending=False
        )

        relevance = group["label"].to_numpy()

        # Recall@5
        recalls.append(
            1.0 if relevance[:5].sum() > 0 else 0.0
        )

        # MRR@10
        relevant_positions = np.where(relevance[:10] == 1)[0]

        if len(relevant_positions) > 0:
            mrrs.append(1 / (relevant_positions[0] + 1))
        else:
            mrrs.append(0.0)

        # NDCG@10
        ndcgs.append(
            ndcg_at_k(relevance, k=10)
        )

    return {
        "Recall@5": np.mean(recalls),
        "MRR@10": np.mean(mrrs),
        "NDCG@10": np.mean(ndcgs)
    }


zero_shot_metrics = calculate_metrics(
    eval_df, "zero_shot_score"
)

print("ZERO-SHOT PERFORMANCE")
for metric, value in zero_shot_metrics.items():
    print(f"{metric}: {value:.4f}")

InputExample = sentence_transformers.InputExample
from torch.utils.data import DataLoader

# Convert training pairs into InputExample objects
train_examples = [
    InputExample(
        texts=[row["question"], row["chunk_text"]],
        label=float(row["label"])
    )
    for _, row in train_pairs.iterrows()
]

# Create batches
train_dataloader = DataLoader(
    train_examples,
    shuffle=True,
    batch_size=16
)

print("Training examples:", len(train_examples))
print("Training batches:", len(train_dataloader))
print("Batch size: 16")

import torch
from torch.optim import AdamW
from tqdm.auto import tqdm

# Binary Cross-Entropy loss
criterion = torch.nn.BCEWithLogitsLoss()

# Optimizer
optimizer = AdamW(
    cross_encoder.model.parameters(),
    lr=2e-5
)

# Training settings
epochs = 3

print("Loss function:", criterion)
print("Learning rate: 2e-5")
print("Epochs:", epochs)
print("Device:", cross_encoder.device)
device = cross_encoder.device

for epoch in range(epochs):

    cross_encoder.model.train()
    total_loss = 0

    indices = np.random.permutation(len(train_pairs))

    progress = tqdm(
        range(0, len(indices), 16),
        desc=f"Epoch {epoch + 1}/{epochs}"
    )

    for start in progress:

        batch_indices = indices[start:start + 16]
        batch = train_pairs.iloc[batch_indices]

        batch_pairs = list(zip(
            batch["question"].tolist(),
            batch["chunk_text"].tolist()
        ))

        # Tokenize question-chunk pairs
        features = cross_encoder.tokenize(batch_pairs)

        # Move only tensors to GPU
        features = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in features.items()
        }

        labels = torch.tensor(
            batch["label"].to_numpy(),
            dtype=torch.float32,
            device=device
        )

        outputs = cross_encoder.model(**features)
        logits = outputs["logits"].squeeze(-1)

        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch {epoch + 1}: Average Loss = "
        f"{total_loss / len(progress):.4f}"
    )

print("Fine-tuning completed!")

# Save fine-tuned model
model_path = str(TASK_DIR / "fine_tuned_tender_cross_encoder")

cross_encoder.save(model_path)

print("Model saved successfully at:", model_path)

CrossEncoder = sentence_transformers.CrossEncoder

# Load the saved fine-tuned model
fine_tuned_model = CrossEncoder(
    model_path,
    num_labels=1
)

# Prepare evaluation pairs
eval_pairs = list(zip(
    eval_df["question"],
    eval_df["chunk_text"]
))

# Generate fine-tuned relevance scores
eval_df["fine_tuned_score"] = fine_tuned_model.predict(
    eval_pairs,
    batch_size=16,
    show_progress_bar=True
)

print("Fine-tuned evaluation completed!")

show(
    eval_df[
        ["question_id", "question", "label",
         "zero_shot_score", "fine_tuned_score"]
    ].head()
)

# Calculate fine-tuned metrics
fine_tuned_metrics = calculate_metrics(
    eval_df, "fine_tuned_score"
)

# Compare both models
comparison_df = pd.DataFrame({
    "Metric": ["Recall@5", "MRR@10", "NDCG@10"],
    "Zero-shot": [
        zero_shot_metrics["Recall@5"],
        zero_shot_metrics["MRR@10"],
        zero_shot_metrics["NDCG@10"]
    ],
    "Fine-tuned": [
        fine_tuned_metrics["Recall@5"],
        fine_tuned_metrics["MRR@10"],
        fine_tuned_metrics["NDCG@10"]
    ]
})

comparison_df["Improvement"] = (
    comparison_df["Fine-tuned"] -
    comparison_df["Zero-shot"]
)

print("ZERO-SHOT vs FINE-TUNED PERFORMANCE")
show(comparison_df.round(4))

question_results = []

for qid, group in eval_df.groupby("question_id"):

    result = {
        "question_id": qid,
        "question": group["question"].iloc[0]
    }

    for column, name in [
        ("zero_shot_score", "zero_shot"),
        ("fine_tuned_score", "fine_tuned")
    ]:

        ranked = group.sort_values(
            column, ascending=False
        )

        relevant_ranks = np.where(
            ranked["label"].to_numpy() == 1
        )[0]

        result[f"{name}_rank"] = (
            int(relevant_ranks[0] + 1)
            if len(relevant_ranks) else None
        )

    result["rank_improvement"] = (
        result["zero_shot_rank"] -
        result["fine_tuned_rank"]
    )

    question_results.append(result)

question_results_df = pd.DataFrame(question_results)

print("TWO IMPROVED QUESTIONS")
show(
    question_results_df[
        question_results_df["rank_improvement"] > 0
    ].sort_values("rank_improvement", ascending=False).head(2)
)

print("ONE WORSE QUESTION")
show(
    question_results_df[
        question_results_df["rank_improvement"] < 0
    ].sort_values("rank_improvement").head(1)
)

