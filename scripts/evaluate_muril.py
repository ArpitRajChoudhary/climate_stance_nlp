import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
)

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
)

from peft import PeftModel


# ---------------- Configuration ----------------

MODEL_NAME = "google/muril-base-cased"

DATA_PATH = Path("data/muril/combined_stance_dataset.csv")

MODEL_DIR = Path("models/muril_lora_v2/final")

REPORT_DIR = Path("reports/muril_lora_v2")

MAX_LENGTH = 128
BATCH_SIZE = 1
SEED = 42

LABELS = ["Against", "Favour", "None"]

LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 55)
print("MuRIL Evaluation - Hindi and Bengali")
print("=" * 55)
print("Device:", device)


# ---------------- Load and split dataset ----------------

print("\nLoading Hindi-Bengali test dataset...")

df = pd.read_csv(DATA_PATH, keep_default_na=False)

df = df[["text", "label", "language", "source"]].copy()

# Keep only Hindi and Bengali
df = df[df["language"].isin(["Hindi", "Bengali"])].copy()

df["text"] = df["text"].astype(str).str.strip()
df["label"] = df["label"].astype(str).str.strip()

df = df[df["text"] != ""].copy()

df["label_id"] = df["label"].map(LABEL2ID)

if df["label_id"].isna().any():
    raise ValueError("Unknown labels found in dataset.")

# Recreate exactly the same split used during training
train_df, temp_df = train_test_split(
    df,
    test_size=0.20,
    random_state=SEED,
    stratify=df["label_id"],
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=SEED,
    stratify=temp_df["label_id"],
)

test_df = test_df.reset_index(drop=True)

print("Test samples:", len(test_df))
print("\nTest language distribution:")
print(test_df["language"].value_counts())

print("\nTest label distribution:")
print(test_df["label"].value_counts())


# ---------------- Load tokenizer and model ----------------

print("\nLoading tokenizer and saved model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

base_model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(LABELS),
    label2id=LABEL2ID,
    id2label=ID2LABEL,
)

model = PeftModel.from_pretrained(
    base_model,
    MODEL_DIR,
)

model.to(device)
model.eval()


# ---------------- Test dataset ----------------

class TestDataset(Dataset):

    def __init__(self, dataframe):
        self.texts = dataframe["text"].tolist()

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        return tokenizer(
            self.texts[index],
            truncation=True,
            max_length=MAX_LENGTH,
        )


test_dataset = TestDataset(test_df)

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=data_collator,
)


# ---------------- Generate predictions ----------------

print("\nRunning predictions...")

all_logits = []

with torch.no_grad():

    for batch in test_loader:

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        if device.type == "cuda":

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
            ):
                outputs = model(**batch)

        else:
            outputs = model(**batch)

        all_logits.extend(
            outputs.logits.float().cpu().numpy()
        )


# Convert logits into probabilities
logits_array = np.array(all_logits)

probabilities = torch.softmax(
    torch.tensor(logits_array),
    dim=-1,
).numpy()

# Select the class with the highest probability
predictions = np.argmax(probabilities, axis=-1)

true_labels = test_df["label_id"].to_numpy()


# ---------------- Overall evaluation ----------------

metrics = {
    "accuracy": float(
        accuracy_score(true_labels, predictions)
    ),

    "macro_f1": float(
        f1_score(
            true_labels,
            predictions,
            average="macro",
            zero_division=0,
        )
    ),

    "macro_precision": float(
        precision_score(
            true_labels,
            predictions,
            average="macro",
            zero_division=0,
        )
    ),

    "macro_recall": float(
        recall_score(
            true_labels,
            predictions,
            average="macro",
            zero_division=0,
        )
    ),
}

print("\nTest metrics:")
print(json.dumps(metrics, indent=4))


# ---------------- Classification report ----------------

report = classification_report(
    true_labels,
    predictions,
    labels=list(range(len(LABELS))),
    target_names=LABELS,
    zero_division=0,
)

print("\nClassification report:")
print(report)


# ---------------- Confusion matrix ----------------

matrix = confusion_matrix(
    true_labels,
    predictions,
    labels=list(range(len(LABELS))),
)

print("\nConfusion matrix:")
print(matrix)


# ---------------- Save predictions and probabilities ----------------

test_output = test_df[
    ["text", "label", "language", "source"]
].copy()

test_output["predicted_label"] = [
    ID2LABEL[int(p)]
    for p in predictions
]

# Individual class probabilities
test_output["prob_against"] = probabilities[:, 0]
test_output["prob_favour"] = probabilities[:, 1]
test_output["prob_none"] = probabilities[:, 2]

# Highest predicted probability
test_output["confidence"] = probabilities.max(axis=1)

test_output.to_csv(
    REPORT_DIR / "test_predictions.csv",
    index=False,
)

with open(REPORT_DIR / "test_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

with open(REPORT_DIR / "classification_report.txt", "w") as f:
    f.write(report)

with open(REPORT_DIR / "confusion_matrix.txt", "w") as f:
    f.write(str(matrix))


# ---------------- Language-wise evaluation ----------------

language_results = {}

for language in ["Hindi", "Bengali"]:

    mask = test_df["language"].to_numpy() == language

    language_results[language] = {
        "samples": int(mask.sum()),

        "accuracy": float(
            accuracy_score(
                true_labels[mask],
                predictions[mask],
            )
        ),

        "macro_f1": float(
            f1_score(
                true_labels[mask],
                predictions[mask],
                average="macro",
                zero_division=0,
            )
        ),
    }

print("\nLanguage-wise results:")
print(json.dumps(language_results, indent=4))

with open(REPORT_DIR / "language_metrics.json", "w") as f:
    json.dump(language_results, f, indent=4)


# ---------------- Prediction distribution ----------------

print("\nActual vs predicted labels:")

print(
    pd.crosstab(
        test_df["label"],
        test_output["predicted_label"],
    )
)

print("\nAverage probabilities by actual class:")

print(
    test_output.groupby("label")[
        ["prob_against", "prob_favour", "prob_none"]
    ].mean().round(4)
)


# ---------------- Inspect Against predictions ----------------

print("\nAgainst examples and their probabilities:")

against_examples = test_output[
    test_output["label"] == "Against"
][
    [
        "language",
        "text",
        "predicted_label",
        "prob_against",
        "prob_favour",
        "prob_none",
    ]
]

print(against_examples.head(15).to_string(index=False))


print("\nAll reports saved to:", REPORT_DIR)
print("Evaluation completed successfully.")
