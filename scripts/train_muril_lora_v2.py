import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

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
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)

from torch.utils.data import Dataset
from peft import LoraConfig, TaskType, get_peft_model


# ---------------- Configuration ----------------

MODEL_NAME = "google/muril-base-cased"
DATA_PATH = Path("data/muril/combined_stance_dataset.csv")
OUTPUT_DIR = Path("models/muril_lora_v2")
REPORT_DIR = Path("reports/muril_lora_v2")

MAX_LENGTH = 128
EPOCHS = 5
BATCH_SIZE = 1
GRADIENT_ACCUMULATION = 4
LEARNING_RATE = 2e-4
SEED = 42

LABELS = ["Against", "Favour", "None"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}

OUTPUT_DIR = Path("models/muril_lora_v2")
REPORT_DIR = Path("reports/muril_lora_v2")

torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 55)
print("MuRIL Fine-tuning")
print("=" * 55)
print("Device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM:", round(
        torch.cuda.get_device_properties(0).total_memory / 1024**3, 2
    ), "GB")


# ---------------- Load and split data ----------------

df = pd.read_csv(DATA_PATH, keep_default_na=False)
df = df[["text", "label", "language", "source"]].copy()
df = df[df["language"].isin(["Hindi", "Bengali"])].copy()

df["text"] = df["text"].astype(str).str.strip()
df["label"] = df["label"].astype(str).str.strip()
df = df[df["text"] != ""].copy()

df["label_id"] = df["label"].map(LABEL2ID)

if df["label_id"].isna().any():
    raise ValueError("Unknown labels found in dataset.")

# 80% training, 10% validation, 10% testing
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

print("\nDataset split:")
print("Training:", len(train_df))
print("Validation:", len(val_df))
print("Testing:", len(test_df))


# ---------------- Tokenization ----------------

print("\nLoading tokenizer:", MODEL_NAME)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

class StanceDataset(Dataset):
    def __init__(self, dataframe):
        self.texts = dataframe["text"].tolist()
        self.labels = dataframe["label_id"].astype(int).tolist()

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        encoded = tokenizer(
            self.texts[index],
            truncation=True,
            max_length=MAX_LENGTH,
        )
        encoded["labels"] = self.labels[index]
        return encoded


train_dataset = StanceDataset(train_df)
val_dataset = StanceDataset(val_df)
test_dataset = StanceDataset(test_df)

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)


# ---------------- Load model ----------------

print("\nLoading MuRIL model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(LABELS),
    label2id=LABEL2ID,
    id2label=ID2LABEL,
)


model.config.use_cache = False

# LoRA parameter-efficient fine-tuning
lora_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["query", "key", "value", "dense"],
    modules_to_save=["classifier"],
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()



# ---------------- Evaluation metrics ----------------

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(
            labels, predictions, average="macro", zero_division=0
        ),
        "macro_precision": precision_score(
            labels, predictions, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(
            labels, predictions, average="macro", zero_division=0
        ),
    }


# ---------------- Training configuration ----------------

training_kwargs = {
    "output_dir": str(OUTPUT_DIR / "checkpoints"),
    "num_train_epochs": EPOCHS,
    "learning_rate": LEARNING_RATE,
    "per_device_train_batch_size": BATCH_SIZE,
    "per_device_eval_batch_size": 1,
    "gradient_accumulation_steps": GRADIENT_ACCUMULATION,
    "weight_decay": 0.01,
    "warmup_steps": 507,
    "fp16": device.type == "cuda",
    "gradient_checkpointing": True,
    "logging_steps": 50,
    "save_strategy": "epoch",
    "load_best_model_at_end": True,
    "metric_for_best_model": "macro_f1",
    "greater_is_better": True,
    "save_total_limit": 2,
    "report_to": "none",
    "seed": SEED,
    "dataloader_num_workers": 0,
    "dataloader_pin_memory": False,
    "optim": "adamw_torch",
}

# Support both older and newer Transformers versions
argument_parameters = inspect.signature(TrainingArguments.__init__).parameters

if "eval_strategy" in argument_parameters:
    training_kwargs["eval_strategy"] = "epoch"
else:
    training_kwargs["evaluation_strategy"] = "epoch"

training_args = TrainingArguments(**training_kwargs)

trainer_kwargs = {
    "model": model,
    "args": training_args,
    "train_dataset": train_dataset,
    "eval_dataset": val_dataset,
    "data_collator": data_collator,
    "compute_metrics": compute_metrics,
}

trainer_parameters = inspect.signature(Trainer.__init__).parameters

if "processing_class" in trainer_parameters:
    trainer_kwargs["processing_class"] = tokenizer
else:
    trainer_kwargs["tokenizer"] = tokenizer

trainer = Trainer(**trainer_kwargs)


# ---------------- Train ----------------

print("\nStarting training...")
print("This may take some time on the RTX 3050.")

trainer.train()


# ---------------- Save best model ----------------

FINAL_DIR = OUTPUT_DIR / "final"

trainer.save_model(str(FINAL_DIR))
tokenizer.save_pretrained(str(FINAL_DIR))

print("\nBest model saved to:", FINAL_DIR)


# ---------------- Final test evaluation ----------------

print("\nEvaluating on test set...")

test_results = trainer.predict(test_dataset)

predictions = np.argmax(test_results.predictions, axis=-1)
true_labels = test_df["label_id"].to_numpy()

metrics = {
    "accuracy": float(accuracy_score(true_labels, predictions)),
    "macro_f1": float(f1_score(
        true_labels, predictions, average="macro", zero_division=0
    )),
    "macro_precision": float(precision_score(
        true_labels, predictions, average="macro", zero_division=0
    )),
    "macro_recall": float(recall_score(
        true_labels, predictions, average="macro", zero_division=0
    )),
}

print("\nTest metrics:")
print(json.dumps(metrics, indent=4))

print("\nClassification report:")
print(classification_report(
    true_labels,
    predictions,
    labels=list(range(len(LABELS))),
    target_names=LABELS,
    zero_division=0,
))

print("\nConfusion matrix:")
print(confusion_matrix(
    true_labels,
    predictions,
    labels=list(range(len(LABELS))),
))

# Save test predictions
REPORT_DIR.mkdir(parents=True, exist_ok=True)
test_output = test_df[["text", "label", "language", "source"]].copy()
test_output["predicted_label"] = [ID2LABEL[int(p)] for p in predictions]

test_output.to_csv(
    REPORT_DIR / "test_predictions.csv",
    index=False,
)

with open(REPORT_DIR / "test_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

with open(REPORT_DIR / "classification_report.txt", "w") as f:
    f.write(classification_report(
        true_labels,
        predictions,
        labels=list(range(len(LABELS))),
        target_names=LABELS,
        zero_division=0,
    ))

np.savetxt(
    REPORT_DIR / "confusion_matrix.csv",
    confusion_matrix(
        true_labels, predictions, labels=list(range(len(LABELS)))
    ),
    delimiter=",",
    fmt="%d",
)

print("\nTraining and evaluation completed.")
print("Model:", FINAL_DIR)
print("Reports:", REPORT_DIR)
