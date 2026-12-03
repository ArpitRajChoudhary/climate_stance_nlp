import argparse
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from peft import PeftModel
from tqdm.auto import tqdm


# ---------------- Configuration ----------------

BASE_MODEL = "google/muril-base-cased"
ADAPTER_DIR = Path("models/muril_lora_v2/final")

MAX_LENGTH = 128

ID2LABEL = {
    0: "Against",
    1: "Favour",
    2: "None",
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model():
    print(f"Using device: {DEVICE}")
    print("Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    print("Loading MuRIL base model...")

    model_dtype = (
        torch.float16 if DEVICE.type == "cuda"
        else torch.float32
    )

    base_model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=3,
        id2label=ID2LABEL,
        label2id={v: k for k, v in ID2LABEL.items()},
        torch_dtype=model_dtype,
    )

    print("Loading trained LoRA adapter...")

    model = PeftModel.from_pretrained(
        base_model,
        str(ADAPTER_DIR),
    )

    model.to(DEVICE)
    model.eval()

    print("Model loaded successfully.")

    return tokenizer, model


def predict(input_path, output_path, batch_size):
    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if not ADAPTER_DIR.exists():
        raise FileNotFoundError(f"Model adapter not found: {ADAPTER_DIR}")

    # Keep IDs as strings to preserve their original representation.
    df = pd.read_csv(
        input_path,
        keep_default_na=False,
        dtype={"Id": "string"},
    )

    required_columns = {"Id", "text"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"Input CSV must contain columns: {required_columns}"
        )

    if len(df) == 0:
        raise ValueError("Input CSV contains no records.")

    texts = df["text"].astype(str).tolist()

    tokenizer, model = load_model()

    predictions = []

    print(f"\nPredicting {len(texts)} comments...")

    for start in tqdm(range(0, len(texts), batch_size)):
        batch_texts = texts[start:start + batch_size]

        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )

        encoded = {
            key: value.to(DEVICE)
            for key, value in encoded.items()
        }

        with torch.inference_mode():
            outputs = model(**encoded)
            batch_predictions = torch.argmax(
                outputs.logits,
                dim=-1,
            )

        predictions.extend(batch_predictions.cpu().tolist())

    predicted_labels = [
        ID2LABEL[int(prediction)]
        for prediction in predictions
    ]

    # Preserve original IDs and their order.
    output_df = pd.DataFrame({
        "Id": df["Id"],
        "label": predicted_labels,
    })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(output_path, index=False)

    print("\nPrediction completed.")
    print(f"Input records: {len(df)}")
    print(f"Output records: {len(output_df)}")
    print(f"\nLabel distribution:\n{output_df['label'].value_counts()}")
    print(f"\nSaved predictions to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Predict Hindi/Bengali climate stance using MuRIL LoRA V2."
    )

    parser.add_argument(
        "--input",
        default="input.csv",
        help="Path to input CSV (default: input.csv)",
    )

    parser.add_argument(
        "--group-id",
        required=True,
        help="Your assignment group ID",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Inference batch size (default: 4)",
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    output_file = f"output_{args.group_id}.csv"

    predict(
        input_path=args.input,
        output_path=output_file,
        batch_size=args.batch_size,
    )
