from pathlib import Path
import pandas as pd

PROCESSED = Path("data/processed")
OUTPUT = Path("data/muril/combined_stance_dataset.csv")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

frames = []

# Generated datasets
language_files = {
    "muril_bengali_stance.csv": "Bengali",
    "muril_banglish_stance.csv": "Banglish",
    "muril_hindi_stance.csv": "Hindi",
    "muril_hinglish_stance.csv": "Hinglish",
}

for filename, language in language_files.items():
    path = PROCESSED / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset: {path}")

    df = pd.read_csv(path, keep_default_na=False)
    df = df.rename(columns={"text": "text", "label": "label"})
    df["language"] = language
    df["source"] = "Generated"
    frames.append(df[["text", "label", "language", "source"]])

# Original YouTube comments
original_path = Path("data/final/climate_stance_dataset.csv")
original = pd.read_csv(original_path, keep_default_na=False)

original = original[original["relevance"].str.strip().str.lower() == "relevant"].copy()

original = original.rename(columns={
    "comment_text": "text",
    "stance": "label"
})

original["source"] = "Original YouTube"
frames.append(original[["text", "label", "language", "source"]])

# Combine
combined = pd.concat(frames, ignore_index=True)

# Basic cleaning
combined["text"] = combined["text"].astype(str).str.strip()
combined["label"] = combined["label"].astype(str).str.strip()
combined = combined[combined["text"] != ""].copy()

# Validate labels
valid_labels = {"Favour", "Against", "None"}
invalid = set(combined["label"].unique()) - valid_labels

if invalid:
    raise ValueError(f"Unexpected labels found: {invalid}")

# Report duplicates without silently removing them
normalized = combined["text"].str.replace(r"\s+", " ", regex=True).str.strip().str.casefold()
duplicate_count = int(normalized.duplicated().sum())

combined.to_csv(OUTPUT, index=False)

print("\nDataset preparation complete")
print("-" * 45)
print("Total rows:", len(combined))
print("Columns:", combined.columns.tolist())
print("\nLabel distribution:")
print(combined["label"].value_counts().to_string())
print("\nLanguage distribution:")
print(combined["language"].value_counts().to_string())
print("\nSource distribution:")
print(combined["source"].value_counts().to_string())
print("\nRepeated normalized texts:", duplicate_count)
print("\nSaved to:", OUTPUT)
