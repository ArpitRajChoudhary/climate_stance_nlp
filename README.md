# Climate Stance Detection for Hindi and Bengali

An AI-based NLP application that classifies Hindi and Bengali comments about climate change and global warming into three stance categories using **MuRIL fine-tuned with LoRA**.

The project provides a Streamlit web interface for individual and batch predictions, along with a command-line inference script for CSV evaluation files.

## 1. Project Overview

**Target claim:**

"Climate change and global warming is a serious concern."

The model classifies comments into three categories:

| Label | Meaning |
|---|---|
| Favour | Supports or agrees with the target claim |
| Against | Opposes or disagrees with the target claim |
| None | No clear stance, neutral, or irrelevant comment |

**Supported languages:** Hindi and Bengali.

## 2. Model and Technology

| Component | Technology |
|---|---|
| Base language model | Google MuRIL (`google/muril-base-cased`) |
| Fine-tuning | LoRA |
| Deep learning framework | PyTorch |
| NLP framework | Hugging Face Transformers |
| Parameter-efficient fine-tuning | PEFT |
| Web application | Streamlit |
| Data processing | Pandas |
| Hardware used for training | NVIDIA GPU |

### LoRA configuration

- Rank: 8
- Alpha: 16
- Dropout: 0.05
- Target modules: query, key, value, dense
- Maximum sequence length: 128
- Training epochs: 5
- Learning rate: 0.0002

## 3. Evaluation Results

The current V2 model achieved the following results on the project's stratified test split:

| Metric | Score |
|---|---:|
| Accuracy | 97.63% |
| Macro Precision | 97.70% |
| Macro Recall | 97.64% |
| Macro F1-score | 97.67% |

### Per-language Macro F1

| Language | Macro F1 |
|---|---:|
| Hindi | 96.996% |
| Bengali | 98.224% |

### Confusion Matrix

Rows represent actual labels and columns represent predicted labels.

| Actual / Predicted | Against | Favour | None |
|---|---:|---:|---:|
| Against | 67 | 1 | 0 |
| Favour | 1 | 73 | 1 |
| None | 0 | 2 | 66 |

**Evaluation note:** These scores are from the current stratified test split. They should not be interpreted as guaranteed performance on unseen real-world YouTube comments.

## 4. Features

- Individual Hindi and Bengali comment classification.
- Batch CSV prediction.
- Confidence score and class probability visualization.
- Downloadable prediction results.
- GPU inference when CUDA is available.
- Command-line prediction script for assignment evaluation files.

## 5. Project Structure

```text
climate-stance-nlp/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── scripts/
│   ├── predict.py
│   ├── train_muril_lora_v2.py
│   ├── evaluate_muril.py
│   └── prepare_muril_dataset.py
│
├── models/
│   └── muril_lora_v2/
│       └── final/
│           ├── adapter_config.json
│           ├── adapter_model.safetensors
│           ├── tokenizer.json
│           └── tokenizer_config.json
│
└── reports/
    └── muril_lora_v2/
        ├── test_metrics.json
        ├── classification_report.txt
        ├── confusion_matrix.csv
        └── language_metrics.json
