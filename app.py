import streamlit as st
import pandas as pd
import torch

from pathlib import Path
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from peft import PeftModel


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


# ---------------- Page Configuration ----------------

st.set_page_config(
    page_title="Climate Stance Detection",
    page_icon="🌍",
    layout="wide",
)

st.title("🌍 Climate Stance Detection")
st.caption(
    "Hindi and Bengali stance classification using MuRIL + LoRA"
)


# ---------------- Model Loading ----------------

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    dtype = torch.float16 if DEVICE.type == "cuda" else torch.float32

    base_model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=3,
        id2label=ID2LABEL,
        label2id={v: k for k, v in ID2LABEL.items()},
        dtype=dtype,
    )

    model = PeftModel.from_pretrained(
        base_model,
        str(ADAPTER_DIR),
    )

    model.to(DEVICE)
    model.eval()

    return tokenizer, model


def predict_texts(texts, tokenizer, model, batch_size=4):
    predictions = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]

        encoded = tokenizer(
            batch,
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
            probabilities = torch.softmax(outputs.logits, dim=-1)

        for probs in probabilities.cpu().tolist():
            predicted_id = max(range(len(probs)), key=probs.__getitem__)

            predictions.append({
                "label": ID2LABEL[predicted_id],
                "confidence": probs[predicted_id],
                "probabilities": probs,
            })

    return predictions


# ---------------- Sidebar ----------------

st.sidebar.header("Model Information")
st.sidebar.write("**Base model:** MuRIL")
st.sidebar.write("**Fine-tuning:** LoRA")
st.sidebar.write("**Languages:** Hindi and Bengali")
st.sidebar.write("**Classes:** Against, Favour, None")
st.sidebar.write("**Device:**", str(DEVICE).upper())

st.sidebar.divider()
st.sidebar.caption("Research project — Climate Stance Detection")


# ---------------- Main Application ----------------

if not ADAPTER_DIR.exists():
    st.error(f"Model adapter not found: {ADAPTER_DIR}")
    st.stop()

with st.spinner("Loading MuRIL model..."):
    try:
        tokenizer, model = load_model()
    except Exception as error:
        st.error(f"Could not load model: {error}")
        st.stop()

st.success("Model loaded successfully.")

single_tab, batch_tab = st.tabs([
    "Single Prediction",
    "Batch Prediction",
])


# ---------------- Single Prediction ----------------

with single_tab:
    st.subheader("Classify an individual comment")

    text = st.text_area(
        "Enter a Hindi or Bengali comment",
        placeholder="यहाँ अपनी टिप्पणी लिखें...",
        height=130,
    )

    if st.button("Predict Stance", type="primary"):
        if not text.strip():
            st.warning("Please enter a comment first.")
        else:
            with st.spinner("Analyzing comment..."):
                result = predict_texts([text], tokenizer, model)[0]

            st.divider()
            st.subheader("Prediction")

            label = result["label"]
            confidence = result["confidence"]

            st.metric("Predicted stance", label)
            st.progress(confidence)
            st.write(f"Confidence: **{confidence:.2%}**")

            st.write("Class probabilities")

            probability_df = pd.DataFrame({
                "Label": ["Against", "Favour", "None"],
                "Probability": result["probabilities"],
            })

            st.bar_chart(
                probability_df.set_index("Label")
            )


# ---------------- Batch Prediction ----------------

with batch_tab:
    st.subheader("Classify multiple comments")

    st.write(
        "Upload a CSV containing exactly the required columns "
        "`Id` and `text`."
    )

    uploaded_file = st.file_uploader(
        "Upload input CSV",
        type=["csv"],
    )

    if uploaded_file is not None:
        try:
            input_df = pd.read_csv(
                uploaded_file,
                keep_default_na=False,
                dtype={"Id": "string"},
            )

            if not {"Id", "text"}.issubset(input_df.columns):
                st.error("CSV must contain Id and text columns.")
            elif len(input_df) == 0:
                st.warning("The uploaded CSV is empty.")
            else:
                st.write(f"Records uploaded: **{len(input_df)}**")
                st.dataframe(input_df.head(10), use_container_width=True)

                if st.button("Run Batch Prediction", type="primary"):
                    texts = input_df["text"].astype(str).tolist()

                    with st.spinner("Classifying comments..."):
                        results = predict_texts(
                            texts,
                            tokenizer,
                            model,
                        )

                    output_df = pd.DataFrame({
                        "Id": input_df["Id"],
                        "label": [result["label"] for result in results],
                    })

                    st.session_state["batch_output"] = output_df
                    st.session_state["batch_results"] = results

                if "batch_output" in st.session_state:
                    output_df = st.session_state["batch_output"]

                    st.divider()
                    st.subheader("Prediction Results")

                    st.dataframe(
                        output_df,
                        use_container_width=True,
                    )

                    st.subheader("Label Distribution")

                    distribution = (
                        output_df["label"]
                        .value_counts()
                        .reindex(["Against", "Favour", "None"], fill_value=0)
                    )

                    st.bar_chart(distribution)

                    csv_data = output_df.to_csv(index=False).encode("utf-8")

                    st.download_button(
                        "Download Predictions CSV",
                        data=csv_data,
                        file_name="output_predictions.csv",
                        mime="text/csv",
                        type="primary",
                    )

        except Exception as error:
            st.error(f"Could not process CSV: {error}")


st.divider()
st.caption(
    "Powered by MuRIL fine-tuned with LoRA | "
    "Climate Stance Detection Research Project"
)
