import streamlit as st
import pickle
import nltk
import numpy as np
from nltk.tokenize import sent_tokenize

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch


# ---------------- PAGE CONFIG ---------------- #
st.set_page_config(page_title="AI Text Detector", layout="wide")

st.title("AI Generated Text Detector")
st.write("Uses SVM + XGBoost + 2 BERT models with Improved Voting.")

# ---------------- LOAD MODELS ---------------- #


@st.cache_resource
def load_models():
    # SVM
    svm_model = pickle.load(open("src/models/SVM/svm_model.pkl", "rb"))
    svm_vectorizer = pickle.load(open("src/models/SVM/tfidf_vectorizer_svm.pkl", "rb"))

    # XGBoost
    xgb_model = pickle.load(open("src/models/XGBOOST/xgb_model.pkl", "rb"))
    xgb_vectorizer = pickle.load(
        open("src/models/XGBOOST/tfidf_vectorizer_xgboost.pkl", "rb"))

    # BERT 1
    bert_model1 = AutoModelForSequenceClassification.from_pretrained("src/models/BERT/")
    bert_tokenizer1 = AutoTokenizer.from_pretrained("src/models/BERT/")
    bert_model1.eval()

    # BERT 2
    bert_model2 = AutoModelForSequenceClassification.from_pretrained("src/models/BERT_2/")
    bert_tokenizer2 = AutoTokenizer.from_pretrained("src/models/BERT_2/")
    bert_model2.eval()

    return (svm_model, svm_vectorizer,
            xgb_model, xgb_vectorizer,
            bert_model1, bert_tokenizer1,
            bert_model2, bert_tokenizer2)


(svm_model, svm_vectorizer,
 xgb_model, xgb_vectorizer,
 bert_model1, bert_tokenizer1,
 bert_model2, bert_tokenizer2) = load_models()

# ---------------- DEVICE ---------------- #
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

bert_model1.to(device)
bert_model2.to(device)

# ---------------- INPUT ---------------- #
text = st.text_area("Enter your paragraph:", height=200)

# ---------------- PREDICTION FUNCTIONS ---------------- #


def predict_svm(sentences):
    X = svm_vectorizer.transform(sentences)
    return svm_model.predict_proba(X)[:, 1]


def predict_xgb(sentences):
    X = xgb_vectorizer.transform(sentences).toarray()
    return xgb_model.predict_proba(X)[:, 1]


def predict_bert(model, tokenizer, sentences):
    inputs = tokenizer(
        sentences,
        return_tensors="pt",
        padding=True,
        truncation=True
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=1)[:, 1]

    return probs.cpu().numpy()


# 🔥 Improved threshold
def to_binary(probs, threshold=0.70):
    return (probs >= threshold).astype(int)


# ---------------- COLOR LOGIC ---------------- #

def get_color(prob):
    if prob > 0.85:
        return "#4CAF50"
    elif prob > 0.7:
        return "#a3e4a3"
    elif prob > 0.5:
        return "#ffd966"
    elif prob > 0.3:
        return "#ff6666"
    else:
        return "#ff1a1a"


# 🔥 FIXED HTML rendering
def highlight_text(sentences, probs):
    highlighted = ""

    for sent, prob in zip(sentences, probs):
        color = get_color(prob)

        highlighted += f'<span style="background-color:{color}; padding:6px; margin:4px; border-radius:6px; display:inline-block;">{sent}</span> '

    return highlighted


# ---------------- MAIN ---------------- #

if st.button("Analyze"):

    if text.strip() == "":
        st.warning("Please enter some text.")
    else:
        sentences = sent_tokenize(text)

        # ----------- PROBABILITIES ----------- #
        svm_probs = predict_svm(sentences)
        xgb_probs = predict_xgb(sentences)
        bert1_probs = predict_bert(bert_model1, bert_tokenizer1, sentences)
        bert2_probs = predict_bert(bert_model2, bert_tokenizer2, sentences)

        # ----------- BINARY ----------- #
        svm_bin = to_binary(svm_probs)
        xgb_bin = to_binary(xgb_probs)
        bert1_bin = to_binary(bert1_probs)
        bert2_bin = to_binary(bert2_probs)

        # ----------- IMPROVED VOTING ----------- #
        votes = svm_bin + xgb_bin + bert1_bin + bert2_bin

        # 🔥 stricter voting (prevents all AI)
        final_preds = (votes > 3).astype(int)

        # for color visualization
        final_probs = votes / 4

        # ----------- DISPLAY ----------- #

        st.subheader("Highlighted Text")
        st.markdown(highlight_text(sentences, final_probs),
                    unsafe_allow_html=True)

        st.subheader("Sentence-wise Scores")

        for i, sent in enumerate(sentences):
            st.write(f"**{sent}**")
            st.write(
                f"SVM: `{svm_probs[i]:.2f}` | "
                f"XGB: `{xgb_probs[i]:.2f}` | "
                f"BERT1: `{bert1_probs[i]:.2f}` | "
                f"BERT2: `{bert2_probs[i]:.2f}`"
            )

            st.write(f"Votes: `{votes[i]}` / 4")

            label = "AI Generated" if final_preds[i] == 1 else "Human Written"
            st.write(f"Final Label: **{label}**")

            st.write("---")
