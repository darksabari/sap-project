# backend/ml/evaluate.py
import os
import pandas as pd
import numpy as np
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
import joblib
from sklearn.metrics import classification_report, accuracy_score
from backend.ml.preprocessing import SpendPreprocessor

from backend.ml.dataset import SpendDataset
from torch.utils.data import DataLoader
import torch

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROCESSED = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models", "distilbert")
ENCODER_PATH = os.path.join(BASE_DIR, "models", "label_encoder.pkl")

def predict_on_csv(model, tokenizer, df, batch_size=32):
    ds = SpendDataset(df, tokenizer, max_len=128, is_inference=True)
    loader = DataLoader(ds, batch_size=batch_size)
    preds = []
    confs = []
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    for batch in loader:
        inputs = {k: v.to(device) for k, v in batch.items() if k in ("input_ids", "attention_mask")}
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            pred = np.argmax(probs, axis=1)
            conf = probs[np.arange(len(pred)), pred]
            preds.extend(pred.tolist())
            confs.extend(conf.tolist())
    return preds, confs

def evaluate(test_csv):
    pre = SpendPreprocessor()
    df = pd.read_csv(test_csv)
    df = pre.transform_for_inference(df)
    # only evaluate rows with known label
    eval_df = df[df["label"] >= 0].reset_index(drop=True)
    if eval_df.empty:
        print("No labeled rows to evaluate in", test_csv); return

    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_DIR)
    model = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR)
    preds, confs = predict_on_csv(model, tokenizer, eval_df)
    le = joblib.load(ENCODER_PATH)
    y_true = eval_df["label"].astype(int).tolist()
    y_pred_labels = le.inverse_transform(preds)
    y_true_labels = le.inverse_transform(y_true)
    print("Classification report for", test_csv)
    print(classification_report(y_true_labels, y_pred_labels, zero_division=0))
    print("Accuracy:", accuracy_score(y_true_labels, y_pred_labels))

if __name__ == "__main__":
    evaluate(os.path.join(PROCESSED, "test_clean.csv"))
    evaluate(os.path.join(PROCESSED, "test_noisy.csv"))
