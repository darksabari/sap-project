# backend/pipelines/inference_pipeline.py
import os
import pandas as pd
import joblib
import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from preprocessing import SpendPreprocessor
from dataset import SpendDataset
from torch.utils.data import DataLoader
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models", "distilbert")
ENCODER_PATH = os.path.join(BASE_DIR, "models", "label_encoder.pkl")

def infer_csv(input_csv, output_csv=None, batch_size=32):
    if output_csv is None:
        output_csv = os.path.join(PROCESSED_DIR, "predictions.csv")
    df = pd.read_csv(input_csv)
    pre = SpendPreprocessor()
    dfp = pre.transform_for_inference(df)
    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_DIR)
    model = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    ds = SpendDataset(dfp, tokenizer, is_inference=True)
    loader = DataLoader(ds, batch_size=batch_size)
    preds = []
    confs = []
    for batch in loader:
        inputs = {k: v.to(device) for k, v in batch.items() if k in ("input_ids", "attention_mask")}
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()
            pred = np.argmax(probs, axis=1)
            conf = probs[np.arange(len(pred)), pred]
            preds.extend(pred.tolist())
            confs.extend(conf.tolist())

    le = joblib.load(ENCODER_PATH)
    pred_labels = le.inverse_transform(preds)
    df_out = df.copy()
    df_out["PredictedCategoryID"] = pred_labels
    df_out["Confidence"] = np.round(confs, 3)
    df_out.to_csv(output_csv, index=False)
    print("Saved predictions to", output_csv)
    return output_csv

if __name__ == "__main__":
    infer_csv(os.path.join(RAW_DIR, "inference_only.csv"))
