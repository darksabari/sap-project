# backend/api/classify.py
from fastapi import FastAPI
from pydantic import BaseModel
import os
import joblib
import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from backend.ml.preprocessing import SpendPreprocessor
from backend.ml.dataset import SpendDataset

app = FastAPI(title="Spend Classifier API")

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_DIR = os.path.join(BASE_DIR, "models", "distilbert")
ENCODER_PATH = os.path.join(BASE_DIR, "models", "label_encoder.pkl")

# load model/tokenizer globally on startup
tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_DIR)
model = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR)
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
le = joblib.load(ENCODER_PATH)
pre = SpendPreprocessor()

class SpendItem(BaseModel):
    Description: str
    Vendor: str = ""
    Amount: float = None
    Department: str = None
    Date: str = None

@app.post("/classify")
def classify(item: SpendItem):
    # create a single-row DataFrame-like object
    import pandas as pd
    df = pd.DataFrame([{
        "Description": item.Description,
        "Vendor": item.Vendor,
        "Amount": item.Amount if item.Amount is not None else "",
        "Department": item.Department if item.Department is not None else "",
        "Date": item.Date if item.Date is not None else "",
        "CategoryID": ""
    }])
    dfp = pre.transform_for_inference(df)
    # use the tokenizer + model to predict
    inputs = tokenizer((dfp["Description"].iloc[0] + " " + dfp["Vendor"].iloc[0]).strip(),
                       truncation=True, padding="max_length", max_length=128, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    model.eval()
    with torch.no_grad():
        out = model(**inputs)
        probs = torch.softmax(out.logits, dim=1).cpu().numpy()[0]
        pred = int(probs.argmax())
        conf = float(probs.max())
    label = le.inverse_transform([pred])[0]
    return {"predicted_category": label, "confidence": round(conf, 3)}
