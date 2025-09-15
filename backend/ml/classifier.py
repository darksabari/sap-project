# backend/ml/classifier.py
import os
import joblib
import numpy as np
import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_MODEL_DIR = os.path.join(BASE_DIR, "models", "distilbert")
ENCODER_PATH = os.path.join(BASE_DIR, "models", "label_encoder.pkl")

class TextClassifier:
    def __init__(self, model_dir=None, device=None):
        self.model_dir = model_dir or DEFAULT_MODEL_DIR
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # load tokenizer & model (assumes you've trained and saved to model_dir)
        self.tokenizer = DistilBertTokenizerFast.from_pretrained(self.model_dir)
        self.model = DistilBertForSequenceClassification.from_pretrained(self.model_dir)
        self.model.to(self.device)
        self.model.eval()
        if os.path.exists(ENCODER_PATH):
            self.le = joblib.load(ENCODER_PATH)
        else:
            raise FileNotFoundError(f"Label encoder not found at {ENCODER_PATH}")

    def predict(self, description: str, vendor: str = "") -> dict:
        text = (str(description) + " " + str(vendor)).strip()
        inputs = self.tokenizer(text, truncation=True, padding="max_length", max_length=128, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]
            pred_idx = int(np.argmax(probs))
            label = self.le.inverse_transform([pred_idx])[0]
            confidence = float(probs[pred_idx])
        return {"label": label, "confidence": confidence}
