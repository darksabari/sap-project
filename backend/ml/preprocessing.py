# backend/ml/preprocessing.py
from typing import Dict, List, Any

import os
import joblib
import pandas as pd
import re
from sklearn.preprocessing import LabelEncoder

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "models")
ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")

LEGAL_SUFFIXES = [
    r"\binc\.?\b", r"\bllc\b", r"\bpvt\.?\b", r"\bpvt\b", r"\bpvtltd\b",
    r"\bcorporation\b", r"\bltd\.?\b", r"\bco\.?\b", r"\btechnologies\b"
]

def normalize_vendor_name(name: str) -> str:
    if not isinstance(name, str):
        return ""
    s = name.lower().strip()
    # remove punctuation
    s = re.sub(r"[^\w\s]", " ", s)
    # remove legal suffixes
    for pattern in LEGAL_SUFFIXES:
        s = re.sub(pattern, "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

class SpendPreprocessor:
    def __init__(self, encoder_path=ENCODER_PATH):
        self.encoder_path = encoder_path
        self.label_encoder = LabelEncoder()
        os.makedirs(MODEL_DIR, exist_ok=True)

    def fit_transform_for_training(self, df: pd.DataFrame, category_col="CategoryID"):
        df = df.copy()
        df = df.fillna("")
        df["Vendor"] = df["Vendor"].apply(normalize_vendor_name)
        # Only fit encoder on non-empty categories
        non_empty = df[df[category_col] != ""][category_col].astype(str)
        self.label_encoder.fit(non_empty.unique())
        joblib.dump(self.label_encoder, self.encoder_path)
        # map categories to integer labels, drop rows with missing categories
        df["label"] = df[category_col].apply(lambda x: self._label_or_nan(x))
        df = df[df["label"].notna()].reset_index(drop=True)
        df["label"] = df["label"].astype(int)
        return df

    def transform_for_inference(self, df: pd.DataFrame):
        """Used to prepare inference / noisy data. Will produce label if available and known, otherwise -1"""
        df = df.copy()
        df = df.fillna("")
        df["Vendor"] = df["Vendor"].apply(normalize_vendor_name)
        if os.path.exists(self.encoder_path):
            self.label_encoder = joblib.load(self.encoder_path)
        def safe_map(x):
            try:
                if x == "":
                    return -1
                return int(self.label_encoder.transform([x])[0])
            except Exception:
                return -1
        df["label"] = df["CategoryID"].apply(safe_map)
        return df

    def _label_or_nan(self, x):
        x = str(x)
        if x == "":
            return None
        try:
            return int(self.label_encoder.transform([x])[0])
        except Exception:
            # If unseen category, map it manually by refitting - but we don't want that here
            return None

     # --------- NEW: preprocess single record (dict) ----------
    def preprocess_record(self, record: Dict) -> Dict:
        """
        Input: record dict with keys like Vendor, Description, CategoryID (any case)
        Output: normalized dict with 'Vendor', 'Description', 'CategoryID' keys
        """
        out = {}
        out["Description"] = str(record.get("Description", "") or "")
        out["Vendor"] = normalize_vendor_name(record.get("Vendor", "") or "")
        out["CategoryID"] = str(record.get("CategoryID", "") or "")
        # keep other fields if present (Amount, Department, Date)
        for k in ("Amount", "Department", "Date", "TransactionID"):
            if k in record:
                out[k] = record[k]
        return out
