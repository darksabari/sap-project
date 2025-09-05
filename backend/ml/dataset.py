# backend/ml/dataset.py
import pandas as pd
from torch.utils.data import Dataset

class SpendDataset(Dataset):
    def __init__(self, csv_file, tokenizer, label_encoder, max_len=64):
        self.data = pd.read_csv(csv_file)
        self.tokenizer = tokenizer
        self.label_encoder = label_encoder
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        text = row["Description"] + " " + row["Vendor"]
        inputs = self.tokenizer(
            text, truncation=True, padding="max_length", max_length=self.max_len, return_tensors="pt"
        )
        label = int(row["CategoryID"])
        return {
            "input_ids": inputs["input_ids"].squeeze(),
            "attention_mask": inputs["attention_mask"].squeeze(),
            "labels": label,
        }
