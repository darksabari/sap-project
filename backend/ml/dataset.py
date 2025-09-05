# backend/ml/dataset.py
import pandas as pd
import torch
from torch.utils.data import Dataset

class SpendDataset(Dataset):
    def __init__(self, df_or_csv, tokenizer, max_len=128, label_col="label", is_inference=False):
        if isinstance(df_or_csv, str):
            self.df = pd.read_csv(df_or_csv)
        else:
            self.df = df_or_csv.copy()
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.is_inference = is_inference
        self.label_col = label_col

        # If not inference, ensure labels exist
        if (not self.is_inference) and (self.label_col not in self.df.columns):
            raise ValueError("Label column not found for training dataset")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        text = (str(row.get("Description", "")) + " " + str(row.get("Vendor", ""))).strip()
        encoded = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        item = {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0)
        }
        if not self.is_inference:
            label = int(row[self.label_col])
            item["labels"] = torch.tensor(label, dtype=torch.long)
        return item
