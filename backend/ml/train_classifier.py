# backend/ml/train_classifier.py
import torch
from torch.utils.data import DataLoader
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification, Trainer, TrainingArguments
from dataset import SpendDataset
from preprocessing import SpendPreprocessor
import pandas as pd

def train_model(train_path, val_path, model_out="models/distilbert"):
    # Load data
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)

    # Preprocess
    preprocessor = SpendPreprocessor()
    train_df = preprocessor.fit_transform(train_df)
    val_df = preprocessor.transform(val_df)

    tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")

    train_dataset = SpendDataset(train_path, tokenizer, preprocessor.label_encoder)
    val_dataset = SpendDataset(val_path, tokenizer, preprocessor.label_encoder)

    model = DistilBertForSequenceClassification.from_pretrained("distilbert-base-uncased",
                                                                num_labels=len(preprocessor.label_encoder.classes_))

    training_args = TrainingArguments(
        output_dir="./results",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=5e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=3,
        weight_decay=0.01,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
    )

    trainer.train()
    model.save_pretrained(model_out)
    tokenizer.save_pretrained(model_out)

if __name__ == "__main__":
    train_model("data/processed/train_clean.csv", "data/processed/val_clean.csv")
