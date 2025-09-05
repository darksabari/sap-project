# backend/ml/train_classifier.py
import os
import pandas as pd
import numpy as np
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    Trainer, TrainingArguments
)
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from backend.ml.preprocessing import SpendPreprocessor
from backend.ml.dataset import SpendDataset

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROCESSED = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models", "distilbert")


def get_device():
    if torch.cuda.is_available():
        print("Using CUDA GPU")
        return "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        print("Using Apple MPS GPU")
        return "mps"
    else:
        print("Using CPU")
        return "cpu"


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="weighted", zero_division=0)
    acc = accuracy_score(labels, preds)
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}


def train_model(train_csv=None, val_csv=None, output_dir=MODEL_DIR, epochs=3, batch_size=16):
    device = get_device()

    if train_csv is None:
        train_csv = os.path.join(PROCESSED, "train_clean.csv")
    if val_csv is None:
        val_csv = os.path.join(PROCESSED, "val_clean.csv")

    pre = SpendPreprocessor()
    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)

    train_df = pre.fit_transform_for_training(train_df)
    val_df = pre.transform_for_inference(val_df)
    val_df = val_df[val_df["label"] >= 0].reset_index(drop=True)

    os.makedirs(output_dir, exist_ok=True)
    train_p = os.path.join(PROCESSED, "train_clean_preprocessed.csv")
    val_p = os.path.join(PROCESSED, "val_clean_preprocessed.csv")
    train_df.to_csv(train_p, index=False)
    val_df.to_csv(val_p, index=False)

    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=len(pre.label_encoder.classes_)
    )
    model.to(device)  # move model to detected device

    train_dataset = SpendDataset(train_df, tokenizer, max_len=128, is_inference=False)
    val_dataset = SpendDataset(val_df, tokenizer, max_len=128, is_inference=False)

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics
    )

    print("Starting training...")
    trainer.train()
    print("Training complete. Saving model/tokenizer...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("Saved to", output_dir)


if __name__ == "__main__":
    # Tune epochs/batch size to your machine
    train_model(epochs=3, batch_size=16)
