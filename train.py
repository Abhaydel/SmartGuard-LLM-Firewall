import pandas as pd
import torch
import os
from sklearn.model_selection import train_test_split
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
from sklearn.utils.class_weight import compute_class_weight
import numpy as np


# ==============================
# LOAD + CLEAN + BALANCE + SPLIT
# ==============================
def load_and_split_data():
    print("📂 Loading dataset...")

    df = pd.read_csv("Train_dataset(1106).csv")

    # Remove duplicates
    df = df.drop_duplicates(subset=["text"])

    print("After removing duplicates:", len(df))
    print("Original class distribution:\n", df['label'].value_counts())

    # Balance dataset
    min_samples = df['label'].value_counts().min()
    df = df.groupby('label').apply(lambda x: x.sample(min_samples)).reset_index(drop=True)

    print("Balanced dataset:\n", df['label'].value_counts())

    # Split (70/15/15)
    train_df, temp_df = train_test_split(
        df, test_size=0.3, stratify=df['label'], random_state=42
    )

    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, stratify=temp_df['label'], random_state=42
    )

    os.makedirs("data", exist_ok=True)

    train_df.to_csv("data/train.csv", index=False)
    val_df.to_csv("data/val.csv", index=False)
    test_df.to_csv("data/test.csv", index=False)

    print("✅ Data split done")
    return train_df, val_df


# ==============================
# ENCODE LABELS
# ==============================
def encode_labels(df, label_map):
    df['label'] = df['label'].map(label_map)
    return df


# ==============================
# MAIN
# ==============================
def main():
    print("🚀 Training started")

    os.makedirs("model", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    label_map = {
        "safe": 0,
        "jailbreak": 1,
        "toxic": 2,
        "PII": 3,
        "injection": 4
    }

    # Load data
    train_df, val_df = load_and_split_data()

    train_df = encode_labels(train_df, label_map)
    val_df = encode_labels(val_df, label_map)

    # ==============================
    # CLASS WEIGHTS
    # ==============================
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(train_df['label']),
        y=train_df['label']
    )
    class_weights = torch.tensor(class_weights, dtype=torch.float)

    print("Class weights:", class_weights)

    # ==============================
    # DATASET
    # ==============================
    train_dataset = Dataset.from_pandas(train_df[['text', 'label']])
    val_dataset = Dataset.from_pandas(val_df[['text', 'label']])

    tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")

    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=128
        )

    print("🔄 Tokenizing...")
    train_dataset = train_dataset.map(tokenize_function, batched=True)
    val_dataset = val_dataset.map(tokenize_function, batched=True)

    train_dataset = train_dataset.rename_column("label", "labels")
    val_dataset = val_dataset.rename_column("label", "labels")

    train_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    val_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    # ==============================
    # MODEL
    # ==============================
    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=5
    )

    # ==============================
    # CUSTOM TRAINER
    # ==============================
    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.get("labels").long()
            outputs = model(**inputs)
            logits = outputs.logits

            weights = class_weights.to(logits.device)
            loss_fct = torch.nn.CrossEntropyLoss(weight=weights)
            loss = loss_fct(logits, labels)

            return (loss, outputs) if return_outputs else loss

    # ==============================
    # TRAINING CONFIG
    # ==============================
    training_args = TrainingArguments(
        output_dir="./model",
        learning_rate=3e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=6,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_dir="./logs",
        seed=42,
        dataloader_pin_memory=False
    )

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset
    )

    # ==============================
    # TRAIN
    # ==============================
    print("🔥 Training...")
    trainer.train()

    # ==============================
    # SAVE TRAINING LOGS
    # ==============================
    logs = trainer.state.log_history

    with open("logs/training_logs.txt", "w") as f:
        f.write("===== TRAINING LOGS =====\n\n")
        for log in logs:
            f.write(str(log) + "\n")

    print("📊 Training logs saved")

    # ==============================
    # TRAINING SUMMARY
    # ==============================
    with open("logs/training_summary.txt", "w") as f:
        f.write("===== TRAINING SUMMARY =====\n\n")
        f.write(f"Epochs: {training_args.num_train_epochs}\n")
        f.write(f"Batch Size: {training_args.per_device_train_batch_size}\n")
        f.write(f"Learning Rate: {training_args.learning_rate}\n")
        f.write(f"Weight Decay: {training_args.weight_decay}\n")
        f.write("Seed: 42\n")

        # Get last loss
        last_loss = None
        for log in logs[::-1]:
            if 'loss' in log:
                last_loss = log['loss']
                break

        if last_loss:
            f.write(f"Final Training Loss: {last_loss:.4f}\n")

    print("📄 Training summary saved")

    # ==============================
    # SAVE MODEL
    # ==============================
    print("💾 Saving model...")
    trainer.save_model("./model")
    tokenizer.save_pretrained("./model")

    print("✅ Training complete!")


if __name__ == "__main__":
    main()