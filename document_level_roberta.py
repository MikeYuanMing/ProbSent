import argparse
import json
import os
import random
import time
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report
)
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback
)

DATA_ROOT = "./dataset/m4gt"

ALL_DOMAINS = ["arxiv", "peerread", "reddit", "wikihow", "wikipedia"]
ALL_MODELS = ["bloomz", "chatGPT", "cohere", "davinci", "dolly", "gpt4"]


############################################
# Dataset Loader
############################################
def load_jsonl(filepath):
    samples = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            text = item["text"]

            # document-level label
            if item["model"].lower() == "human":
                label = 0  # Human
            else:
                label = 1  # AI

            samples.append({
                "text": text,
                "label": label
            })
    return samples


def build_dataset(domains, models):
    all_samples = []

    for domain in domains:
        # human file (required)
        human_file = os.path.join(DATA_ROOT, f"{domain}_human.jsonl")
        if not os.path.exists(human_file):
            raise FileNotFoundError(human_file)

        all_samples.extend(load_jsonl(human_file))

        # AI files
        for model in models:
            ai_file = os.path.join(DATA_ROOT, f"{domain}_{model}.jsonl")
            if not os.path.exists(ai_file):
                raise FileNotFoundError(ai_file)

            all_samples.extend(load_jsonl(ai_file))

    random.shuffle(all_samples)
    return all_samples


############################################
# PyTorch Dataset
############################################
class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )

        item = {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long)
        }
        return item


############################################
# Metrics
############################################
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=-1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary"
    )
    acc = accuracy_score(labels, preds)

    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


############################################
# Main
############################################
def main(args):
    start_time = time.perf_counter()

    print("Loading dataset...")
    samples = build_dataset(args.domains, args.models)

    texts = [x["text"] for x in samples]
    labels = [x["label"] for x in samples]

    # 7:1:2 split
    train_texts, temp_texts, train_labels, temp_labels = train_test_split(
        texts, labels, test_size=0.3, random_state=42, stratify=labels
    )

    val_texts, test_texts, val_labels, test_labels = train_test_split(
        temp_texts, temp_labels, test_size=2/3, random_state=42, stratify=temp_labels
    )

    print(f"Train: {len(train_texts)}")
    print(f"Val:   {len(val_texts)}")
    print(f"Test:  {len(test_texts)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    train_dataset = TextDataset(
        train_texts, train_labels, tokenizer, args.max_len
    )
    val_dataset = TextDataset(
        val_texts, val_labels, tokenizer, args.max_len
    )
    test_dataset = TextDataset(
        test_texts, test_labels, tokenizer, args.max_len
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=2
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        logging_dir="./logs",
        fp16=torch.cuda.is_available(),
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
    )

    ##################################
    # Train
    ##################################
    print("Training...")
    trainer.train()

    trainer.save_model(os.path.join(args.output_dir, "best_model"))
    tokenizer.save_pretrained(os.path.join(args.output_dir, "best_model"))

    ##################################
    # Test
    ##################################
    print("Testing...")
    predictions = trainer.predict(test_dataset)

    preds = predictions.predictions.argmax(axis=-1)
    labels = predictions.label_ids

    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average='binary'
    )

    print("\n===== Test Metrics =====")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        labels,
        preds,
        target_names=["Human", "AI"],
        digits=6
    ))

    end_time = time.perf_counter()
    elapsed = end_time - start_time

    print("\n===== Runtime =====")
    hours = int(elapsed // 3600)
    minutes = int((elapsed % 3600) // 60)
    seconds = elapsed % 60
    print(f"Total Runtime: {hours}h {minutes}m {seconds:.2f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--domains",
        nargs="+",
        required=True,
        choices=ALL_DOMAINS
    )

    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        choices=ALL_MODELS
    )

    parser.add_argument(
        "--model_name",
        type=str,
        default="roberta-base"
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=5
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=2e-5
    )

    parser.add_argument(
        "--max_len",
        type=int,
        default=512
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="./outputs_doc_roberta"
    )

    args = parser.parse_args()
    main(args)