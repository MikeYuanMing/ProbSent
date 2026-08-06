import argparse
import json
import os
import random
import time

import numpy as np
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
    AutoModelForTokenClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback
)

DATA_ROOT = "./dataset/m4gt"

ALL_DOMAINS = ["arxiv", "peerread", "reddit", "wikihow", "wikipedia"]
ALL_MODELS = ["bloomz", "chatGPT", "cohere", "davinci", "dolly", "gpt4"]

LABEL2ID = {
    "Human": 0,
    "AI": 1
}

ID2LABEL = {
    0: "Human",
    1: "AI"
}

def load_jsonl(filepath, label_name):
    samples = []

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)

            samples.append({
                "text": item["text"],
                "doc_label": LABEL2ID[label_name]
            })

    return samples


def build_dataset(domains, models):
    dataset = []

    for domain in domains:
        human_file = os.path.join(DATA_ROOT, f"{domain}_human.jsonl")
        dataset.extend(load_jsonl(human_file, "Human"))

        for model in models:
            ai_file = os.path.join(DATA_ROOT, f"{domain}_{model}.jsonl")
            dataset.extend(load_jsonl(ai_file, "AI"))

    random.shuffle(dataset)
    return dataset

class TokenClassificationDataset(Dataset):
    def __init__(self, samples, tokenizer, max_len=512):
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        text = sample["text"]
        doc_label = sample["doc_label"]

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )

        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)

        labels = []
        for token_id in input_ids:
            token_id = token_id.item()

            if token_id in [
                self.tokenizer.cls_token_id,
                self.tokenizer.sep_token_id,
                self.tokenizer.pad_token_id
            ]:
                labels.append(-100)
            else:
                labels.append(doc_label)

        labels = torch.tensor(labels)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "doc_label": torch.tensor(doc_label)
        }

def compute_token_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=2)

    true_preds = []
    true_labels = []

    for pred_seq, label_seq in zip(preds, labels):
        for p, l in zip(pred_seq, label_seq):
            if l != -100:
                true_preds.append(p)
                true_labels.append(l)

    acc = accuracy_score(true_labels, true_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        true_labels,
        true_preds,
        average="binary"
    )

    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }

def evaluate_token_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=2)

    true_preds = []
    true_labels = []

    for pred_seq, label_seq in zip(preds, labels):
        for p, l in zip(pred_seq, label_seq):
            if l != -100:
                true_preds.append(p)
                true_labels.append(l)

    report = classification_report(true_labels, true_preds, target_names=['Human','AI'], digits=6)
    
    return report

def evaluate_document_level(trainer, dataset):
    predictions = trainer.predict(dataset)

    logits = predictions.predictions
    labels = predictions.label_ids

    token_preds = np.argmax(logits, axis=2)

    doc_preds = []
    doc_truth = []

    for pred_seq, label_seq in zip(token_preds, labels):
        valid_preds = []
        valid_labels = []

        for p, l in zip(pred_seq, label_seq):
            if l != -100:
                valid_preds.append(p)
                valid_labels.append(l)

        ai_votes = sum(1 for x in valid_preds if x == 1)
        human_votes = sum(1 for x in valid_preds if x == 0)

        pred_doc = 1 if ai_votes > human_votes else 0

        # Ground truth：整个文档 token 标签一致
        true_doc = valid_labels[0]

        doc_preds.append(pred_doc)
        doc_truth.append(true_doc)

    acc = accuracy_score(doc_truth, doc_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        doc_truth,
        doc_preds,
        average="binary"
    )
    report = classification_report(doc_truth, doc_preds, target_names=['Human','AI'], digits=6)

    return acc, precision, recall, f1, report


def main(args):
    start_time = time.perf_counter()
    print("Loading dataset...")
    dataset = build_dataset(args.domains, args.models)

    train_data, temp_data = train_test_split(
        dataset,
        test_size=0.3,
        random_state=42
    )

    val_data, test_data = train_test_split(
        temp_data,
        test_size=2/3,
        random_state=42
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    train_dataset = TokenClassificationDataset(
        train_data, tokenizer, args.max_len
    )
    val_dataset = TokenClassificationDataset(
        val_data, tokenizer, args.max_len
    )
    test_dataset = TokenClassificationDataset(
        test_data, tokenizer, args.max_len
    )

    model = AutoModelForTokenClassification.from_pretrained(
        args.model_name,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID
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
        fp16=torch.cuda.is_available(),
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_token_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
    )

    print("Training...")
    trainer.train()

    trainer.save_model(os.path.join(args.output_dir, "best_model"))
    tokenizer.save_pretrained(os.path.join(args.output_dir, "best_model"))

    print("\n===== Token-Level Test =====")
    test_results = trainer.predict(test_dataset)
    metrics = compute_token_metrics(
        (test_results.predictions, test_results.label_ids)
    )
    report = evaluate_token_metrics((test_results.predictions, test_results.label_ids))

    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1 Score : {metrics['f1']:.4f}")
    print(report)

    print("\n===== Document-Level Test =====")
    acc, precision, recall, f1, report = evaluate_document_level(
        trainer,
        test_dataset
    )

    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(report)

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
        default="./outputs_token_roberta"
    )

    args = parser.parse_args()
    print('epochs ' + str(args.epochs))

    main(args)