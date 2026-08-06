import argparse
import json
import os
import random
import time
import datasets
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report
)
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    DataCollatorWithPadding,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback
)
from tqdm import tqdm
DATA_ROOT = "./dataset/m4gt"

ALL_DOMAINS = ["arxiv", "peerread", "reddit", "wikihow", "wikipedia", "IMDB"]
ALL_MODELS = ["bloomz", "chatGPT", "cohere", "davinci", "dolly", "gpt4", "llama"]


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

    test_texts = [x["text"] for x in samples]
    test_labels = [x["label"] for x in samples]
    print(f"Test:  {len(test_texts)}")
    test_dict={
        "text": test_texts,
        "label": test_labels
    }
    raw_dataset=datasets.Dataset.from_dict(test_dict)

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)

    print("Loading model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_path,
        num_labels=2
    ).to(device)


    def tokenize_fn(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=args.max_len
        )

    print("Processing dataset...")
    test_dataset=raw_dataset.map(tokenize_fn, batched=True, remove_columns=["text"])
    # test_dataset.remove_columns(["text"])
    test_dataset.rename_column("label", "labels")
    test_dataset.set_format('torch')


    data_collator=DataCollatorWithPadding(tokenizer=tokenizer)



    ##################################
    # Test
    ##################################
    print("Testing...")
    model.eval()

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        collate_fn=data_collator,
        shuffle=False
    )
    all_preds=[]
    all_labels=[]

    with torch.no_grad():
        for batch in test_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            labels=batch["labels"]
            outputs=model(**batch)
            logits=outputs.logits
            preds=torch.argmax(logits, dim=-1)
            all_preds.append(preds)
            all_labels.append(labels)
    all_preds=torch.cat(all_preds).cpu().numpy()
    all_labels=torch.cat(all_labels).cpu().numpy()

    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='binary'
    )

    print("\n===== Test Metrics =====")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        all_labels,
        all_preds,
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
        "--max_len",
        type=int,
        default=512
    )

    parser.add_argument(
        "--model_path",
        type=str,
        required=True
    )


    args = parser.parse_args()
    main(args)