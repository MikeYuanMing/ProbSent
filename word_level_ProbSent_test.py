import argparse
import math
import os
import time

import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
from torch.utils.data import Dataset, DataLoader

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


##################################################
# Dataset
##################################################
class WordDataset(Dataset):
    def __init__(self, features, masks, labels):
        self.features = features
        self.masks = masks
        self.labels = labels

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return (
            self.features[idx],
            self.masks[idx],
            self.labels[idx]
        )


##################################################
# Load Data
##################################################
def load_feature_files(feature_dir, domains, models):
    all_features = []
    all_masks = []
    all_labels = []

    for domain in domains:
        selected_models = list(models)
        if "human" not in selected_models:
            selected_models.append("human")

        for model in selected_models:
            path = os.path.join(feature_dir, f"{domain}_{model}.pt")

            if not os.path.exists(path):
                print("Missing:", path)
                continue

            data = torch.load(path)

            features = data["features"]     # (N,5,512)
            masks = data["masks"]           # (N,512)

            N = features.shape[0]
            labels = torch.full((N, 512), -100)

            label_value = 0 if model == "human" else 1
            labels[masks == 1] = label_value

            all_features.append(features)
            all_masks.append(masks)
            all_labels.append(labels)

            print(f"Loaded {path}, samples={N}")

    features = torch.cat(all_features, dim=0)
    masks = torch.cat(all_masks, dim=0)
    labels = torch.cat(all_labels, dim=0)

    return WordDataset(features, masks, labels)


##################################################
# Positional Encoding
##################################################
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()

        pe = torch.zeros(max_len, d_model)   # (L, D)
        position = torch.arange(0, max_len).unsqueeze(1).float()

        div_term = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)

        # 处理奇数维情况（例如 d_model=5）
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)  # (1, L, D)

        # register_buffer表示：
        # 1. 不参与训练
        # 2. 自动随model.to(device)移动
        self.register_buffer("pe", pe)

    def forward(self, x):
        """
        x: (B, L, D)
        """
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len]


##################################################
# CNN Encoder
##################################################
class CNNEncoder(nn.Module):
    def __init__(self, in_channels):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Conv1d(in_channels, 64, 5, padding=2),
            nn.ReLU(),

            nn.Conv1d(64, 128, 3, padding=1),
            nn.ReLU(),

            nn.Conv1d(128, 128, 3, padding=1),
            nn.ReLU(),

            nn.Conv1d(128, 256, 3, padding=1),
            nn.ReLU(),

            nn.Conv1d(256, 256, 3, padding=1),
            nn.ReLU()
        )

    def forward(self, x):
        return self.layers(x)


##################################################
# Full Model
##################################################
class FullModel(nn.Module):
    def __init__(self, input_channels=5):
        super().__init__()

        self.cnn = CNNEncoder(input_channels)
        self.pos = PositionalEncoding(256)
        self.norm = nn.LayerNorm(256)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=256,
            nhead=16,
            dim_feedforward=512,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2
        )

        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(256, 2)

    def forward(self, x, mask):
        x = self.cnn(x)
        x = x.transpose(1, 2)  # (B,512,256)

        x = self.pos(x)
        x = self.norm(x)

        padding_mask = (mask == 0)
        x = self.transformer(x, src_key_padding_mask=padding_mask)

        x = self.dropout(x)
        logits = self.classifier(x)

        return logits


##################################################
# Transformer Only
##################################################
class TransformerOnly(nn.Module):
    def __init__(self):
        super().__init__()

        self.pos = PositionalEncoding(5)
        self.norm = nn.LayerNorm(5)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=5,
            nhead=1,
            dim_feedforward=64,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2
        )

        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(5, 2)

    def forward(self, x, mask):
        x = x.transpose(1, 2)
        x = self.pos(x)
        x = self.norm(x)

        padding_mask = (mask == 0)
        x = self.transformer(x, src_key_padding_mask=padding_mask)

        x = self.dropout(x)
        return self.classifier(x)


##################################################
# CNN Only
##################################################
class CNNOnly(nn.Module):
    def __init__(self):
        super().__init__()

        self.cnn = CNNEncoder(5)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(256, 2)

    def forward(self, x, mask):
        x = self.cnn(x)
        x = x.transpose(1, 2)
        x = self.dropout(x)
        return self.classifier(x)


##################################################
# Build Model
##################################################
def build_model(mode):
    if mode == "FullMode":
        return FullModel(5)
    elif mode == "withoutSentiment":
        return FullModel(4)
    elif mode == "withoutCNN":
        return TransformerOnly()
    elif mode == "withoutTransformer":
        return CNNOnly()
    else:
        raise ValueError


##################################################
# Evaluation
##################################################
def evaluate_word_level(model, loader):
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for x, mask, labels in loader:
            x = x.float().to(DEVICE)
            mask = mask.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(x, mask)
            preds = torch.argmax(logits, dim=-1)

            valid = labels != -100

            all_preds.extend(preds[valid].cpu().tolist())
            all_labels.extend(labels[valid].cpu().tolist())

    acc = accuracy_score(all_labels, all_preds)
    p, r, f1, _ = precision_recall_fscore_support(
        all_labels,
        all_preds,
        average='binary'
    )
    report = classification_report(
        all_labels,
        all_preds,
        target_names=['Human','AI'],
        digits=6
        )
    return acc, p, r, f1, report


def evaluate_document_level(model, loader):
    model.eval()

    doc_preds = []
    doc_labels = []

    with torch.no_grad():
        for x, mask, labels in loader:
            x = x.float().to(DEVICE)
            mask = mask.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(x, mask)
            preds = torch.argmax(logits, dim=-1)

            B = preds.shape[0]

            for i in range(B):
                valid = labels[i] != -100

                word_preds = preds[i][valid]
                word_labels = labels[i][valid]

                ai_votes = (word_preds == 1).sum().item()
                human_votes = (word_preds == 0).sum().item()

                doc_pred = 1 if ai_votes > human_votes else 0
                doc_label = word_labels[0].item()

                doc_preds.append(doc_pred)
                doc_labels.append(doc_label)

    acc = accuracy_score(doc_labels, doc_preds)
    p, r, f1, _ = precision_recall_fscore_support(
        doc_labels,
        doc_preds,
        average='binary'
    )
    report = classification_report(
        doc_labels,
        doc_preds,
        target_names=['Human','AI'],
        digits=6
        )

    return acc, p, r, f1, report


##################################################
# Training
##################################################
def train(model, train_loader, val_loader, epochs):
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    best_val = 0

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for x, mask, labels in train_loader:
            x = x.float().to(DEVICE)
            mask = mask.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            logits = model(x, mask)
            loss = criterion(
                logits.reshape(-1, 2),
                labels.reshape(-1)
            )

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        val_acc, val_pre, val_rec, val_f1, _ = evaluate_word_level(model, val_loader)

        print(
            f"Epoch {epoch+1}, "
            f"loss={total_loss:.4f}, "
            f"val_acc={val_acc:.4f}, val_pre={val_pre:.4f}, val_rec={val_rec:.4f}, val_f1={val_f1:.4f}"
        )

        if val_acc > best_val:
            best_val = val_acc
            torch.save(model.state_dict(), "best_model_word_level.pt")
            print("Best model saved.")


##################################################
# Main
##################################################
def main():
    start_time = time.perf_counter()
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--domains",
        nargs="+",
        required=True,
        choices=["arxiv", "peerread", "reddit", "wikihow", "wikipedia", "IMDB", "aigtbench"]
    )

    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        choices=["bloomz", "chatGPT", "cohere", "davinci", "dolly", "gpt4", "llama", "llm"]
    )

    parser.add_argument(
        "--mode",
        required=True,
        choices=[
            "FullMode",
            "withoutSentiment",
            "withoutCNN",
            "withoutTransformer"
        ]
    )

    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--model_path", type=str, required=True)

    args = parser.parse_args()
    # print(args.domains)
    # print(args.models)

    dataset = load_feature_files(
        "./dataset/m4gt/feature",
        args.domains,
        args.models
    )

    '''
    total = len(dataset)
    train_size = int(0.7 * total)
    val_size = int(0.1 * total)
    test_size = total - train_size - val_size

    train_set, val_set, test_set = random_split(
        dataset,
        [train_size, val_size, test_size]
    )

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size)
    test_loader = DataLoader(test_set, batch_size=args.batch_size)
    '''

    test_loader = DataLoader(dataset, batch_size=args.batch_size)
    model = build_model(args.mode).to(DEVICE)
    model.load_state_dict(torch.load(args.model_path))

    if args.mode == "withoutSentiment":
        original_forward = model.forward

        def forward_wrapper(x, mask):
            x = x[:, :4, :]
            return original_forward(x, mask)

        model.forward = forward_wrapper

    # train(model, train_loader, val_loader, args.epochs)



    word_metrics = evaluate_word_level(model, test_loader)
    doc_metrics = evaluate_document_level(model, test_loader)

    print("\n===== WORD LEVEL =====")
    print(f"Acc={word_metrics[0]:.4f}")
    print(f"P={word_metrics[1]:.4f}")
    print(f"R={word_metrics[2]:.4f}")
    print(f"F1={word_metrics[3]:.4f}")
    print(word_metrics[4])

    print("\n===== DOCUMENT LEVEL (Voting) =====")
    print(f"Acc={doc_metrics[0]:.4f}")
    print(f"P={doc_metrics[1]:.4f}")
    print(f"R={doc_metrics[2]:.4f}")
    print(f"F1={doc_metrics[3]:.4f}")
    print(doc_metrics[4])

    end_time = time.perf_counter()
    elapsed = end_time - start_time

    print("\n===== Runtime =====")
    hours = int(elapsed // 3600)
    minutes = int((elapsed % 3600) // 60)
    seconds = elapsed % 60
    print(f"Total Runtime: {hours}h {minutes}m {seconds:.2f}s")


if __name__ == "__main__":
    main()