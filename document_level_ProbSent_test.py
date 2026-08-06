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


#############################################
# Dataset
#############################################
class M4GTDataset(Dataset):
    def __init__(self, features, masks, labels):
        self.features = features
        self.masks = masks
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            self.features[idx],
            self.masks[idx],
            self.labels[idx]
        )


#############################################
# Data Loading
#############################################
def load_feature_files(feature_dir, domains, models):
    all_features = []
    all_masks = []
    all_labels = []

    for domain in domains:
        selected_models = list(models)
        if "human" not in selected_models:
            selected_models.append("human")

        for model in selected_models:
            file_path = os.path.join(feature_dir, f"{domain}_{model}.pt")

            if not os.path.exists(file_path):
                print(f"Warning: missing {file_path}")
                continue

            data = torch.load(file_path)

            features = data["features"]      # (N, 5, 512)
            masks = data["masks"]            # (N, 512)

            label = 0 if model == "human" else 1
            labels = torch.full((features.shape[0],), label)

            all_features.append(features)
            all_masks.append(masks)
            all_labels.append(labels)

            print(f"Loaded {file_path}, samples={features.shape[0]}")

    features = torch.cat(all_features, dim=0)
    masks = torch.cat(all_masks, dim=0)
    labels = torch.cat(all_labels, dim=0)

    return M4GTDataset(features, masks, labels)


#############################################
# Positional Encoding
#############################################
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



#############################################
# Conv Feature Extractor
#############################################
class CNNEncoder(nn.Module):
    def __init__(self, in_channels):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),

            nn.Conv1d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),

            nn.Conv1d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),

            nn.Conv1d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),

            nn.Conv1d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.layers(x)


#############################################
# Full Model
#############################################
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
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(256, 2)

    def forward(self, x, mask):
        x = self.cnn(x)                      # B,256,512
        x = x.transpose(1, 2)               # B,512,256
        x = self.pos(x)
        x = self.norm(x)

        key_padding_mask = (mask == 0)
        x = self.transformer(x, src_key_padding_mask=key_padding_mask)

        mask_exp = mask.unsqueeze(-1)
        x = x * mask_exp

        pooled = x.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1)

        out = self.dropout(pooled)
        return self.fc(out)


#############################################
# Transformer Only
#############################################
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
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(5, 2)

    def forward(self, x, mask):
        x = x.transpose(1, 2)  # B,512,5
        x = self.pos(x)
        x = self.norm(x)

        key_padding_mask = (mask == 0)
        x = self.transformer(x, src_key_padding_mask=key_padding_mask)

        mask_exp = mask.unsqueeze(-1)
        x = x * mask_exp

        pooled = x.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1)
        pooled = self.dropout(pooled)

        return self.fc(pooled)


#############################################
# CNN Only
#############################################
class CNNOnly(nn.Module):
    def __init__(self):
        super().__init__()

        self.cnn = CNNEncoder(5)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(256, 2)

    def forward(self, x, mask):
        x = self.cnn(x)
        x = x.transpose(1, 2)

        mask_exp = mask.unsqueeze(-1)
        x = x * mask_exp

        pooled = x.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1)
        pooled = self.dropout(pooled)

        return self.fc(pooled)


#############################################
# Build Model
#############################################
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
        raise ValueError("Unknown mode")


#############################################
# Training
#############################################
def evaluate(model, loader):
    model.eval()

    preds = []
    labels = []

    with torch.no_grad():
        for x, mask, y in loader:
            x = x.float().to(DEVICE)
            mask = mask.float().to(DEVICE)
            y = y.to(DEVICE)

            logits = model(x, mask)
            pred = torch.argmax(logits, dim=1)

            preds.extend(pred.cpu().tolist())
            labels.extend(y.cpu().tolist())

    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary"
    )
    report = classification_report(labels, preds, target_names=['Human', 'AI'], digits=6)

    return acc, precision, recall, f1, report


def train(model, train_loader, val_loader, epochs=30):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    best_val = 0

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for x, mask, y in train_loader:
            x = x.float().to(DEVICE)
            mask = mask.float().to(DEVICE)
            y = y.to(DEVICE)

            optimizer.zero_grad()
            logits = model(x, mask)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        val_acc, val_pre, val_rec, val_f1, _ = evaluate(model, val_loader)

        print(
            f"Epoch {epoch+1}: "
            f"loss={total_loss:.4f}, val_acc={val_acc:.4f}, val_pre={val_pre:.4f}, val_rec={val_rec:.4f}, val_f1={val_f1:.4f}"
        )

        if val_acc > best_val:
            best_val = val_acc
            torch.save(model.state_dict(), "best_model_doc_level.pt")
            print("Best model saved.")


#############################################
# Main
#############################################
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

    dataset = load_feature_files(
        "./dataset/m4gt/feature",
        args.domains,
        args.models
    )

    '''
    total = len(dataset)
    train_size = int(total * 0.7)
    val_size = int(total * 0.1)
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


    test_acc, p, r, f1, report = evaluate(model, test_loader)

    print("\n===== TEST RESULT =====")
    print(f"Accuracy : {test_acc:.4f}")
    print(f"Precision: {p:.4f}")
    print(f"Recall   : {r:.4f}")
    print(f"F1-score : {f1:.4f}")
    print(report)

    end_time = time.perf_counter()
    elapsed = end_time - start_time
    print("\n===== Runtime =====")
    hours = int(elapsed // 3600)
    minutes = int((elapsed % 3600) // 60)
    seconds = elapsed % 60
    print(f"Total Runtime: {hours}h {minutes}m {seconds:.2f}s")


if __name__ == "__main__":
    main()