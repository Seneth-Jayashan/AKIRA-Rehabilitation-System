import os
import sys
import copy
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

AI_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if AI_DIR not in sys.path:
    sys.path.insert(0, AI_DIR)


class Conv1DNet(nn.Module):
    def __init__(self, num_classes, in_channels=6):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, 64, kernel_size=5, stride=1, padding=2)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=5, stride=1, padding=2)
        self.bn2 = nn.BatchNorm1d(128)
        self.gap = nn.AdaptiveAvgPool1d(1)  # Dynamic length agnostic
        self.dropout = nn.Dropout(0.4)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        x = self.gap(x).squeeze(-1)
        x = self.dropout(x)
        return self.fc(x)


class LSTMNet(nn.Module):
    def __init__(self, num_classes, input_size=6, hidden_size=128, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.3)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class CNN_LSTMNet(nn.Module):
    def __init__(self, num_classes, in_channels=6, hidden_size=128):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, 64, kernel_size=5, stride=1, padding=2)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=5, stride=1, padding=2)
        self.bn2 = nn.BatchNorm1d(128)
        self.lstm = nn.LSTM(128, hidden_size, num_layers=2, batch_first=True, dropout=0.3)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        x = x.permute(0, 2, 1)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class TransformerNet(nn.Module):
    def __init__(self, num_classes, input_size=6, d_model=64, nhead=4, num_layers=2, seq_len=200):
        super().__init__()
        self.embedding = nn.Linear(input_size, d_model)
        self.pos_encoding = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=128, batch_first=True, dropout=0.3
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x):
        T = x.size(1)
        x = self.embedding(x) + self.pos_encoding[:, :T, :]
        x = self.transformer_encoder(x)
        return self.fc(x.mean(dim=1))


def load_data(data_dir=None):
    data_dir = data_dir or os.path.join(AI_DIR, "datasets", "ml_ready")
    X_train = np.load(os.path.join(data_dir, "raw_train.npy")).astype(np.float32)
    X_val = np.load(os.path.join(data_dir, "raw_val.npy")).astype(np.float32)
    X_test = np.load(os.path.join(data_dir, "raw_test.npy")).astype(np.float32)

    y_train_df = pd.read_csv(os.path.join(data_dir, "y_train.csv")).squeeze()
    y_val_df = pd.read_csv(os.path.join(data_dir, "y_val.csv")).squeeze()
    y_test_df = pd.read_csv(os.path.join(data_dir, "y_test.csv")).squeeze()

    le = LabelEncoder()
    y_train = le.fit_transform(y_train_df)
    y_val = le.transform(y_val_df)
    y_test = le.transform(y_test_df)

    # Channel-wise standardization fitted ONLY on X_train (zero val/test leakage)
    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std = X_train.std(axis=(0, 1), keepdims=True)
    std = np.where(std > 1e-6, std, 1.0)

    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    norm_stats = {
        "channels": ["ax", "ay", "az", "gx", "gy", "gz"],
        "channel_mean": mean.squeeze().astype(float).tolist(),
        "channel_std": std.squeeze().astype(float).tolist(),
        "classes": list(le.classes_),
        "seq_len": int(X_train.shape[1]),
        "in_channels": int(X_train.shape[2]),
    }

    return X_train, y_train, X_val, y_val, X_test, y_test, list(le.classes_), norm_stats


def train_and_evaluate(
    model,
    model_name,
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    classes,
    class_weights_tensor,
    epochs=15,
    is_cnn=False,
    cm_filename=None,
):
    print(f"\n{'='*45}")
    print(f"Evaluating Track B Model: {model_name}")
    print(f"{'='*45}")

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    X_tr_in = np.transpose(X_train, (0, 2, 1)) if is_cnn else X_train
    X_va_in = np.transpose(X_val, (0, 2, 1)) if is_cnn else X_val
    X_te_in = np.transpose(X_test, (0, 2, 1)) if is_cnn else X_test

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_in), torch.from_numpy(y_train).long()),
        batch_size=256,
        shuffle=True,
    )

    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor.to(device))
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_val_f1 = -1.0
    best_weights = copy.deepcopy(model.state_dict())

    start_time = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        # Validation checkpointing on independent X_val
        model.eval()
        val_preds = []
        with torch.no_grad():
            for i in range(0, len(X_va_in), 512):
                xb = torch.from_numpy(X_va_in[i : i + 512]).to(device)
                _, preds = torch.max(model(xb), 1)
                val_preds.append(preds.cpu().numpy())
        val_preds = np.concatenate(val_preds)
        _, _, val_f1, _ = precision_recall_fscore_support(y_val, val_preds, average="macro", zero_division=0)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_weights = copy.deepcopy(model.state_dict())

    train_time = time.perf_counter() - start_time
    model.load_state_dict(best_weights)
    model.eval()

    start_time = time.perf_counter()
    test_preds = []
    with torch.no_grad():
        for i in range(0, len(X_te_in), 512):
            xb = torch.from_numpy(X_te_in[i : i + 512]).to(device)
            _, preds = torch.max(model(xb), 1)
            test_preds.append(preds.cpu().numpy())
    y_pred = np.concatenate(test_preds)
    inference_time = time.perf_counter() - start_time

    acc = accuracy_score(y_test, y_pred)
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="macro", zero_division=0)

    print(f"Best Val Macro-F1 : {best_val_f1 * 100:.2f}%")
    print(f"Training Time     : {train_time:.2f} s")
    print(f"Inference Time    : {inference_time:.4f} s ({inference_time / len(X_test) * 1000:.4f} ms/sample)")
    print(f"Test Accuracy     : {acc * 100:.2f}%")
    print(f"Test Bal Accuracy : {bal_acc * 100:.2f}%")
    print(f"Test Macro F1     : {f1 * 100:.2f}%")
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred, target_names=classes, zero_division=0))

    results_dir = os.path.join(AI_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()
    fname = cm_filename or f"confusion_matrix_{model_name.replace(' ', '_').lower()}.png"
    plt.savefig(os.path.join(results_dir, fname))
    plt.close()

    return model, {
        "Model": model_name,
        "Track": "Track B (Raw Sequence Tensors)",
        "Accuracy": round(acc, 4),
        "Balanced_Accuracy": round(bal_acc, 4),
        "Macro_F1": round(f1, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "Train_Time": round(train_time, 4),
        "Inference_Time": round(inference_time, 4),
        "Latency_ms": round((inference_time / len(X_test)) * 1000.0, 4),
    }


def run_track_b():
    print("Loading 3D Tensors for Track B...")
    X_train, y_train, X_val, y_val, X_test, y_test, classes, norm_stats = load_data()
    print(f"Train={X_train.shape}, Val={X_val.shape}, Test={X_test.shape}")
    num_classes = len(classes)
    seq_len = X_train.shape[1]

    cw = compute_class_weight("balanced", classes=np.arange(num_classes), y=y_train)
    cw_tensor = torch.tensor(cw, dtype=torch.float32)

    specs = [
        ("1D CNN", Conv1DNet(num_classes=num_classes), True, "confusion_matrix_1d_cnn.png", 12),
        ("LSTM", LSTMNet(num_classes=num_classes), False, "confusion_matrix_lstm.png", 8),
        ("CNN + LSTM Hybrid", CNN_LSTMNet(num_classes=num_classes), True, "confusion_matrix_cnn_lstm.png", 8),
        ("Transformer", TransformerNet(num_classes=num_classes, seq_len=seq_len), False, "confusion_matrix_transformer.png", 8),
    ]

    dl_rows = []
    best_dl_f1 = -1.0
    best_dl_name = None
    best_dl_model = None

    for name, model, is_cnn, cm_file, epochs in specs:
        trained_m, row = train_and_evaluate(
            model, name, X_train, y_train, X_val, y_val, X_test, y_test,
            classes, cw_tensor, epochs=epochs, is_cnn=is_cnn, cm_filename=cm_file,
        )
        dl_rows.append(row)
        if row["Macro_F1"] > best_dl_f1:
            best_dl_f1 = row["Macro_F1"]
            best_dl_name = name
            best_dl_model = trained_m

    results_dir = os.path.join(AI_DIR, "results")
    summary_path = os.path.join(results_dir, "results_summary.csv")
    if os.path.exists(summary_path):
        existing = pd.read_csv(summary_path)
        existing = existing[~existing["Model"].isin([r["Model"] for r in dl_rows])]
        combined = pd.concat([existing, pd.DataFrame(dl_rows)], ignore_index=True)
    else:
        combined = pd.DataFrame(dl_rows)
    combined.to_csv(summary_path, index=False)

    if best_dl_model is not None:
        rec_dir = os.path.join(AI_DIR, "models", "recognition")
        os.makedirs(rec_dir, exist_ok=True)
        torch.save(best_dl_model.state_dict(), os.path.join(rec_dir, "best_dl_model.pt"))
        norm_stats["best_model_name"] = best_dl_name
        with open(os.path.join(rec_dir, "dl_norm_stats.json"), "w") as f:
            json.dump(norm_stats, f, indent=2)


if __name__ == "__main__":
    run_track_b()
