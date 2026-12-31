#!/usr/bin/env python3
"""
Phase 8 Training & Domain Adaptation Script for CNN + LSTM Hybrid (Champion Architecture).

Intended to run ONLY once custom AKIRA dual-ESP32 subject sessions are collected into:
    aiModels/datasets/raw/AKIRA/*.csv

Workflow:
1. Ingests collected AKIRA CSVs via AkiraDatasetLoader (per-row metadata, component filter).
2. Runs unified DSP pipeline (20 Hz Butterworth low-pass -> 100.0 Hz resampling -> (N, 200, 6) windows).
3. Performs strict StratifiedGroupKFold subject-independent splits (zero subject leakage).
4. Trains/fine-tunes CNN_LSTMNet with class-balanced CrossEntropyLoss (optionally warm-starting from
   Phase 4 best_dl_model.pt conv layers), validates via Macro-F1 checkpointing, evaluates held-out
   AKIRA test subjects, saves best_dl_model.pt + dl_norm_stats.json, and exports rehab_cnn_lstm.onnx.
"""

import argparse
import copy
import json
import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

AI_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if AI_DIR not in sys.path:
    sys.path.insert(0, AI_DIR)

from src.models.evaluate_dl_models import CNN_LSTMNet
from src.models.export_onnx import NormalizedCnnLstmOnnx
from src.preprocessing.akira_loader import AkiraDatasetLoader
from src.preprocessing.pipeline import PreprocessingPipeline


def build_subject_splits(X_raw: np.ndarray, meta: pd.DataFrame, labels: np.ndarray):
    """Creates subject-independent Train / Val / Test splits with zero subject overlap."""
    subjects = meta["subject_id"].astype(str).values
    unique_subjs = np.unique(subjects)
    if len(unique_subjs) < 3:
        raise ValueError(
            f"Phase 8 requires >= 3 distinct AKIRA subjects for leak-free Train/Val/Test split (found {len(unique_subjs)})."
        )

    splitter_te = StratifiedGroupKFold(n_splits=min(5, len(unique_subjs)))
    tr_val_idx, te_idx = next(splitter_te.split(X_raw, labels, groups=subjects))

    subjs_tv = subjects[tr_val_idx]
    unique_tv = np.unique(subjs_tv)
    splitter_va = StratifiedGroupKFold(n_splits=min(4, max(2, len(unique_tv))))
    tr_rel, va_rel = next(splitter_va.split(X_raw[tr_val_idx], labels[tr_val_idx], groups=subjs_tv))

    return tr_val_idx[tr_rel], tr_val_idx[va_rel], te_idx


def train_phase8_cnn_lstm(
    raw_dir: str,
    target_component: str = "ANKLE",
    target_sensor_id: str = "tibia",
    epochs: int = 25,
    batch_size: int = 128,
    lr: float = 1e-3,
    pretrained_ckpt: str | None = None,
    output_prefix: str = "phase8",
):
    loader = AkiraDatasetLoader(raw_data_path=raw_dir, target_component=target_component)
    pipeline = PreprocessingPipeline(loader, target_fs=100.0)
    feats_df, X_raw = pipeline.run()
    if feats_df.empty or len(X_raw) == 0:
        raise RuntimeError(f"No valid {target_component} windows extracted from {raw_dir}.")

    if target_sensor_id and "sensor_id" in feats_df.columns:
        mask = feats_df["sensor_id"].astype(str).str.lower() == target_sensor_id.lower()
        if mask.any():
            feats_df = feats_df.loc[mask].reset_index(drop=True)
            X_raw = X_raw[mask.values]

    meta_cols = [c for c in ["subject_id", "session_id", "trial_id", "sensor_id", "activity"] if c in feats_df.columns]
    meta = feats_df[meta_cols].copy()
    le = LabelEncoder()
    y_all = le.fit_transform(meta["activity"].astype(str).values)
    classes = list(le.classes_)

    tr_idx, va_idx, te_idx = build_subject_splits(X_raw.astype(np.float32), meta, y_all)
    X_tr_raw, y_tr = X_raw[tr_idx].astype(np.float32), y_all[tr_idx]
    X_va_raw, y_va = X_raw[va_idx].astype(np.float32), y_all[va_idx]
    X_te_raw, y_te = X_raw[te_idx].astype(np.float32), y_all[te_idx]

    mean = X_tr_raw.mean(axis=(0, 1), keepdims=True)
    std = np.where(X_tr_raw.std(axis=(0, 1), keepdims=True) > 1e-6, X_tr_raw.std(axis=(0, 1), keepdims=True), 1.0)

    X_tr = np.transpose((X_tr_raw - mean) / std, (0, 2, 1))
    X_va = np.transpose((X_va_raw - mean) / std, (0, 2, 1))
    X_te = np.transpose((X_te_raw - mean) / std, (0, 2, 1))

    model = CNN_LSTMNet(num_classes=len(classes))
    if pretrained_ckpt and os.path.exists(pretrained_ckpt):
        state = torch.load(pretrained_ckpt, map_location="cpu", weights_only=True)
        model_dict = model.state_dict()
        # Transfer compatible CNN+LSTM backbone weights (re-initializing head when class count changes)
        transfer = {k: v for k, v in state.items() if k in model_dict and v.shape == model_dict[k].shape}
        model_dict.update(transfer)
        model.load_state_dict(model_dict)
        print(f"Warm-started {len(transfer)}/{len(model_dict)} tensors from {pretrained_ckpt}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    cw = compute_class_weight("balanced", classes=np.arange(len(classes)), y=y_tr)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=device))
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loader_tr = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr).long()), batch_size=batch_size, shuffle=True)

    best_val_f1 = -1.0
    best_weights = copy.deepcopy(model.state_dict())
    for _ in range(epochs):
        model.train()
        for xb, yb in loader_tr:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        val_preds = []
        with torch.no_grad():
            for i in range(0, len(X_va), 256):
                val_preds.append(model(torch.from_numpy(X_va[i : i + 256]).to(device)).argmax(dim=1).cpu().numpy())
        _, _, vf1, _ = precision_recall_fscore_support(y_va, np.concatenate(val_preds), average="macro", zero_division=0)
        if vf1 > best_val_f1:
            best_val_f1 = vf1
            best_weights = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_weights)
    model.to("cpu").eval()
    with torch.no_grad():
        y_pred = model(torch.from_numpy(X_te)).argmax(dim=1).numpy()

    acc = accuracy_score(y_te, y_pred)
    bal_acc = balanced_accuracy_score(y_te, y_pred)
    _, _, f1, _ = precision_recall_fscore_support(y_te, y_pred, average="macro", zero_division=0)
    print(f"Phase 8 Test Accuracy={acc*100:.2f}%, BalAcc={bal_acc*100:.2f}%, Macro-F1={f1*100:.2f}%")
    print(classification_report(y_te, y_pred, target_names=classes, zero_division=0))

    rec_dir = os.path.join(AI_DIR, "models", "recognition")
    mobile_dir = os.path.join(AI_DIR, "models", "mobile")
    os.makedirs(rec_dir, exist_ok=True)
    os.makedirs(mobile_dir, exist_ok=True)

    ckpt_out = os.path.join(rec_dir, f"{output_prefix}_cnn_lstm.pt")
    torch.save(model.state_dict(), ckpt_out)
    stats_out = os.path.join(rec_dir, f"{output_prefix}_dl_norm_stats.json")
    stats = {
        "channels": ["ax", "ay", "az", "gx", "gy", "gz"],
        "channel_mean": mean.squeeze().astype(float).tolist(),
        "channel_std": std.squeeze().astype(float).tolist(),
        "classes": classes,
        "seq_len": int(X_tr_raw.shape[1]),
        "in_channels": int(X_tr_raw.shape[2]),
        "best_model_name": "CNN + LSTM Hybrid (Phase 8)",
    }
    with open(stats_out, "w") as f:
        json.dump(stats, f, indent=2)

    onnx_out = os.path.join(mobile_dir, f"{output_prefix}_rehab_cnn_lstm.onnx")
    wrapper = NormalizedCnnLstmOnnx(model, stats["channel_mean"], stats["channel_std"]).eval()
    torch.onnx.export(
        wrapper,
        torch.randn(1, stats["in_channels"], stats["seq_len"]),
        onnx_out,
        input_names=["float_input"],
        output_names=["probabilities"],
        dynamic_axes={"float_input": {0: "batch"}, "probabilities": {0: "batch"}},
        opset_version=14,
        dynamo=False,
    )
    print(f"Saved {ckpt_out}, {stats_out}, and {onnx_out}")


def main():
    parser = argparse.ArgumentParser(description="Train/Fine-Tune CNN + LSTM Hybrid on collected AKIRA dual-ESP32 data (Phase 8).")
    parser.add_argument("--raw-dir", default=os.path.join(AI_DIR, "datasets", "raw", "AKIRA"))
    parser.add_argument("--component", default="ANKLE")
    parser.add_argument("--sensor", default="tibia")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--pretrained", default=os.path.join(AI_DIR, "models", "recognition", "best_dl_model.pt"))
    parser.add_argument("--output-prefix", default="phase8")
    args = parser.parse_args()
    train_phase8_cnn_lstm(
        raw_dir=args.raw_dir,
        target_component=args.component,
        target_sensor_id=args.sensor,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        pretrained_ckpt=args.pretrained,
        output_prefix=args.output_prefix,
    )


if __name__ == "__main__":
    main()

