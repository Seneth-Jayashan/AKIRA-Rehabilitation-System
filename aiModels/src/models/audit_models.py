import os
import sys
import json
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)

AI_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if AI_DIR not in sys.path:
    sys.path.insert(0, AI_DIR)


def run_audit():
    print("=== Phase 4 & 5 Audit: Multi-Subject Unseen Test Validation ===")

    data_dir = os.path.join(AI_DIR, "datasets", "ml_ready")
    X_test = pd.read_csv(os.path.join(data_dir, "X_test.csv")).fillna(0.0)
    y_test = pd.read_csv(os.path.join(data_dir, "y_test.csv")).squeeze()
    meta_test = pd.read_csv(os.path.join(data_dir, "meta_test.csv"))

    rec_dir = os.path.join(AI_DIR, "models", "recognition")
    model_path = os.path.join(rec_dir, "best_xgboost.pkl")
    le_path = os.path.join(rec_dir, "label_encoder.pkl")

    if not os.path.exists(model_path) or not os.path.exists(le_path):
        raise FileNotFoundError(f"Missing {model_path}. Run hyperparameter_tuning.py first.")

    model = joblib.load(model_path)
    le = joblib.load(le_path)

    y_test_encoded = le.transform(y_test)
    class_names = list(le.classes_)

    model_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    start_time = time.perf_counter()
    y_pred = model.predict(X_test)
    inference_time = time.perf_counter() - start_time
    avg_latency_ms = (inference_time / len(X_test)) * 1000.0

    acc = accuracy_score(y_test_encoded, y_pred)
    bal_acc = balanced_accuracy_score(y_test_encoded, y_pred)
    _, _, f1_macro, _ = precision_recall_fscore_support(y_test_encoded, y_pred, average="macro", zero_division=0)
    _, _, f1_weighted, _ = precision_recall_fscore_support(y_test_encoded, y_pred, average="weighted", zero_division=0)

    print(f"Model Size        : {model_size_mb:.2f} MB")
    print(f"Inference Latency : {avg_latency_ms:.4f} ms / sample ({len(X_test)} windows)")
    print(f"Accuracy          : {acc * 100:.2f}%")
    print(f"Balanced Accuracy : {bal_acc * 100:.2f}%")
    print(f"Macro-F1          : {f1_macro * 100:.2f}%")
    print(f"Weighted-F1       : {f1_weighted * 100:.2f}%")

    prec_none, rec_none, f1_none, sup_none = precision_recall_fscore_support(
        y_test_encoded, y_pred, average=None, zero_division=0
    )
    per_class = []
    print("\n--- Per-Class Metrics ---")
    for i, cls in enumerate(class_names):
        print(f"  {cls:18s}: Prec={prec_none[i]*100:5.2f}%, Rec={rec_none[i]*100:5.2f}%, F1={f1_none[i]*100:5.2f}% (n={int(sup_none[i])})")
        per_class.append({
            "class": cls,
            "precision": round(float(prec_none[i]), 4),
            "recall": round(float(rec_none[i]), 4),
            "f1": round(float(f1_none[i]), 4),
            "support": int(sup_none[i]),
        })

    print("\nDetailed Classification Report:")
    print(classification_report(y_test_encoded, y_pred, target_names=class_names, zero_division=0))

    meta_test["unique_subject_id"] = meta_test["dataset_name"].astype(str) + "_" + meta_test["subject_id"].astype(str)
    subjects = sorted(meta_test["unique_subject_id"].unique().tolist())

    subject_accs = []
    subject_f1s = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for subj in subjects:
            idx = meta_test.index[meta_test["unique_subject_id"] == subj].tolist()
            if idx:
                s_acc = accuracy_score(y_test_encoded[idx], y_pred[idx])
                _, _, s_f1, _ = precision_recall_fscore_support(
                    y_test_encoded[idx], y_pred[idx], average="macro", zero_division=0
                )
                subject_accs.append(float(s_acc))
                subject_f1s.append(float(s_f1))

    mean_acc, std_acc = float(np.mean(subject_accs)), float(np.std(subject_accs))
    mean_f1, std_f1 = float(np.mean(subject_f1s)), float(np.std(subject_f1s))
    print(f"\n--- Subject-Level Variance ({len(subjects)} Unseen Test Subjects: {subjects}) ---")
    print(f"Mean Subject Accuracy : {mean_acc*100:.2f}% ± {std_acc*100:.2f}%")
    print(f"Mean Subject Macro-F1 : {mean_f1*100:.2f}% ± {std_f1*100:.2f}%")

    out_dir = os.path.join(AI_DIR, "documentation", "audit_results")
    os.makedirs(out_dir, exist_ok=True)
    cm = confusion_matrix(y_test_encoded, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.title("Confusion Matrix - Optimized XGBoost (Multi-Subject Audit)")
    plt.tight_layout()
    cm_path = os.path.join(out_dir, "confusion_matrix_audited.png")
    plt.savefig(cm_path)
    plt.close()

    results_dir = os.path.join(AI_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "audit_summary.json"), "w") as f:
        json.dump(
            {
                "test_samples": int(len(X_test)),
                "test_subjects": subjects,
                "model_size_mb": round(model_size_mb, 3),
                "avg_latency_ms": round(avg_latency_ms, 5),
                "accuracy": round(float(acc), 4),
                "balanced_accuracy": round(float(bal_acc), 4),
                "macro_f1": round(float(f1_macro), 4),
                "weighted_f1": round(float(f1_weighted), 4),
                "subject_mean_acc": round(mean_acc, 4),
                "subject_std_acc": round(std_acc, 4),
                "subject_mean_macro_f1": round(mean_f1, 4),
                "subject_std_macro_f1": round(std_f1, 4),
                "per_class": per_class,
            },
            f,
            indent=2,
        )
    print(f"Audit complete. Confusion matrix saved to {cm_path}")


if __name__ == "__main__":
    run_audit()
