import os
import sys
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)
from xgboost import XGBClassifier

AI_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if AI_DIR not in sys.path:
    sys.path.insert(0, AI_DIR)


def load_data(data_dir=None):
    data_dir = data_dir or os.path.join(AI_DIR, "datasets", "ml_ready")
    X_train = pd.read_csv(os.path.join(data_dir, "X_train.csv")).fillna(0.0)
    y_train = pd.read_csv(os.path.join(data_dir, "y_train.csv")).squeeze()
    X_test = pd.read_csv(os.path.join(data_dir, "X_test.csv")).fillna(0.0)
    y_test = pd.read_csv(os.path.join(data_dir, "y_test.csv")).squeeze()
    return X_train, y_train, X_test, y_test


def evaluate_model(model, name, X_train, y_train, X_test, y_test, class_names, sample_weight=None):
    print(f"\n{'='*45}")
    print(f"Evaluating Track A Model: {name}")
    print(f"{'='*45}")

    start_time = time.perf_counter()
    if sample_weight is not None:
        model.fit(X_train, y_train, sample_weight=sample_weight)
    else:
        model.fit(X_train, y_train)
    train_time = time.perf_counter() - start_time

    start_time = time.perf_counter()
    y_pred = model.predict(X_test)
    inference_time = time.perf_counter() - start_time

    acc = accuracy_score(y_test, y_pred)
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="macro", zero_division=0)

    print(f"Training Time     : {train_time:.2f} s")
    print(f"Inference Time    : {inference_time:.4f} s ({inference_time / len(X_test) * 1000:.4f} ms/sample)")
    print(f"Accuracy          : {acc * 100:.2f}%")
    print(f"Balanced Accuracy : {bal_acc * 100:.2f}%")
    print(f"Macro F1-Score    : {f1 * 100:.2f}%")
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names, zero_division=0))

    results_dir = os.path.join(AI_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.title(f"Confusion Matrix - {name}")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, f"confusion_matrix_{name.replace(' ', '_').lower()}.png"))
    plt.close()

    return model, {
        "Model": name,
        "Track": "Track A (Engineered Features)",
        "Accuracy": round(acc, 4),
        "Balanced_Accuracy": round(bal_acc, 4),
        "Macro_F1": round(f1, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "Train_Time": round(train_time, 4),
        "Inference_Time": round(inference_time, 4),
        "Latency_ms": round((inference_time / len(X_test)) * 1000.0, 4),
    }


def run_track_a():
    X_train, y_train, X_test, y_test = load_data()

    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_test_enc = le.transform(y_test)
    class_names = list(le.classes_)

    sample_weights = compute_sample_weight("balanced", y_train_enc)

    specs = [
        (
            "Random Forest (Baseline)",
            RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=42, n_jobs=-1),
            None,
        ),
        (
            "Logistic Regression (Scaled)",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
            ]),
            None,
        ),
        (
            "XGBoost",
            XGBClassifier(n_estimators=150, max_depth=6, learning_rate=0.1, random_state=42, n_jobs=-1, eval_metric="mlogloss"),
            sample_weights,
        ),
    ]

    summary_rows = []
    best_f1 = -1.0
    best_model = None
    best_name = ""

    for name, model, sw in specs:
        trained_model, row = evaluate_model(model, name, X_train, y_train_enc, X_test, y_test_enc, class_names, sample_weight=sw)
        summary_rows.append(row)
        if row["Macro_F1"] > best_f1:
            best_f1 = row["Macro_F1"]
            best_model = trained_model
            best_name = name

    # Overwrite cleanly so repeated runs don't append duplicate rows
    results_dir = os.path.join(AI_DIR, "results")
    summary_path = os.path.join(results_dir, "results_summary.csv")
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)

    print(f"\nBest Track A Model: {best_name} (Macro-F1: {best_f1 * 100:.2f}%)")

    models_dir = os.path.join(AI_DIR, "models")
    rec_dir = os.path.join(models_dir, "recognition")
    os.makedirs(rec_dir, exist_ok=True)
    joblib.dump(best_model, os.path.join(models_dir, "track_a_best_xgboost.pkl"))
    joblib.dump(best_model, os.path.join(rec_dir, "track_a_best_xgboost.pkl"))
    joblib.dump(le, os.path.join(models_dir, "label_encoder.pkl"))
    joblib.dump(le, os.path.join(rec_dir, "label_encoder.pkl"))


if __name__ == "__main__":
    run_track_a()
