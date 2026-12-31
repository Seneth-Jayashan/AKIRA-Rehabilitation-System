import os
import sys
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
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
    X_val = pd.read_csv(os.path.join(data_dir, "X_val.csv")).fillna(0.0)
    X_test = pd.read_csv(os.path.join(data_dir, "X_test.csv")).fillna(0.0)

    y_train = pd.read_csv(os.path.join(data_dir, "y_train.csv")).squeeze()
    y_val = pd.read_csv(os.path.join(data_dir, "y_val.csv")).squeeze()
    y_test = pd.read_csv(os.path.join(data_dir, "y_test.csv")).squeeze()

    meta_train = pd.read_csv(os.path.join(data_dir, "meta_train.csv"))
    groups_train = meta_train["dataset_name"].astype(str) + "_" + meta_train["subject_id"].astype(str)
    return X_train, y_train, groups_train, X_val, y_val, X_test, y_test


def tune_random_forest(X_train, y_train, groups_train, X_val, y_val, X_test, y_test):
    print("\n" + "=" * 45)
    print("Tuning Model: Random Forest (StratifiedGroupKFold)")
    print("=" * 45)

    param_dist = {
        "n_estimators": [120, 200, 250],
        "max_depth": [None, 15, 25],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "bootstrap": [True, False],
    }

    rf = RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1)
    n_splits = min(3, groups_train.nunique())
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)

    search = RandomizedSearchCV(
        rf,
        param_distributions=param_dist,
        n_iter=6,
        scoring="f1_macro",
        cv=cv,
        verbose=2,
        random_state=42,
        n_jobs=1,
    )

    t0 = time.perf_counter()
    search.fit(X_train, y_train, groups=groups_train)
    tune_time = time.perf_counter() - t0

    best_rf = search.best_estimator_
    val_pred = best_rf.predict(X_val)
    val_f1 = f1_score(y_val, val_pred, average="macro", zero_division=0)

    t_inf = time.perf_counter()
    test_pred = best_rf.predict(X_test)
    inf_time = time.perf_counter() - t_inf

    acc = accuracy_score(y_test, test_pred)
    bal_acc = balanced_accuracy_score(y_test, test_pred)
    f1 = f1_score(y_test, test_pred, average="macro", zero_division=0)

    print(f"Best Params     : {search.best_params_}")
    print(f"CV Macro-F1     : {search.best_score_ * 100:.2f}% | Val Macro-F1: {val_f1 * 100:.2f}%")
    print(f"Test Accuracy   : {acc * 100:.2f}% | Bal Acc: {bal_acc * 100:.2f}% | Test Macro-F1: {f1 * 100:.2f}%")
    print(f"Tuning Time     : {tune_time:.2f} s | Test Inf Time: {inf_time:.4f} s")

    return best_rf, acc, bal_acc, f1, tune_time, inf_time


def tune_xgboost(X_train, y_train_enc, groups_train, X_val, y_val_enc, X_test, y_test_enc, class_names):
    print("\n" + "=" * 45)
    print("Tuning Model: XGBoost (StratifiedGroupKFold)")
    print("=" * 45)

    param_dist = {
        "n_estimators": [120, 200, 300],
        "max_depth": [4, 6, 8],
        "learning_rate": [0.05, 0.1, 0.15],
        "subsample": [0.75, 0.85, 1.0],
        "colsample_bytree": [0.7, 0.85, 1.0],
        "min_child_weight": [1, 3, 5],
    }

    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train_enc)
    xgb = XGBClassifier(
        random_state=42, n_jobs=-1, objective="multi:softprob", eval_metric="mlogloss", tree_method="hist"
    )
    n_splits = min(3, groups_train.nunique())
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)

    search = RandomizedSearchCV(
        xgb,
        param_distributions=param_dist,
        n_iter=8,
        scoring="f1_macro",
        cv=cv,
        verbose=2,
        random_state=42,
        n_jobs=1,
    )

    t0 = time.perf_counter()
    search.fit(X_train, y_train_enc, groups=groups_train, sample_weight=sample_weights)
    tune_time = time.perf_counter() - t0

    best_xgb = search.best_estimator_
    val_pred = best_xgb.predict(X_val)
    val_f1 = f1_score(y_val_enc, val_pred, average="macro", zero_division=0)

    t_inf = time.perf_counter()
    test_pred = best_xgb.predict(X_test)
    inf_time = time.perf_counter() - t_inf

    acc = accuracy_score(y_test_enc, test_pred)
    bal_acc = balanced_accuracy_score(y_test_enc, test_pred)
    f1 = f1_score(y_test_enc, test_pred, average="macro", zero_division=0)

    print(f"Best Params     : {search.best_params_}")
    print(f"CV Macro-F1     : {search.best_score_ * 100:.2f}% | Val Macro-F1: {val_f1 * 100:.2f}%")
    print(f"Test Accuracy   : {acc * 100:.2f}% | Bal Acc: {bal_acc * 100:.2f}% | Test Macro-F1: {f1 * 100:.2f}%")
    print(f"Tuning Time     : {tune_time:.2f} s | Test Inf Time: {inf_time:.4f} s")
    print("\nXGBoost Detailed Classification Report:")
    print(classification_report(y_test_enc, test_pred, target_names=class_names, zero_division=0))

    results_dir = os.path.join(AI_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)
    cm = confusion_matrix(y_test_enc, test_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.title("Confusion Matrix - XGBoost (Optimized)")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "confusion_matrix_xgboost.png"))
    plt.close()

    return best_xgb, acc, bal_acc, f1, tune_time, inf_time


def run_tuning():
    X_train, y_train, groups_train, X_val, y_val, X_test, y_test = load_data()

    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_val_enc = le.transform(y_val)
    y_test_enc = le.transform(y_test)
    class_names = list(le.classes_)

    best_rf, rf_acc, rf_bacc, rf_f1, rf_tune_t, rf_inf_t = tune_random_forest(
        X_train, y_train, groups_train, X_val, y_val, X_test, y_test
    )
    best_xgb, xgb_acc, xgb_bacc, xgb_f1, xgb_tune_t, xgb_inf_t = tune_xgboost(
        X_train, y_train_enc, groups_train, X_val, y_val_enc, X_test, y_test_enc, class_names
    )

    # Keep models/recognition/, models/optimized/, and models/ synchronized
    for folder in [
        os.path.join(AI_DIR, "models", "recognition"),
        os.path.join(AI_DIR, "models", "optimized"),
    ]:
        os.makedirs(folder, exist_ok=True)
        joblib.dump(best_rf, os.path.join(folder, "best_random_forest.pkl"))
        joblib.dump(best_xgb, os.path.join(folder, "best_xgboost.pkl"))
        joblib.dump(le, os.path.join(folder, "label_encoder.pkl"))
    joblib.dump(le, os.path.join(AI_DIR, "models", "label_encoder.pkl"))

    # Update results_summary.csv with tuned XGBoost & tuned RF metrics
    results_dir = os.path.join(AI_DIR, "results")
    summary_path = os.path.join(results_dir, "results_summary.csv")
    opt_rows = [
        {
            "Model": "XGBoost (Optimized)",
            "Track": "Track A (Engineered Features)",
            "Accuracy": round(xgb_acc, 4),
            "Balanced_Accuracy": round(xgb_bacc, 4),
            "Macro_F1": round(xgb_f1, 4),
            "Precision": 0.0,
            "Recall": 0.0,
            "Train_Time": round(xgb_tune_t, 4),
            "Inference_Time": round(xgb_inf_t, 4),
            "Latency_ms": round((xgb_inf_t / len(X_test)) * 1000.0, 4),
        },
        {
            "Model": "Random Forest (Optimized)",
            "Track": "Track A (Engineered Features)",
            "Accuracy": round(rf_acc, 4),
            "Balanced_Accuracy": round(rf_bacc, 4),
            "Macro_F1": round(rf_f1, 4),
            "Precision": 0.0,
            "Recall": 0.0,
            "Train_Time": round(rf_tune_t, 4),
            "Inference_Time": round(rf_inf_t, 4),
            "Latency_ms": round((rf_inf_t / len(X_test)) * 1000.0, 4),
        },
    ]
    # Compute macro prec/recall accurately
    xgb_pred = best_xgb.predict(X_test)
    p_x, r_x, _, _ = precision_recall_fscore_support(y_test_enc, xgb_pred, average="macro", zero_division=0)
    opt_rows[0]["Precision"] = round(p_x, 4)
    opt_rows[0]["Recall"] = round(r_x, 4)

    rf_pred = best_rf.predict(X_test)
    p_r, r_r, _, _ = precision_recall_fscore_support(y_test, rf_pred, average="macro", zero_division=0)
    opt_rows[1]["Precision"] = round(p_r, 4)
    opt_rows[1]["Recall"] = round(r_r, 4)

    if os.path.exists(summary_path):
        existing = pd.read_csv(summary_path)
        existing = existing[~existing["Model"].isin([r["Model"] for r in opt_rows])]
        pd.concat([existing, pd.DataFrame(opt_rows)], ignore_index=True).to_csv(summary_path, index=False)
    else:
        pd.DataFrame(opt_rows).to_csv(summary_path, index=False)

    print("\nOptimized recognition models synchronized to models/recognition/ and models/optimized/.")


if __name__ == "__main__":
    run_tuning()
