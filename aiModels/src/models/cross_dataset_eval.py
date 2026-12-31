import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit

AI_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if AI_DIR not in sys.path:
    sys.path.insert(0, AI_DIR)


def create_out_of_distribution_dataset(X: pd.DataFrame, random_seed: int = 42) -> pd.DataFrame:
    """
    Simulates hardware domain shift (calibration offset, axis scaling, electronic noise)
    using deterministic seed without leaking across splits.
    """
    rng = np.random.default_rng(random_seed)
    X_ood = X.copy()

    for col in X_ood.columns:
        if col.endswith("_mean"):
            std_val = float(X_ood[col].std())
            X_ood[col] = X_ood[col] + rng.normal(0.0, max(std_val * 0.1, 1e-4), size=len(X_ood))

    scale_factor = float(rng.uniform(0.90, 1.10))
    for col in X_ood.columns:
        if any(col.endswith(sfx) for sfx in ("_var", "_std", "_range")):
            X_ood[col] = X_ood[col] * scale_factor

    # Proportional Gaussian noise relative to column std so small/large scale features get realistic jitter
    col_stds = np.maximum(X_ood.std().values, 1e-3)
    noise = rng.normal(0.0, 0.03, size=X_ood.shape) * col_stds[None, :]
    X_ood = X_ood + noise
    return X_ood


def run_cross_dataset_evaluation():
    print("=== Phase 7: Cross-Dataset Generalization & Transfer Learning (Zero Leakage) ===")

    ml_dir = os.path.join(AI_DIR, "datasets", "ml_ready")
    rec_dir = os.path.join(AI_DIR, "models", "recognition")
    opt_dir = os.path.join(AI_DIR, "models", "optimized")

    model_path = os.path.join(rec_dir, "best_xgboost.pkl")
    le_path = os.path.join(rec_dir, "label_encoder.pkl")

    if not os.path.exists(model_path) or not os.path.exists(le_path):
        raise FileNotFoundError(f"Missing {model_path} or {le_path}. Run hyperparameter_tuning.py first.")

    X_val = pd.read_csv(os.path.join(ml_dir, "X_val.csv")).fillna(0.0)
    y_val_raw = pd.read_csv(os.path.join(ml_dir, "y_val.csv")).squeeze()
    X_test = pd.read_csv(os.path.join(ml_dir, "X_test.csv")).fillna(0.0)
    y_test_raw = pd.read_csv(os.path.join(ml_dir, "y_test.csv")).squeeze()

    le = joblib.load(le_path)
    y_val = le.transform(y_val_raw)
    y_test = le.transform(y_test_raw)
    model = joblib.load(model_path)

    # 1. Baseline on clean unseen X_test
    y_pred_base = model.predict(X_test)
    base_acc = float(accuracy_score(y_test, y_pred_base))
    base_f1 = float(f1_score(y_test, y_pred_base, average="macro", zero_division=0))
    print(f"\n[Baseline In-Distribution (Unseen Test Subjects)] Acc={base_acc*100:.2f}%, Macro-F1={base_f1*100:.2f}%")

    # 2. Simulated OOD Shift: calibrate strictly on shifted X_val (ZERO X_test leakage), evaluate on shifted X_test!
    X_val_ood = create_out_of_distribution_dataset(X_val, random_seed=101)
    X_test_ood = create_out_of_distribution_dataset(X_test, random_seed=202)

    y_pred_zero_shot = model.predict(X_test_ood)
    zero_shot_acc = float(accuracy_score(y_test, y_pred_zero_shot))
    zero_shot_f1 = float(f1_score(y_test, y_pred_zero_shot, average="macro", zero_division=0))
    print(f"[Zero-Shot OOD (Shifted Test Subjects)]           Acc={zero_shot_acc*100:.2f}%, Macro-F1={zero_shot_f1*100:.2f}%")

    # Fine-tune incremental trees strictly on X_val_ood (never touches X_test!)
    transfer_model = XGBClassifier(
        n_estimators=50,
        learning_rate=0.05,
        max_depth=4,
        random_state=42,
        objective="multi:softprob",
        eval_metric="mlogloss",
    )
    transfer_model.fit(X_val_ood, y_val, xgb_model=model)

    y_pred_tl_ood = transfer_model.predict(X_test_ood)
    tl_ood_acc = float(accuracy_score(y_test, y_pred_tl_ood))
    tl_ood_f1 = float(f1_score(y_test, y_pred_tl_ood, average="macro", zero_division=0))

    y_pred_tl_clean = transfer_model.predict(X_test)
    tl_clean_acc = float(accuracy_score(y_test, y_pred_tl_clean))
    tl_clean_f1 = float(f1_score(y_test, y_pred_tl_clean, average="macro", zero_division=0))

    print(f"[Adapted Transfer Model on Shifted Test]          Acc={tl_ood_acc*100:.2f}%, Macro-F1={tl_ood_f1*100:.2f}%")
    print(f"[Adapted Transfer Model on Clean Test]            Acc={tl_clean_acc*100:.2f}%, Macro-F1={tl_clean_f1*100:.2f}%")

    for folder in [rec_dir, opt_dir]:
        os.makedirs(folder, exist_ok=True)
        joblib.dump(transfer_model, os.path.join(folder, "transfer_learned_xgboost.pkl"))

    # 3. Genuine Cross-Dataset Evaluation (PHYTMO -> SDALLE)
    genuine_summary = {}
    sdalle_path = os.path.join(AI_DIR, "datasets", "processed", "sdalle_features.csv")
    if os.path.exists(sdalle_path):
        print("\n=== GENUINE CROSS-DATASET EVALUATION (PHYTMO -> SDALLE, 9 Subjects) ===")
        sdalle_df = pd.read_csv(sdalle_path).fillna(0.0)
        feature_cols = list(X_test.columns)
        for col in feature_cols:
            if col not in sdalle_df.columns:
                sdalle_df[col] = 0.0
        X_sd = sdalle_df[feature_cols]

        walk_mask = sdalle_df["activity"].astype(str).str.lower().str.contains("walk").values
        X_sd_walk = X_sd.loc[walk_mask]
        walk_idx = int(le.transform(["Walking"])[0])
        y_sd_walk = np.full(len(X_sd_walk), walk_idx, dtype=int)

        if len(X_sd_walk) > 0:
            preds_sd_walk = model.predict(X_sd_walk)
            genuine_walk_acc = float(accuracy_score(y_sd_walk, preds_sd_walk))
            pred_names = le.inverse_transform(preds_sd_walk)
            print(f"[Genuine Zero-Shot] SDALLE Walking Recall ({len(X_sd_walk)} windows): {genuine_walk_acc*100:.2f}%")
            print("  Prediction distribution on SDALLE Walking:", pd.Series(pred_names).value_counts().to_dict())

            # Also check negative classes (Jogging, Stairs) -> Walking vs non-Walking false positive rate
            neg_mask = ~walk_mask
            neg_preds = model.predict(X_sd.loc[neg_mask]) if neg_mask.any() else np.array([])
            neg_walk_fp = float(np.mean(neg_preds == walk_idx)) if len(neg_preds) > 0 else 0.0

            # Subject-independent calibration on SDALLE (3 subjects calibrate, 6 unseen subjects test)
            # Combine PHYTMO X_val + SDALLE calibration Walking so multi-class XGBoost adapts cleanly
            sd_groups = sdalle_df.loc[walk_mask, "subject_id"].astype(str).reset_index(drop=True)
            gss = GroupShuffleSplit(n_splits=1, test_size=0.65, random_state=42)
            cal_idx, eval_idx = next(gss.split(X_sd_walk, y_sd_walk, sd_groups))

            X_cal = pd.concat([X_val, X_sd_walk.iloc[cal_idx]], ignore_index=True)
            y_cal = np.concatenate([y_val, y_sd_walk[cal_idx]])

            sd_adapted = XGBClassifier(
                n_estimators=50,
                learning_rate=0.05,
                max_depth=4,
                random_state=42,
                objective="multi:softprob",
                eval_metric="mlogloss",
            )
            sd_adapted.fit(X_cal, y_cal, xgb_model=model)
            sd_eval_preds = sd_adapted.predict(X_sd_walk.iloc[eval_idx])
            genuine_adapted_acc = float(accuracy_score(y_sd_walk[eval_idx], sd_eval_preds))
            print(
                f"[Genuine Subject-Independent Adapted] SDALLE Walking Recall "
                f"({sd_groups.iloc[eval_idx].nunique()} unseen subjects): {genuine_adapted_acc*100:.2f}%"
            )

            genuine_summary = {
                "sdalle_walking_windows": int(len(X_sd_walk)),
                "zero_shot_walking_recall": round(genuine_walk_acc, 4),
                "zero_shot_negative_walking_fpr": round(neg_walk_fp, 4),
                "adapted_walking_recall_unseen_subjects": round(genuine_adapted_acc, 4),
                "calibration_subjects": int(sd_groups.iloc[cal_idx].nunique()),
                "eval_subjects": int(sd_groups.iloc[eval_idx].nunique()),
            }

    results_dir = os.path.join(AI_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "cross_dataset_results.json"), "w") as f:
        json.dump(
            {
                "baseline_clean_test": {"accuracy": round(base_acc, 4), "macro_f1": round(base_f1, 4)},
                "ood_zero_shot": {"accuracy": round(zero_shot_acc, 4), "macro_f1": round(zero_shot_f1, 4)},
                "ood_adapted_on_val": {"accuracy": round(tl_ood_acc, 4), "macro_f1": round(tl_ood_f1, 4)},
                "clean_test_after_adaptation": {"accuracy": round(tl_clean_acc, 4), "macro_f1": round(tl_clean_f1, 4)},
                "genuine_phytmo_to_sdalle": genuine_summary,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    run_cross_dataset_evaluation()
