import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

AI_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if AI_DIR not in sys.path:
    sys.path.insert(0, AI_DIR)


def train_stability_regressor(stability_dir=None, ml_dir=None):
    """
    Trains stability regression models on REAL MM-Motion IMU + Expert Annotation / CoP
    ground truth using strictly subject-independent splits and gravity-invariant features.
    """
    stability_dir = stability_dir or os.path.join(AI_DIR, "datasets", "stability_ready")
    ml_dir = ml_dir or os.path.join(AI_DIR, "datasets", "ml_ready")

    x_tr_path = os.path.join(stability_dir, "X_train.csv")
    x_te_path = os.path.join(stability_dir, "X_test.csv")
    y_tr_path = os.path.join(stability_dir, "y_train.csv")
    y_te_path = os.path.join(stability_dir, "y_test.csv")

    if not all(os.path.exists(p) for p in [x_tr_path, x_te_path, y_tr_path, y_te_path]):
        raise FileNotFoundError(f"Stability ready files missing in {stability_dir}. Run dataset_builder.py first.")

    X_train = pd.read_csv(x_tr_path).fillna(0.0)
    X_test = pd.read_csv(x_te_path).fillna(0.0)
    y_train = pd.read_csv(y_tr_path).squeeze().values.astype(float)
    y_test = pd.read_csv(y_te_path).squeeze().values.astype(float)

    print(f"Loaded Real Stability Data: Train={X_train.shape}, Test={X_test.shape}")
    print(f"Target range: Train [{y_train.min():.1f}, {y_train.max():.1f}], Test [{y_test.min():.1f}, {y_test.max():.1f}]")

    models = {
        "Random Forest Regressor": RandomForestRegressor(n_estimators=200, max_depth=12, min_samples_leaf=3, random_state=42, n_jobs=-1),
        "XGBoost Regressor": XGBRegressor(n_estimators=150, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1),
        "Ridge (Linear) Regression": Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=10.0))]),
    }

    trained = {}
    metrics_list = []
    best_model = None
    best_rmse = float("inf")
    best_name = ""

    print("\n--- Subject-Independent Stability Regression Results (MM-Motion) ---")
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = np.clip(model.predict(X_test), 0.0, 100.0)

        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        mae = float(mean_absolute_error(y_test, y_pred))
        r2 = float(r2_score(y_test, y_pred))
        rho, _ = spearmanr(y_test, y_pred)
        rho = float(rho) if np.isfinite(rho) else 0.0

        print(f"  {name:26s} | RMSE={rmse:.2f} | MAE={mae:.2f} | R²={r2:.4f} | Spearman={rho:.4f}")
        trained[name] = model
        metrics_list.append({
            "model": name,
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "r2": round(r2, 4),
            "spearman": round(rho, 4),
            "status": "",
            "file": "",
        })

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model
            best_name = name

    for m in metrics_list:
        if m["model"] == best_name:
            m["status"] = "Best Fit (Selected)"
            m["file"] = "best_stability_regressor.pkl"
        elif m["model"] == "XGBoost Regressor":
            m["status"] = "Lightweight Gradient Boosted"
            m["file"] = "stability_regressor_xgb.pkl"
        else:
            m["status"] = "Linear Baseline"
            m["file"] = "N/A"

    # Cross-check physical sanity on PHYTMO normal (GAT0) vs impaired dragging gait (GAT1)
    phytmo_check = {}
    x_ph_path = os.path.join(ml_dir, "X_test.csv")
    y_ph_path = os.path.join(ml_dir, "y_test.csv")
    if os.path.exists(x_ph_path) and os.path.exists(y_ph_path):
        X_ph = pd.read_csv(x_ph_path).fillna(0.0)
        y_ph = pd.read_csv(y_ph_path).squeeze()
        X_ph_stab = X_ph[X_train.columns]
        preds_ph = np.clip(best_model.predict(X_ph_stab), 0.0, 100.0)
        walk_mean = float(np.mean(preds_ph[y_ph == "Walking"])) if (y_ph == "Walking").any() else None
        abn_mean = float(np.mean(preds_ph[y_ph == "Abnormal Gait"])) if (y_ph == "Abnormal Gait").any() else None
        phytmo_check = {"walking_mean_score": walk_mean, "abnormal_gait_mean_score": abn_mean}
        print(f"\nPHYTMO Cross-Check -> Walking mean={walk_mean:.2f} vs Abnormal Gait mean={abn_mean:.2f}")

    # Save both best regressor and XGB regressor cleanly to stability/ and optimized/
    xgb_reg = trained["XGBoost Regressor"]
    for folder in [
        os.path.join(AI_DIR, "models", "stability"),
        os.path.join(AI_DIR, "models", "optimized"),
    ]:
        os.makedirs(folder, exist_ok=True)
        joblib.dump(best_model, os.path.join(folder, "best_stability_regressor.pkl"))
        joblib.dump(xgb_reg, os.path.join(folder, "stability_regressor_xgb.pkl"))

    results_dir = os.path.join(AI_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "stability_results.json"), "w") as f:
        json.dump(
            {
                "dataset": "MM-Motion (Real Paired IMU + Clinician Expert Scores)",
                "train_samples": int(len(X_train)),
                "test_samples": int(len(X_test)),
                "feature_count": int(X_train.shape[1]),
                "feature_names": list(X_train.columns),
                "best_model": best_name,
                "regressors": metrics_list,
                "phytmo_sanity_check": phytmo_check,
            },
            f,
            indent=2,
        )

    print(f"\nSaved best stability model ({best_name}) and XGB stability model cleanly.")


if __name__ == "__main__":
    train_stability_regressor()
