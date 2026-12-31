import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
import shap

AI_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if AI_DIR not in sys.path:
    sys.path.insert(0, AI_DIR)


def generate_importance_charts():
    rec_dir = os.path.join(AI_DIR, "models", "recognition")
    data_dir = os.path.join(AI_DIR, "datasets", "ml_ready")
    results_dir = os.path.join(AI_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)

    xgb_model = joblib.load(os.path.join(rec_dir, "best_xgboost.pkl"))
    rf_model = joblib.load(os.path.join(rec_dir, "best_random_forest.pkl"))
    le = joblib.load(os.path.join(rec_dir, "label_encoder.pkl"))
    X_train = pd.read_csv(os.path.join(data_dir, "X_train.csv")).fillna(0.0)

    print("Generating XGBoost native feature importance chart...")
    plt.figure(figsize=(12, 10))
    xgb.plot_importance(xgb_model, max_num_features=20, importance_type="gain", show_values=False)
    plt.title("XGBoost Native Feature Importance (Top 20 by Gain)")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "feature_importance_xgb.png"))
    plt.close()

    print("Calculating SHAP values...")
    explainer = shap.TreeExplainer(xgb_model)
    X_sample = X_train.sample(n=min(800, len(X_train)), random_state=42)
    shap_values = explainer.shap_values(X_sample)

    # Normalize SHAP multiclass output across shap versions (list of 2D vs 3D ndarray)
    if isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        shap_for_plot = [shap_values[:, :, i] for i in range(shap_values.shape[2])]
    else:
        shap_for_plot = shap_values

    plt.figure(figsize=(12, 8))
    shap.summary_plot(
        shap_for_plot,
        X_sample,
        class_names=list(le.classes_),
        plot_type="bar",
        show=False,
    )
    plt.title("SHAP Global Feature Importance across Exercise Classes")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "feature_importance_shap.png"))
    plt.close()

    # Save exact top-10 feature importances for Web UI
    xgb_imp = pd.Series(xgb_model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
    rf_imp = pd.Series(rf_model.feature_importances_, index=X_train.columns).sort_values(ascending=False)

    def _to_entries(series):
        out = []
        for feat, val in series.head(10).items():
            axis = feat.split("_")[0].upper()
            ftype = "_".join(feat.split("_")[1:]).replace("_", " ").title()
            out.append({
                "feature": feat,
                "importance": round(float(val), 4),
                "axis": axis,
                "type": ftype,
                "description": f"{axis} {ftype} kinematic signature",
            })
        return out

    with open(os.path.join(results_dir, "feature_importance.json"), "w") as f:
        json.dump(
            {
                "xgboost": _to_entries(xgb_imp),
                "random_forest": _to_entries(rf_imp),
            },
            f,
            indent=2,
        )

    print("Feature Importance charts and JSON saved successfully.")


if __name__ == "__main__":
    generate_importance_charts()
