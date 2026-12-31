import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import onnx
import onnxmltools
import skl2onnx
import torch
import torch.nn as nn
from skl2onnx.common.data_types import FloatTensorType as SklearnFloatTensorType
from onnxmltools.convert.common.data_types import FloatTensorType as OnnxFloatTensorType

AI_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if AI_DIR not in sys.path:
    sys.path.insert(0, AI_DIR)

from src.models.evaluate_dl_models import CNN_LSTMNet


class NormalizedCnnLstmOnnx(nn.Module):
    """Self-contained CNN+LSTM wrapper that standardizes raw [N, 6, 200] IMU windows and outputs class probabilities."""

    def __init__(self, base_model: nn.Module, ch_mean, ch_std):
        super().__init__()
        self.base = base_model
        self.register_buffer("mean", torch.tensor(ch_mean, dtype=torch.float32).view(1, 6, 1))
        self.register_buffer("std", torch.tensor(ch_std, dtype=torch.float32).view(1, 6, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = (x - self.mean) / self.std
        return torch.softmax(self.base(x_norm), dim=1)


def export_models():
    print("Exporting optimized recognition & stability models to ONNX...")
    mobile_dir = os.path.join(AI_DIR, "models", "mobile")
    rec_dir = os.path.join(AI_DIR, "models", "recognition")
    stab_dir = os.path.join(AI_DIR, "models", "stability")
    os.makedirs(mobile_dir, exist_ok=True)

    # Determine exact feature count from X_train.csv dynamically
    x_tr_path = os.path.join(AI_DIR, "datasets", "ml_ready", "X_train.csv")
    num_rec_features = pd.read_csv(x_tr_path, nrows=1).shape[1]

    # 1. Random Forest Classifier (zipmap=False so output tensor matches XGBoost [N, C] shape)
    rf_path = os.path.join(rec_dir, "best_random_forest.pkl")
    if os.path.exists(rf_path):
        rf_model = joblib.load(rf_path)
        initial_type = [("float_input", SklearnFloatTensorType([None, num_rec_features]))]
        onnx_rf = skl2onnx.convert_sklearn(
            rf_model,
            initial_types=initial_type,
            target_opset=12,
            options={id(rf_model): {"zipmap": False}},
        )
        onnx.checker.check_model(onnx_rf)
        out_rf = os.path.join(mobile_dir, "rehab_rf.onnx")
        onnx.save_model(onnx_rf, out_rf)
        print(f"  ✓ Saved & verified {out_rf} ({num_rec_features} features)")

    # 2. XGBoost Classifiers (best_xgboost & transfer_learned_xgboost)
    for src_name, dst_name in [
        ("best_xgboost.pkl", "rehab_xgb.onnx"),
        ("transfer_learned_xgboost.pkl", "rehab_tl_xgb.onnx"),
    ]:
        xgb_path = os.path.join(rec_dir, src_name)
        if os.path.exists(xgb_path):
            xgb_model = joblib.load(xgb_path)
            booster = xgb_model.get_booster()
            booster.feature_names = [f"f{i}" for i in range(num_rec_features)]
            initial_type = [("float_input", OnnxFloatTensorType([None, num_rec_features]))]
            onnx_xgb = onnxmltools.convert_xgboost(xgb_model, initial_types=initial_type, target_opset=12)
            onnx.checker.check_model(onnx_xgb)
            out_xgb = os.path.join(mobile_dir, dst_name)
            onnx.save_model(onnx_xgb, out_xgb)
            print(f"  ✓ Saved & verified {out_xgb} ({num_rec_features} features)")

    # 3. Stability Regressor ONNX Export
    stab_x_path = os.path.join(AI_DIR, "datasets", "stability_ready", "X_train.csv")
    if os.path.exists(stab_x_path):
        num_stab_features = pd.read_csv(stab_x_path, nrows=1).shape[1]
        stab_rf_path = os.path.join(stab_dir, "best_stability_regressor.pkl")
        if os.path.exists(stab_rf_path):
            stab_model = joblib.load(stab_rf_path)
            try:
                if hasattr(stab_model, "get_booster"):
                    stab_model.get_booster().feature_names = [f"f{i}" for i in range(num_stab_features)]
                    onnx_stab = onnxmltools.convert_xgboost(
                        stab_model,
                        initial_types=[("float_input", OnnxFloatTensorType([None, num_stab_features]))],
                        target_opset=12,
                    )
                else:
                    onnx_stab = skl2onnx.convert_sklearn(
                        stab_model,
                        initial_types=[("float_input", SklearnFloatTensorType([None, num_stab_features]))],
                        target_opset=12,
                    )
                onnx.checker.check_model(onnx_stab)
                out_stab = os.path.join(mobile_dir, "stability_regressor.onnx")
                onnx.save_model(onnx_stab, out_stab)
                print(f"  ✓ Saved & verified {out_stab} ({num_stab_features} features)")
            except Exception as e:
                print(f"  Warning: Could not export stability regressor to ONNX: {e}")

    # 4. CNN + LSTM Hybrid Deep Sequence Classifier (Champion Model)
    dl_ckpt_path = os.path.join(rec_dir, "best_dl_model.pt")
    stats_path = os.path.join(rec_dir, "dl_norm_stats.json")
    raw_tr_path = os.path.join(AI_DIR, "datasets", "ml_ready", "raw_train.npy")
    if os.path.exists(dl_ckpt_path) and (os.path.exists(stats_path) or os.path.exists(raw_tr_path)):
        if os.path.exists(stats_path):
            with open(stats_path, "r") as f:
                stats = json.load(f)
            classes = stats["classes"]
            ch_mean = stats["channel_mean"]
            ch_std = stats["channel_std"]
            in_ch = int(stats.get("in_channels", 6))
            seq_len = int(stats.get("seq_len", 200))
        else:
            X_tr_raw = np.load(raw_tr_path).astype(np.float32)
            y_tr_vals = pd.read_csv(os.path.join(AI_DIR, "datasets", "ml_ready", "y_train.csv")).squeeze()
            classes = sorted(y_tr_vals.unique().tolist())
            ch_mean = X_tr_raw.mean(axis=(0, 1)).astype(float).tolist()
            ch_std = [float(s) if s > 1e-6 else 1.0 for s in X_tr_raw.std(axis=(0, 1))]
            in_ch, seq_len = int(X_tr_raw.shape[2]), int(X_tr_raw.shape[1])

        base_dl = CNN_LSTMNet(num_classes=len(classes))
        base_dl.load_state_dict(torch.load(dl_ckpt_path, map_location="cpu", weights_only=True))
        base_dl.eval()

        onnx_wrapper = NormalizedCnnLstmOnnx(base_dl, ch_mean, ch_std).eval()
        out_dl = os.path.join(mobile_dir, "rehab_cnn_lstm.onnx")
        torch.onnx.export(
            onnx_wrapper,
            torch.randn(1, in_ch, seq_len),
            out_dl,
            input_names=["float_input"],
            output_names=["probabilities"],
            dynamic_axes={"float_input": {0: "batch"}, "probabilities": {0: "batch"}},
            opset_version=14,
            dynamo=False,
        )
        onnx.checker.check_model(onnx.load(out_dl))
        print(f"  ✓ Saved & verified {out_dl} ({in_ch}x{seq_len} raw sequence)")

    print("\nONNX Export Complete!")


if __name__ == "__main__":
    export_models()
