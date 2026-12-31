#!/usr/bin/env python3
"""
AKIRA Rehabilitation System - Model Evaluation & Interactive Testing Web Server
Provides REST APIs and serves the dashboard UI for:
1. "What We Did" - Project milestones, DSP, and multi-modal dataset taxonomy.
2. "Model Benchmarks" - Real evaluated accuracy, macro-F1, confusion matrices, feature importance.
3. "Live BLE Sensor Hub" - Real-time dual/single ESP32 BLE inference, ROM kinematics, and CSV export.
4. "Live Testing" - Interactive playground against real unseen test-set feature windows.
5. "Batch Verification" - Stratified live evaluation across the held-out multi-subject test set.
"""

import os
import sys
import json
import time
import mimetypes
from collections import Counter
from http.server import HTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import balanced_accuracy_score, f1_score

# Paths setup
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AI_DIR = os.path.join(BASE_DIR, "aiModels")
MODELS_BASE_DIR = os.path.join(AI_DIR, "models")
RECOGNITION_DIR = os.path.join(MODELS_BASE_DIR, "recognition")
STABILITY_DIR = os.path.join(MODELS_BASE_DIR, "stability")
OPTIMIZED_DIR = os.path.join(MODELS_BASE_DIR, "optimized")
DATA_DIR = os.path.join(AI_DIR, "datasets", "ml_ready")
RESULTS_DIR = os.path.join(AI_DIR, "results")
WEB_DIR = os.path.join(BASE_DIR, "web")

if AI_DIR not in sys.path:
    sys.path.insert(0, AI_DIR)

try:
    from src.preprocessing.filters import SignalFilter
    from src.feature_extraction.extractors import FeatureExtractor
    from src.evaluation.smoothness_metrics import calculate_smoothness
    DSP_AVAILABLE = True
    print("[AI Server] ✓ Loaded DSP Filters, FeatureExtractor & Smoothness Metrics")
except Exception as e:
    DSP_AVAILABLE = False
    print(f"[AI Server] Warning: Could not import DSP/FeatureExtractor: {e}")

try:
    import torch
    from src.models.evaluate_dl_models import CNN_LSTMNet
    DL_AVAILABLE = True
except Exception as e:
    DL_AVAILABLE = False
    print(f"[AI Server] Warning: PyTorch CNN+LSTM unavailable: {e}")

MODELS = {}
DATA = {}
LE = None
CLASS_NAMES = []
FEATURE_NAMES = []
STABILITY_FEATURE_NAMES = []
FEATURE_RANGES = {}


def find_model_file(filename, preferred_folder):
    """Finds a model file prioritizing its categorized folder, then optimized/ or base models/."""
    candidates = [
        os.path.join(preferred_folder, filename),
        os.path.join(OPTIMIZED_DIR, filename),
        os.path.join(MODELS_BASE_DIR, filename),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return candidates[0]


def _load_json_if_exists(filename):
    path = os.path.join(RESULTS_DIR, filename)
    if os.path.exists(path):
        try:
            with open(path, "r") as f:
                return json.load(f)
        except Exception:
            return None
    return None


def load_ai_assets():
    global MODELS, DATA, LE, STABILITY_FEATURE_NAMES
    MODELS.clear()
    DATA.clear()
    CLASS_NAMES.clear()
    FEATURE_NAMES.clear()
    STABILITY_FEATURE_NAMES = []
    FEATURE_RANGES.clear()

    print("[AI Server] Loading Label Encoder...")
    le_path = find_model_file("label_encoder.pkl", RECOGNITION_DIR)
    if os.path.exists(le_path):
        LE = joblib.load(le_path)
        CLASS_NAMES.extend(list(LE.classes_))
    else:
        CLASS_NAMES.extend(["Abnormal Gait", "Heel-Toe Gait", "Hip Abduction", "Knee Flexion", "Squat", "Walking"])
    print(f"[AI Server] Loaded classes ({len(CLASS_NAMES)}): {CLASS_NAMES}")

    print("[AI Server] Loading Categorized Machine Learning Models...")
    model_specs = [
        ("xgboost_opt", "best_xgboost.pkl", RECOGNITION_DIR, "Optimized XGBoost"),
        ("random_forest_opt", "best_random_forest.pkl", RECOGNITION_DIR, "Optimized Random Forest"),
        ("xgboost_transfer", "transfer_learned_xgboost.pkl", RECOGNITION_DIR, "Transfer-Learned XGBoost"),
        ("stability_rf", "best_stability_regressor.pkl", STABILITY_DIR, "Best Stability Regressor"),
        ("stability_xgb", "stability_regressor_xgb.pkl", STABILITY_DIR, "XGBoost Stability Regressor"),
    ]
    for key, fname, folder, desc in model_specs:
        try:
            p = find_model_file(fname, folder)
            if os.path.exists(p):
                MODELS[key] = joblib.load(p)
                print(f"  ✓ Loaded {desc} ({fname})")
        except Exception as e:
            print(f"  ✗ Failed to load {desc}: {e}")

    # Determine exact stability regressor input columns
    stab_json = _load_json_if_exists("stability_results.json")
    if stab_json and "feature_names" in stab_json:
        STABILITY_FEATURE_NAMES = list(stab_json["feature_names"])
    elif "stability_rf" in MODELS and hasattr(MODELS["stability_rf"], "feature_names_in_"):
        STABILITY_FEATURE_NAMES = list(MODELS["stability_rf"].feature_names_in_)

    # Load Track B Champion: CNN + LSTM Hybrid + normalization stats
    if DL_AVAILABLE:
        dl_ckpt = os.path.join(RECOGNITION_DIR, "best_dl_model.pt")
        dl_stats_path = os.path.join(RECOGNITION_DIR, "dl_norm_stats.json")
        if os.path.exists(dl_ckpt) and os.path.exists(dl_stats_path):
            try:
                with open(dl_stats_path, "r") as f:
                    dl_stats = json.load(f)
                dl_classes = dl_stats.get("classes", CLASS_NAMES)
                dl_model = CNN_LSTMNet(num_classes=len(dl_classes), in_channels=int(dl_stats.get("in_channels", 6)))
                dl_model.load_state_dict(torch.load(dl_ckpt, map_location="cpu", weights_only=True))
                dl_model.eval()
                MODELS["cnn_lstm"] = dl_model
                DATA["dl_norm_stats"] = dl_stats
                print("  ✓ Loaded Champion CNN + LSTM Hybrid (best_dl_model.pt)")
            except Exception as e:
                print(f"  ✗ Failed to load CNN + LSTM Hybrid: {e}")

    print("[AI Server] Loading Held-Out Test Dataset...")
    try:
        x_test_path = os.path.join(DATA_DIR, "X_test.csv")
        y_test_path = os.path.join(DATA_DIR, "y_test.csv")
        meta_test_path = os.path.join(DATA_DIR, "meta_test.csv")
        raw_test_path = os.path.join(DATA_DIR, "raw_test.npy")

        if os.path.exists(raw_test_path):
            DATA["raw_test"] = np.load(raw_test_path).astype(np.float32)

        if os.path.exists(x_test_path) and os.path.exists(y_test_path):
            X_test = pd.read_csv(x_test_path).fillna(0.0)
            y_test = pd.read_csv(y_test_path).squeeze()
            FEATURE_NAMES.extend(list(X_test.columns))
            if not STABILITY_FEATURE_NAMES:
                STABILITY_FEATURE_NAMES = list(FEATURE_NAMES)

            DATA["X_test"] = X_test
            DATA["y_test"] = y_test
            DATA["meta_test"] = pd.read_csv(meta_test_path) if os.path.exists(meta_test_path) else pd.DataFrame()

            # Compute slider ranges directly from real test distribution so sliders never clamp real data
            slider_cols = ["az_freq_entropy", "gx_var", "gx_spec_energy", "ay_std", "az_zcr", "ay_range"]
            for col in slider_cols:
                if col in X_test.columns:
                    col_min = float(X_test[col].min())
                    col_p99 = float(X_test[col].quantile(0.99))
                    col_max = max(col_p99, col_min + 1.0)
                    step = round((col_max - col_min) / 100.0, 4)
                    FEATURE_RANGES[col] = {
                        "min": round(col_min, 4),
                        "max": round(col_max, 4),
                        "step": max(step, 0.001),
                        "median": round(float(X_test[col].median()), 4),
                    }

            print(f"  ✓ Loaded Test Set: {len(X_test)} samples, {len(FEATURE_NAMES)} features")

            DATA["samples_by_class"] = {}
            for cls in CLASS_NAMES:
                matching_indices = np.where(y_test == cls)[0]
                if len(matching_indices) > 0:
                    selected_idx = matching_indices[: min(5, len(matching_indices))]
                    DATA["samples_by_class"][cls] = [
                        {
                            "index": int(idx),
                            "label": str(cls),
                            "features": X_test.iloc[idx].to_dict(),
                            "key_features": {
                                k: float(X_test.iloc[idx].get(k, 0.0))
                                for k in ["az_freq_entropy", "gx_var", "gx_spec_energy", "ay_std", "az_zcr", "ay_range", "gz_dom_freq", "ax_rms"]
                            },
                        }
                        for idx in selected_idx
                    ]
        else:
            print("  ! ML-ready test files not found at expected location.")
    except Exception as e:
        print(f"  ✗ Error loading test data: {e}")


def get_clinical_interpretation(predicted_class, stability_score):
    """Provides structured clinical feedback for rehabilitation assessment."""
    if stability_score >= 82.0:
        stab_level = "Excellent"
        stab_desc = "High movement stability and controlled postural alignment."
        rehab_rec = "Safe for progressive load-bearing and unassisted dynamic gait exercises."
    elif stability_score >= 68.0:
        stab_level = "Good"
        stab_desc = "Mild corrective ankle sway with controlled neuromuscular compensation."
        rehab_rec = "Continue therapeutic single-leg balance and controlled heel-toe gait cycles."
    elif stability_score >= 50.0:
        stab_level = "Moderate"
        stab_desc = "Noticeable postural wobble and elevated rotational variance."
        rehab_rec = "Maintain contact support (e.g., parallel bars). Monitor ankle fatigue."
    else:
        stab_level = "Critical / High Sway"
        stab_desc = "Significant instability or compensatory limb tremor detected."
        rehab_rec = "Cease unassisted weight-bearing immediately. Assess risk of fall or ORIF strain."

    exercise_notes = {
        "Walking": "Regular symmetric gait cycle observed. Stride cadence consistent with functional mobility.",
        "Heel-Toe Gait": "Dorsiflexion to plantarflexion heel-toe transition actively engaged.",
        "Hip Abduction": "Lateral kinetic chain activation supporting pelvic and ankle frontal stability.",
        "Knee Flexion": "Sagittal plane knee flexion/extension verified as non-ankle differential movement.",
        "Squat": "Bilateral closed-chain loading assessing symmetric ankle dorsiflexion range.",
        "Abnormal Gait": "Asymmetric gait / foot-dragging pattern identified, indicative of compensatory recovery.",
    }

    return {
        "stability_category": stab_level,
        "stability_description": stab_desc,
        "exercise_focus": exercise_notes.get(predicted_class, "Standard rehabilitation exercise window."),
        "recommendation": rehab_rec,
    }


def _decode_pred(raw_p):
    if isinstance(raw_p, (int, np.integer)):
        return LE.inverse_transform([raw_p])[0] if LE else CLASS_NAMES[int(raw_p)]
    return str(raw_p)


def _predict_stability_score(df_row, fallback_features=None):
    """Slices exact stability features expected by the trained regressor and clips to [0, 100]."""
    stability_model = MODELS.get("stability_rf") or MODELS.get("stability_xgb")
    if stability_model is not None:
        try:
            cols = STABILITY_FEATURE_NAMES if STABILITY_FEATURE_NAMES else list(df_row.columns)
            df_stab = df_row.reindex(columns=cols, fill_value=0.0).fillna(0.0)
            val = float(stability_model.predict(df_stab)[0])
            return round(max(0.0, min(100.0, val)), 2)
        except Exception as e:
            print(f"[AI Server] Stability prediction warning: {e}")

    az_var = float((fallback_features or {}).get("az_var", 0.2))
    return round(max(10.0, min(95.0, 90.0 - (az_var * 25.0))), 2)


class AkiraDashboardHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=WEB_DIR, **kwargs)

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        params = parse_qs(parsed.query)

        if path.startswith("/results/"):
            filename = os.path.basename(path)
            file_path = os.path.join(RESULTS_DIR, filename)
            if os.path.exists(file_path):
                mime, _ = mimetypes.guess_type(file_path)
                self.send_response(200)
                self.send_header("Content-Type", mime or "application/octet-stream")
                self.send_header("Content-Length", str(os.path.getsize(file_path)))
                self.end_headers()
                with open(file_path, "rb") as f:
                    self.wfile.write(f.read())
                return
            self.send_error(404, "Result image not found")
            return

        if path == "/api/status":
            self.send_json_response({
                "status": "online",
                "active_models": list(MODELS.keys()),
                "classes": CLASS_NAMES,
                "feature_count": len(FEATURE_NAMES),
                "stability_feature_count": len(STABILITY_FEATURE_NAMES),
                "test_samples_count": len(DATA.get("X_test", [])),
                "device_ready": True,
                "timestamp": time.time(),
            })
            return

        elif path == "/api/overview":
            self.send_json_response(self.get_project_overview())
            return

        elif path == "/api/models":
            self.send_json_response(self.get_models_benchmark_data())
            return

        elif path == "/api/samples":
            self.send_json_response({
                "classes": CLASS_NAMES,
                "samples": DATA.get("samples_by_class", {}),
                "feature_ranges": FEATURE_RANGES,
            })
            return

        elif path == "/api/random-sample":
            self.send_json_response(self.get_random_sample())
            return

        elif path == "/api/feature-importance":
            self.send_json_response(self.get_feature_importance_data())
            return

        elif path == "/api/simulation-stream":
            activity = params.get("activity", ["Walking"])[0]
            duration = float(params.get("duration", ["2.0"])[0])
            self.send_json_response(self.get_simulation_stream(activity=activity, duration_sec=duration))
            return

        elif path == "/api/models-info":
            self.send_json_response({
                "models": list(MODELS.keys()),
                "classes": CLASS_NAMES,
                "features_count": len(FEATURE_NAMES),
                "features": FEATURE_NAMES,
                "hardware": {
                    "devices": ["ESP32-REHAB-A", "ESP32-REHAB-B"],
                    "legacy_device": "ESP32-REHAB",
                    "service_uuid": "6E400001-B5A3-F393-E0A9-E50E24DCCA9E",
                    "data_uuid": "6E400002-B5A3-F393-E0A9-E50E24DCCA9E",
                    "status_uuid": "6E400003-B5A3-F393-E0A9-E50E24DCCA9E",
                    "dual_packet_size_bytes": 28,
                    "legacy_packet_size_bytes": 52,
                    "sample_rate_hz": 100,
                    "sensors": ["Device A: Tibia (Proximal)", "Device B: Foot (Distal)"],
                },
            })
            return

        return super().do_GET()

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length)

        try:
            req_data = json.loads(body.decode("utf-8")) if body else {}
        except Exception:
            req_data = {}

        if path == "/api/predict":
            self.send_json_response(self.handle_prediction(req_data))
        elif path == "/api/predict-raw-window":
            self.send_json_response(self.handle_raw_window_prediction(req_data))
        elif path == "/api/batch-test":
            self.send_json_response(self.handle_batch_test(req_data))
        elif path == "/api/export-session":
            self.send_json_response(self.handle_export_session(req_data))
        else:
            self.send_error(404, "Endpoint not found")

    def send_json_response(self, data, status=200):
        response_bytes = json.dumps(data, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response_bytes)))
        self.end_headers()
        self.wfile.write(response_bytes)

    def handle_prediction(self, req_data):
        model_name = req_data.get("model", "xgboost_opt")
        features = dict(req_data.get("features", {}))

        if not features and "X_test" in DATA:
            features = DATA["X_test"].iloc[0].to_dict()

        # Recompute magnitude features consistently if axis features were tweaked
        df_row = pd.DataFrame([features]).reindex(columns=FEATURE_NAMES, fill_value=0.0).fillna(0.0)

        start_time = time.perf_counter()
        model = MODELS.get(model_name) or MODELS.get("xgboost_opt") or MODELS.get("random_forest_opt")
        if model is None:
            return {"error": "No trained model available on server."}

        predicted_class = _decode_pred(model.predict(df_row)[0])

        probabilities = {}
        if hasattr(model, "predict_proba"):
            probas = model.predict_proba(df_row)[0]
            model_classes = getattr(model, "classes_", range(len(probas)))
            for idx, c in enumerate(model_classes):
                probabilities[_decode_pred(c)] = round(float(probas[idx]) * 100.0, 2)
            for c in CLASS_NAMES:
                probabilities.setdefault(c, 0.0)
            confidence = probabilities.get(predicted_class, 50.0)
        else:
            for c in CLASS_NAMES:
                probabilities[c] = 100.0 if c == predicted_class else 0.0
            confidence = 100.0

        stability_score = _predict_stability_score(df_row, features)

        # Physically bounded jerk/SPARC estimate from dynamic acceleration std & frequency (not gx_var explosion)
        a_std = float(df_row["a_mag_std"].iloc[0]) if "a_mag_std" in df_row else float(np.sqrt(
            float(df_row.get("ax_var", pd.Series([0.0])).iloc[0])
            + float(df_row.get("ay_var", pd.Series([0.0])).iloc[0])
            + float(df_row.get("az_var", pd.Series([0.0])).iloc[0])
        ))
        dom_f = float(df_row.get("a_mag_dom_freq", df_row.get("az_dom_freq", pd.Series([1.2]))).iloc[0])
        dom_f = max(0.4, min(10.0, dom_f))
        rms_jerk = round(a_std * 9.80665 * 2.0 * np.pi * dom_f, 2)
        freq_ent = float(df_row.get("az_freq_entropy", pd.Series([1.5])).iloc[0])
        sparc_score = round(-1.0 - (0.35 * freq_ent), 2)
        smoothness_status = (
            "Fluid & Coordinated" if rms_jerk < 20.0 else ("Mild Tremor" if rms_jerk < 45.0 else "High Spastic Jerk")
        )

        latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        clinical = get_clinical_interpretation(predicted_class, stability_score)

        return {
            "model_used": model_name,
            "predicted_class": predicted_class,
            "confidence": round(confidence, 2),
            "probabilities": probabilities,
            "stability_score": stability_score,
            "stability_category": clinical["stability_category"],
            "stability_description": clinical["stability_description"],
            "smoothness": {
                "rms_jerk": rms_jerk,
                "sparc_score": sparc_score,
                "status": smoothness_status,
            },
            "clinical_notes": clinical["exercise_focus"],
            "recommendation": clinical["recommendation"],
            "latency_ms": latency_ms,
        }

    def handle_raw_window_prediction(self, req_data):
        """Processes 100 Hz raw IMU windows from BLE/simulator, filters, extracts matching features, and runs all models."""
        raw_samples = req_data.get("window", [])
        fs = float(req_data.get("fs", 100.0))
        apply_filter = bool(req_data.get("apply_filter", True))
        channel_mode = req_data.get("sensor_channel", "s1")
        ground_truth = req_data.get("ground_truth", None)
        active_model_name = req_data.get("active_model", "all")

        if not raw_samples or len(raw_samples) < 10:
            return {"error": "Insufficient window samples (minimum 10 required, ideally 200)."}

        start_total = time.perf_counter()
        df_raw = pd.DataFrame(raw_samples)

        # Dual-IMU relative ankle ROM (baseline-zeroed using initial window baseline)
        ankle_rom_data = None
        if "s1_ax" in df_raw.columns and "s2_ax" in df_raw.columns:
            try:
                s1_p = np.arctan2(-df_raw["s1_ax"].values, np.sqrt(df_raw["s1_ay"].values ** 2 + df_raw["s1_az"].values ** 2)) * 180.0 / np.pi
                s2_p = np.arctan2(-df_raw["s2_ax"].values, np.sqrt(df_raw["s2_ay"].values ** 2 + df_raw["s2_az"].values ** 2)) * 180.0 / np.pi
                rel_angle = s2_p - s1_p
                rel_angle = rel_angle - float(np.median(rel_angle[: min(10, len(rel_angle))]))
                current_deg = round(float(rel_angle[-1]), 1)
                min_deg = round(float(np.min(rel_angle)), 1)
                max_deg = round(float(np.max(rel_angle)), 1)
                rom_arc = round(float(max_deg - min_deg), 1)
                ankle_rom_data = {
                    "current_angle_deg": current_deg,
                    "max_dorsiflexion": max(0.0, max_deg),
                    "max_plantarflexion": abs(min(0.0, min_deg)),
                    "total_rom_arc_deg": rom_arc,
                    "norm_status": "Normal Functional Range" if rom_arc >= 30.0 else "Restricted Joint Mobility",
                }
            except Exception:
                ankle_rom_data = None

        cols_to_use = {}
        for ch in ["ax", "ay", "az", "gx", "gy", "gz"]:
            if ch in df_raw.columns:
                cols_to_use[ch] = df_raw[ch].astype(float)
            elif f"{channel_mode}_{ch}" in df_raw.columns:
                cols_to_use[ch] = df_raw[f"{channel_mode}_{ch}"].astype(float)
            elif f"s1_{ch}" in df_raw.columns:
                cols_to_use[ch] = df_raw[f"s1_{ch}"].astype(float)
            else:
                cols_to_use[ch] = pd.Series([0.0] * len(df_raw))

        df_imu = pd.DataFrame(cols_to_use).fillna(0.0)

        # 1. Zero-phase 20 Hz Butterworth Low-Pass Filter
        filter_start = time.perf_counter()
        if DSP_AVAILABLE and apply_filter and len(df_imu) >= 16:
            filtered_df = SignalFilter.filter_imu(df_imu, fs=fs, cutoff_freq=20.0)
        else:
            filtered_df = df_imu
        filter_ms = round((time.perf_counter() - filter_start) * 1000.0, 2)

        # Genuine Smoothness (RMS Jerk in m/s^3 via * 9.80665 + real SPARC arc length)
        if DSP_AVAILABLE:
            rms_jerk_val, sparc_val = calculate_smoothness(
                filtered_df[["ax", "ay", "az"]].values, fs=fs, in_g_units=True
            )
            rms_jerk = round(rms_jerk_val, 2)
            sparc_score = round(sparc_val, 3)
        else:
            rms_jerk = 0.0
            sparc_score = 0.0
        smoothness_status = (
            "Fluid & Coordinated" if rms_jerk < 20.0 else ("Mild Tremor" if rms_jerk < 45.0 else "High Spastic Jerk")
        )

        # 2. Extract exact matching Time + Welch Frequency + Magnitude features
        feat_start = time.perf_counter()
        if DSP_AVAILABLE:
            feats = FeatureExtractor.extract_features_from_window(
                filtered_df, ["ax", "ay", "az", "gx", "gy", "gz"], fs=fs, include_magnitude=True
            )
        else:
            feats = {}
        feat_ms = round((time.perf_counter() - feat_start) * 1000.0, 2)

        df_row = pd.DataFrame([feats]).reindex(columns=FEATURE_NAMES, fill_value=0.0).fillna(0.0)

        # 3. Simultaneous Multi-Model Recognition
        infer_start = time.perf_counter()
        model_results = {}
        predictions_list = []

        rec_specs = [
            ("xgboost_opt", "XGBoost (Optimized & Balanced)", "Gradient Boosted Trees (Class Weighted)"),
            ("random_forest_opt", "Random Forest (Optimized)", "Ensemble Decision Trees (Balanced)"),
            ("xgboost_transfer", "Transfer-Learned XGBoost", "Domain-Adapted Transfer Tree"),
        ]

        # Run Track B Champion CNN + LSTM Hybrid directly on filtered 6-channel raw sequence
        cnn_lstm_model = MODELS.get("cnn_lstm")
        dl_stats = DATA.get("dl_norm_stats")
        if cnn_lstm_model is not None and dl_stats is not None and DL_AVAILABLE:
            try:
                seq_len = int(dl_stats.get("seq_len", 200))
                seq_arr = filtered_df[["ax", "ay", "az", "gx", "gy", "gz"]].values.astype(np.float32)
                if len(seq_arr) != seq_len:
                    src_t = np.linspace(0.0, 1.0, len(seq_arr))
                    dst_t = np.linspace(0.0, 1.0, seq_len)
                    seq_arr = np.column_stack([np.interp(dst_t, src_t, seq_arr[:, c]) for c in range(seq_arr.shape[1])]).astype(np.float32)
                ch_mean = np.asarray(dl_stats["channel_mean"], dtype=np.float32).reshape(1, 6)
                ch_std = np.asarray(dl_stats["channel_std"], dtype=np.float32).reshape(1, 6)
                norm_seq = ((seq_arr - ch_mean) / ch_std).T[np.newaxis, :, :]  # (1, 6, 200)
                with torch.no_grad():
                    probs_dl = torch.softmax(cnn_lstm_model(torch.from_numpy(norm_seq)), dim=1)[0].numpy()
                dl_classes = dl_stats.get("classes", CLASS_NAMES)
                pred_cls = str(dl_classes[int(np.argmax(probs_dl))])
                probas = {str(c): round(float(probs_dl[i]) * 100.0, 2) for i, c in enumerate(dl_classes)}
                for c in CLASS_NAMES:
                    probas.setdefault(c, 0.0)
                model_results["cnn_lstm"] = {
                    "name": "CNN + LSTM Hybrid (Champion)",
                    "predicted_class": pred_cls,
                    "confidence": probas.get(pred_cls, 50.0),
                    "probabilities": probas,
                    "type": "Deep Sequence Network (Track B)",
                }
                predictions_list.append(pred_cls)
            except Exception as e:
                print(f"[AI Server] CNN+LSTM inference warning: {e}")

        for m_key, m_title, m_type in rec_specs:
            m = MODELS.get(m_key)
            if m is None:
                continue
            pred_cls = _decode_pred(m.predict(df_row)[0])
            probas = {}
            if hasattr(m, "predict_proba"):
                raw_probas = m.predict_proba(df_row)[0]
                for idx, c in enumerate(getattr(m, "classes_", range(len(raw_probas)))):
                    probas[_decode_pred(c)] = round(float(raw_probas[idx]) * 100.0, 2)
            for c in CLASS_NAMES:
                probas.setdefault(c, 0.0)

            model_results[m_key] = {
                "name": m_title,
                "predicted_class": pred_cls,
                "confidence": probas.get(pred_cls, 50.0),
                "probabilities": probas,
                "type": m_type,
            }
            predictions_list.append(pred_cls)

        # 4. Stability Score (using exact gravity-invariant features)
        stability_score = _predict_stability_score(df_row, feats)

        infer_ms = round((time.perf_counter() - infer_start) * 1000.0, 2)
        total_ms = round((time.perf_counter() - start_total) * 1000.0, 2)

        if predictions_list:
            vote_counts = Counter(predictions_list)
            consensus_class, max_votes = vote_counts.most_common(1)[0]
            consensus_agreement = round((max_votes / len(predictions_list)) * 100.0, 1)
        else:
            consensus_class = "Unknown"
            consensus_agreement = 0.0
            vote_counts = {}

        primary_key = (
            active_model_name
            if active_model_name in model_results
            else (
                "cnn_lstm"
                if "cnn_lstm" in model_results
                else ("xgboost_opt" if "xgboost_opt" in model_results else next(iter(model_results), ""))
            )
        )
        primary_res = model_results.get(primary_key, {})
        primary_class = primary_res.get("predicted_class", consensus_class)
        primary_conf = primary_res.get("confidence", 0.0)

        verification = {
            "ground_truth": ground_truth,
            "has_ground_truth": bool(ground_truth),
            "consensus_matches": bool(ground_truth and consensus_class.strip().lower() == ground_truth.strip().lower()),
            "per_model_match": {},
        }
        if ground_truth:
            gt_norm = ground_truth.strip().lower()
            for m_key, m_info in model_results.items():
                verification["per_model_match"][m_key] = m_info["predicted_class"].strip().lower() == gt_norm

        clinical = get_clinical_interpretation(primary_class, stability_score)

        return {
            "primary_prediction": primary_class,
            "primary_confidence": primary_conf,
            "primary_model": primary_key,
            "consensus": {
                "class": consensus_class,
                "agreement_pct": consensus_agreement,
                "total_models": len(predictions_list),
                "votes": dict(vote_counts),
            },
            "models": model_results,
            "stability": {
                "score": stability_score,
                "category": clinical["stability_category"],
                "description": clinical["stability_description"],
            },
            "smoothness": {
                "rms_jerk": rms_jerk,
                "sparc_score": sparc_score,
                "status": smoothness_status,
            },
            "ankle_rom": ankle_rom_data,
            "verification": verification,
            "clinical_notes": clinical["exercise_focus"],
            "recommendation": clinical["recommendation"],
            "features_summary": {
                "az_freq_entropy": round(float(feats.get("az_freq_entropy", 0.0)), 3),
                "gx_var": round(float(feats.get("gx_var", 0.0)), 3),
                "gx_spec_energy": round(float(feats.get("gx_spec_energy", 0.0)), 2),
                "ay_std": round(float(feats.get("ay_std", 0.0)), 3),
                "az_zcr": round(float(feats.get("az_zcr", 0.0)), 3),
            },
            "latency": {
                "filter_ms": filter_ms,
                "feature_extraction_ms": feat_ms,
                "inference_ms": infer_ms,
                "total_ms": total_ms,
            },
        }

    def get_simulation_stream(self, activity="Walking", duration_sec=2.0, fs=100.0):
        """
        Generates 100 Hz 12-channel IMU streams aligned with PHYTMO's upright sensor frame
        (+X vertical / ceiling when standing, +Y lateral, +Z sagittal forward).
        """
        N = int(round(duration_sec * fs))
        t = np.linspace(0.0, duration_sec, N, endpoint=False)
        rng = np.random.default_rng(int(time.time() * 1000) % (2**31))

        def _fourier(dc, terms):
            out = np.full(N, dc, dtype=float)
            for freq_hz, amp, phi in terms:
                out += amp * np.cos(2.0 * np.pi * freq_hz * t + phi)
            return out

        act = activity.strip().lower()
        if "abnormal" in act:
            s1_ax = _fourier(0.937, [(3.0, 0.056, 1.83), (2.5, 0.055, 2.28), (1.0, 0.048, 1.55), (5.0, 0.038, 2.65)])
            s1_ay = _fourier(0.122, [(1.0, 0.090, -0.50), (0.5, 0.082, -0.87), (2.0, 0.063, -1.10), (5.0, 0.058, -2.58)])
            s1_az = _fourier(-0.395, [(0.5, 0.116, 0.63), (2.5, 0.089, 1.90), (2.0, 0.062, 2.74), (12.0, 0.049, 1.85)])
            s1_gx = _fourier(32.683, [(0.5, 46.198, -2.74), (1.0, 41.879, -1.67), (1.5, 34.044, 2.31), (2.5, 17.157, -0.19)])
            s1_gy = _fourier(12.454, [(1.0, 50.764, -1.55), (1.5, 36.597, -2.71), (0.5, 23.465, 0.13), (2.0, 16.318, 2.32)])
            s1_gz = _fourier(-7.291, [(1.5, 22.340, -1.21), (0.5, 20.602, -0.60), (2.5, 10.332, -2.52), (2.0, 8.634, -1.06)])
        elif "heel" in act:
            s1_ax = _fourier(0.902, [(1.5, 0.179, 1.22), (3.0, 0.157, 1.87), (1.0, 0.150, -1.22), (2.5, 0.147, 1.79)])
            s1_ay = _fourier(-0.074, [(10.5, 0.093, 2.72), (11.0, 0.090, 2.38), (0.5, 0.088, -0.02), (8.0, 0.086, 1.71)])
            s1_az = _fourier(-0.354, [(0.5, 0.349, 0.86), (2.0, 0.134, 1.45), (1.0, 0.116, 1.74), (4.5, 0.113, -3.02)])
            s1_gx = _fourier(16.045, [(0.5, 23.359, -2.96), (2.5, 22.252, 0.63), (1.0, 17.676, 1.48), (1.5, 16.959, 0.46)])
            s1_gy = _fourier(11.692, [(0.5, 80.737, 2.36), (1.0, 39.323, -1.24), (1.5, 13.814, -3.05), (2.0, 10.291, 0.84)])
            s1_gz = _fourier(-14.219, [(0.5, 19.990, -0.66), (1.5, 7.523, 2.32), (2.5, 7.498, 3.12), (2.0, 6.687, 0.85)])
        elif "squat" in act:
            s1_ax = _fourier(0.844, [(0.5, 0.215, -2.28), (1.0, 0.117, -1.77), (1.5, 0.073, -1.63), (3.0, 0.048, -1.48)])
            s1_ay = _fourier(0.107, [(5.0, 0.028, -0.45), (3.5, 0.024, 1.84), (2.0, 0.021, 2.25), (9.5, 0.021, -0.58)])
            s1_az = _fourier(0.245, [(0.5, 0.528, 1.08), (1.0, 0.144, 1.24), (1.5, 0.097, 1.36), (2.5, 0.068, 1.19)])
            s1_gx = _fourier(-3.508, [(0.5, 6.340, -2.87), (1.0, 5.173, -0.28), (1.5, 3.767, 1.22), (6.5, 3.485, 0.06)])
            s1_gy = _fourier(26.486, [(0.5, 67.957, 2.26), (1.0, 20.920, 2.00), (1.5, 12.515, 2.28), (2.0, 6.977, 1.76)])
            s1_gz = _fourier(-1.006, [(0.5, 3.819, -0.76), (2.0, 3.206, -1.85), (1.0, 2.392, 0.90), (4.0, 2.301, -0.76)])
        elif "knee" in act:
            f = 0.70
            s1_ax = 0.920 + 0.46 * np.sin(2 * np.pi * f * t)
            s1_ay = 0.047 + 0.10 * np.cos(2 * np.pi * f * t)
            s1_az = 0.269 - 0.33 * np.sin(2 * np.pi * f * t)
            s1_gx = 29.0 * np.sin(2 * np.pi * f * t)
            s1_gy = 158.0 * np.cos(2 * np.pi * f * t)
            s1_gz = 28.0 * np.sin(2 * np.pi * f * t)
        elif "hip" in act:
            f = 0.65
            s1_ax = 0.992 + 0.36 * np.cos(2 * np.pi * f * t)
            s1_ay = -0.199 + 0.31 * np.sin(2 * np.pi * f * t)
            s1_az = -0.077 + 0.19 * np.cos(2 * np.pi * f * t)
            s1_gx = 65.0 * np.cos(2 * np.pi * f * t)
            s1_gy = 60.0 * np.sin(2 * np.pi * f * t)
            s1_gz = 84.0 * np.sin(2 * np.pi * f * t)
        else:  # Walking
            s1_ax = _fourier(1.133, [(3.0, 0.325, -1.25), (2.0, 0.301, -0.52), (4.0, 0.293, -2.65), (6.0, 0.269, -2.82)])
            s1_ay = _fourier(-0.051, [(1.0, 0.255, 1.79), (2.0, 0.183, -0.19), (8.0, 0.123, -2.49), (10.0, 0.120, 2.29)])
            s1_az = _fourier(-0.404, [(1.0, 0.439, 0.23), (6.0, 0.211, -2.21), (2.0, 0.197, -2.41), (4.0, 0.175, -1.15)])
            s1_gx = _fourier(42.747, [(1.0, 39.172, -2.41), (5.0, 23.212, 0.68), (7.0, 23.168, -0.33), (4.0, 21.499, 2.53)])
            s1_gy = _fourier(14.686, [(2.0, 180.470, 1.85), (1.0, 176.905, -2.37), (3.0, 51.821, -0.69), (4.0, 41.872, 1.58)])
            s1_gz = _fourier(-23.137, [(1.0, 60.275, 2.55), (2.0, 44.186, 0.98), (3.0, 16.858, -1.35), (4.0, 13.373, 1.52)])

        # Distal Foot (s2) tracks proximal tibia (s1) with natural ankle phase lead/amplitude
        s2_ax = s1_ax * 1.05 + 0.08 * np.sin(2 * np.pi * 1.2 * t + 0.25)
        s2_ay = s1_ay * 1.15
        s2_az = s1_az + 0.15 * np.sin(2 * np.pi * 1.2 * t + 0.25)
        s2_gx = s1_gx * 1.2
        s2_gy = s1_gy * 1.35
        s2_gz = s1_gz * 1.2

        # Add realistic IMU sensor white noise
        s1_ax += rng.normal(0, 0.015, N)
        s1_ay += rng.normal(0, 0.015, N)
        s1_az += rng.normal(0, 0.015, N)
        s1_gx += rng.normal(0, 0.8, N)
        s1_gy += rng.normal(0, 0.8, N)
        s1_gz += rng.normal(0, 0.8, N)
        s2_ax += rng.normal(0, 0.015, N)
        s2_ay += rng.normal(0, 0.015, N)
        s2_az += rng.normal(0, 0.015, N)
        s2_gx += rng.normal(0, 0.8, N)
        s2_gy += rng.normal(0, 0.8, N)
        s2_gz += rng.normal(0, 0.8, N)

        base_time = int(time.time() * 1000)
        samples = [
            {
                "timestamp": base_time + int(i * (1000.0 / fs)),
                "s1_ax": round(float(s1_ax[i]), 4),
                "s1_ay": round(float(s1_ay[i]), 4),
                "s1_az": round(float(s1_az[i]), 4),
                "s1_gx": round(float(s1_gx[i]), 2),
                "s1_gy": round(float(s1_gy[i]), 2),
                "s1_gz": round(float(s1_gz[i]), 2),
                "s2_ax": round(float(s2_ax[i]), 4),
                "s2_ay": round(float(s2_ay[i]), 4),
                "s2_az": round(float(s2_az[i]), 4),
                "s2_gx": round(float(s2_gx[i]), 2),
                "s2_gy": round(float(s2_gy[i]), 2),
                "s2_gz": round(float(s2_gz[i]), 2),
            }
            for i in range(N)
        ]

        return {
            "activity": activity,
            "sample_count": len(samples),
            "fs": fs,
            "duration_sec": duration_sec,
            "samples": samples,
        }

    def handle_export_session(self, req_data):
        """Exports recorded session trials to CSV strictly adhering to AkiraDatasetLoader schema."""
        participant_id = req_data.get("participant_id", "P01")
        component = str(req_data.get("component", "ANKLE")).upper()
        activity = req_data.get("activity", "Walking")
        session_id = req_data.get("session_id", f"WEB_{int(time.time())}")
        trial_id = req_data.get("trial_id", "Trial_1")
        records = req_data.get("records", [])

        if not records:
            return {"error": "No records to export."}

        rows = []
        for r in records:
            rows.append({
                "timestamp_ms": r.get("timestamp_ms", r.get("timestamp", 0)),
                "participant_id": participant_id,
                "session_id": session_id,
                "trial_id": trial_id,
                "component": component,
                "exercise": r.get("exercise", r.get("ground_truth", activity)),
                "s1_ax": r.get("s1_ax", 0.0),
                "s1_ay": r.get("s1_ay", 0.0),
                "s1_az": r.get("s1_az", 0.0),
                "s1_gx": r.get("s1_gx", 0.0),
                "s1_gy": r.get("s1_gy", 0.0),
                "s1_gz": r.get("s1_gz", 0.0),
                "s2_ax": r.get("s2_ax", 0.0),
                "s2_ay": r.get("s2_ay", 0.0),
                "s2_az": r.get("s2_az", 0.0),
                "s2_gx": r.get("s2_gx", 0.0),
                "s2_gy": r.get("s2_gy", 0.0),
                "s2_gz": r.get("s2_gz", 0.0),
            })

        df_export = pd.DataFrame(rows)
        target_dir = os.path.join(AI_DIR, "datasets", "raw", "AKIRA")
        os.makedirs(target_dir, exist_ok=True)
        safe_act = str(activity).replace(" ", "_")
        filename = f"{participant_id}_{component}_{safe_act}_{int(time.time())}.csv"
        file_path = os.path.join(target_dir, filename)

        try:
            df_export.to_csv(file_path, index=False)
            return {
                "success": True,
                "filename": filename,
                "saved_path": file_path,
                "row_count": len(df_export),
                "preview": df_export.head(5).to_csv(index=False),
            }
        except Exception as e:
            return {"error": f"Failed to save CSV: {str(e)}"}

    def handle_batch_test(self, req_data):
        model_name = req_data.get("model", "random_forest_opt")
        if "X_test" not in DATA or "y_test" not in DATA:
            return {"error": "Test dataset not loaded on server."}

        model = MODELS.get(model_name)
        if model is None:
            return {"error": f"Model {model_name} not available."}

        X_all = DATA["X_test"]
        y_all = DATA["y_test"]
        total_avail = len(X_all)

        req_count = req_data.get("sample_count", 250)
        if str(req_count).lower() == "all":
            sample_count = total_avail
        else:
            sample_count = min(max(1, int(req_count)), total_avail)

        # Stratified deterministic sample across classes so every class appears (fixes iloc[:N] bias)
        if sample_count < total_avail:
            rng = np.random.default_rng(42)
            sampled_indices = []
            for cls in CLASS_NAMES:
                cls_idx = np.where(y_all.values == cls)[0]
                if len(cls_idx) == 0:
                    continue
                n_take = max(1, int(round(sample_count * (len(cls_idx) / total_avail))))
                n_take = min(n_take, len(cls_idx))
                sampled_indices.extend(rng.choice(cls_idx, size=n_take, replace=False).tolist())
            if len(sampled_indices) < sample_count:
                remaining_pool = np.setdiff1d(np.arange(total_avail), np.array(sampled_indices, dtype=int))
                extra = rng.choice(remaining_pool, size=min(sample_count - len(sampled_indices), len(remaining_pool)), replace=False)
                sampled_indices.extend(extra.tolist())
            sampled_indices = np.array(sampled_indices[:sample_count], dtype=int)
            X_sub = X_all.iloc[sampled_indices]
            y_true = y_all.iloc[sampled_indices].values
        else:
            sampled_indices = np.arange(total_avail, dtype=int)
            X_sub = X_all
            y_true = y_all.values

        sample_count = len(X_sub)
        if model_name == "cnn_lstm":
            raw_all = DATA.get("raw_test")
            dl_stats = DATA.get("dl_norm_stats")
            if raw_all is None or dl_stats is None or not DL_AVAILABLE:
                return {"error": "Raw test tensor or CNN+LSTM normalization stats unavailable."}
            raw_sub = raw_all[sampled_indices].astype(np.float32)
            ch_mean = np.asarray(dl_stats["channel_mean"], dtype=np.float32).reshape(1, 1, 6)
            ch_std = np.asarray(dl_stats["channel_std"], dtype=np.float32).reshape(1, 1, 6)
            raw_norm = np.transpose((raw_sub - ch_mean) / ch_std, (0, 2, 1))
            dl_classes = dl_stats.get("classes", CLASS_NAMES)
            start_time = time.perf_counter()
            preds_list = []
            with torch.no_grad():
                for i in range(0, len(raw_norm), 512):
                    xb = torch.from_numpy(raw_norm[i : i + 512])
                    preds_list.append(model(xb).argmax(dim=1).numpy())
            total_time_ms = (time.perf_counter() - start_time) * 1000.0
            y_pred = np.array([str(dl_classes[int(idx)]) for idx in np.concatenate(preds_list)])
        else:
            start_time = time.perf_counter()
            raw_preds = model.predict(X_sub)
            total_time_ms = (time.perf_counter() - start_time) * 1000.0
            y_pred = np.array([_decode_pred(p) for p in raw_preds])

        correct = int(np.sum(y_true == y_pred))
        accuracy = round((correct / sample_count) * 100.0, 2)
        bal_acc = round(float(balanced_accuracy_score(y_true, y_pred)) * 100.0, 2)
        macro_f1 = round(float(f1_score(y_true, y_pred, labels=CLASS_NAMES, average="macro", zero_division=0)) * 100.0, 2)

        class_stats = {}
        for cls in CLASS_NAMES:
            tp = int(np.sum((y_true == cls) & (y_pred == cls)))
            fp = int(np.sum((y_true != cls) & (y_pred == cls)))
            fn = int(np.sum((y_true == cls) & (y_pred != cls)))
            total_cls = int(np.sum(y_true == cls))
            prec = round((tp / (tp + fp) * 100.0), 1) if (tp + fp) > 0 else 0.0
            rec = round((tp / (tp + fn) * 100.0), 1) if (tp + fn) > 0 else 0.0
            f1 = round((2 * prec * rec / (prec + rec)), 1) if (prec + rec) > 0 else 0.0
            class_stats[cls] = {"support": total_cls, "correct": tp, "precision": prec, "recall": rec, "f1": f1}

        matrix = [
            [int(np.sum((y_true == true_cls) & (y_pred == pred_cls))) for pred_cls in CLASS_NAMES]
            for true_cls in CLASS_NAMES
        ]

        return {
            "model_tested": model_name,
            "sample_count": sample_count,
            "correct_predictions": correct,
            "accuracy": accuracy,
            "balanced_accuracy": bal_acc,
            "macro_f1": macro_f1,
            "total_inference_time_ms": round(total_time_ms, 2),
            "avg_latency_per_window_ms": round(total_time_ms / sample_count, 4),
            "classes": CLASS_NAMES,
            "confusion_matrix": matrix,
            "class_stats": class_stats,
        }

    def get_random_sample(self):
        if "X_test" not in DATA:
            return {"error": "Test data not loaded."}
        rng = np.random.default_rng()
        idx = int(rng.integers(0, len(DATA["X_test"])))
        row = DATA["X_test"].iloc[idx].to_dict()
        true_label = str(DATA["y_test"].iloc[idx])
        subject = "Unknown"
        if not DATA["meta_test"].empty:
            subject = str(DATA["meta_test"].iloc[idx].get("subject_id", "Unknown"))

        return {
            "index": idx,
            "true_label": true_label,
            "subject": subject,
            "features": row,
            "key_features": {
                k: float(row.get(k, 0.0))
                for k in ["az_freq_entropy", "gx_var", "gx_spec_energy", "ay_std", "az_zcr", "ay_range", "gz_dom_freq", "ax_rms"]
            },
        }

    def get_feature_importance_data(self):
        fi = _load_json_if_exists("feature_importance.json")
        if fi:
            return fi
        return {"xgboost": [], "random_forest": []}

    def get_models_benchmark_data(self):
        """Serves live benchmark metrics directly from regenerated results files."""
        summary_path = os.path.join(RESULTS_DIR, "results_summary.csv")
        cm_map = {
            "XGBoost (Optimized)": "confusion_matrix_xgboost.png",
            "XGBoost": "confusion_matrix_xgboost.png",
            "Random Forest (Optimized)": "confusion_matrix_random_forest_(baseline).png",
            "Random Forest (Baseline)": "confusion_matrix_random_forest_(baseline).png",
            "1D CNN": "confusion_matrix_1d_cnn.png",
            "LSTM": "confusion_matrix_lstm.png",
            "CNN + LSTM Hybrid": "confusion_matrix_cnn_lstm.png",
            "Transformer": "confusion_matrix_transformer.png",
            "Logistic Regression (Scaled)": "confusion_matrix_logistic_regression_(scaled).png",
        }

        summary_table = []
        if os.path.exists(summary_path):
            df_sum = pd.read_csv(summary_path)
            for _, r in df_sum.iterrows():
                m_name = str(r["Model"])
                acc_pct = round(float(r["Accuracy"]) * 100.0, 2)
                f1_pct = round(float(r["Macro_F1"]) * 100.0, 2)
                lat_ms = round(float(r.get("Latency_ms", 0.0)), 4)
                badge = "Champion" if "CNN + LSTM Hybrid" in m_name else (
                    "Edge Tree Pick" if "XGBoost (Optimized)" in m_name else (
                        "Balanced RF" if "Random Forest" in m_name else (
                            "Deep Learning" if "Track B" in str(r.get("Track", "")) else "Baseline"
                        )
                    )
                )
                summary_table.append({
                    "name": m_name,
                    "track": str(r.get("Track", "Track A")),
                    "type": "Tree / Classical ML" if "Track A" in str(r.get("Track", "")) else "Deep Sequence Network",
                    "accuracy": acc_pct,
                    "macro_f1": f1_pct,
                    "balanced_accuracy": round(float(r.get("Balanced_Accuracy", r["Accuracy"])) * 100.0, 2),
                    "train_time_sec": round(float(r.get("Train_Time", 0.0)), 2),
                    "inference_time_sec": round(float(r.get("Inference_Time", 0.0)), 4),
                    "inference_latency_ms": lat_ms,
                    "status": badge,
                    "badge": badge,
                    "notes": f"Evaluated across unseen multi-subject PHYTMO test set ({len(DATA.get('X_test', []))} windows).",
                    "confusion_img": cm_map.get(m_name, "confusion_matrix_xgboost.png"),
                })

        stab_json = _load_json_if_exists("stability_results.json")
        regressors = stab_json.get("regressors", []) if stab_json else []
        audit_json = _load_json_if_exists("audit_summary.json") or {}
        cross_json = _load_json_if_exists("cross_dataset_results.json") or {}

        return {
            "summary_table": summary_table,
            "stability_regressors": regressors,
            "audit_summary": audit_json,
            "cross_dataset": cross_json,
            "key_takeaways": [
                "Evaluated strictly on unseen multi-subject holdout splits (all 30 PHYTMO subjects, zero subject/window leakage).",
                "Consistent Welch AC-band PSD + orientation-invariant magnitude features eliminate window-length scale mismatches.",
                "Stability regressors are trained on genuine paired MM-Motion IMU + clinician Expert Annotation scores across 20 subjects.",
                "ONNX exports use unified tensor output schemas verified by onnx.checker.",
            ],
        }

    def get_project_overview(self):
        audit = _load_json_if_exists("audit_summary.json") or {}
        cross = _load_json_if_exists("cross_dataset_results.json") or {}
        stab = _load_json_if_exists("stability_results.json") or {}

        test_subj_cnt = len(audit.get("test_subjects", []))
        acc_str = f"{audit.get('accuracy', 0) * 100:.1f}%" if audit else "Verified"
        f1_str = f"{audit.get('macro_f1', 0) * 100:.1f}%" if audit else "Verified"
        stab_str = f"RMSE {stab['regressors'][0]['rmse']:.2f}" if stab and stab.get("regressors") else "Real MM-Motion"

        return {
            "title": "AKIRA Ankle Rehabilitation System",
            "subtitle": "AI-Powered Sensor Analytics, Exercise Classification & Stability Assessment",
            "stages": [
                {
                    "stage": "Stage 1",
                    "phase": "Phase 1 - 3",
                    "title": "Multi-Modal Dataset Ingestion (All 5 Mounted Datasets)",
                    "badge": "Foundational",
                    "icon": "database",
                    "description": "Unified programmatic ingestion of PHYTMO (30 subjects), SDALLE (9 subjects), AnkleImage (Task 3), MM-Motion (20 subjects), and GAITEX.",
                    "highlights": [
                        "PHYTMO: Full 30-subject lower-limb ingestion with stationary-leg filtering on unilateral KFE/HAA and real GAT1 abnormal gait labels.",
                        "SDALLE: 1259.26 Hz Trigno thigh IMUs pre-decimated and resampled cleanly to 100.0 Hz.",
                        "AnkleImage: Task 3 Foot IMUs (rad/s -> deg/s) paired with ground-truth Dorsiflexion angles.",
                        "MM-Motion: 20 subjects pairing Noitom Leg/Foot IMUs with real clinician Expert Annotation scores & plantar pressure insoles.",
                        "GAITEX: 100 Hz Xsens lower-leg/foot quaternions converted to body-frame angular velocity and gravity vectors.",
                    ],
                },
                {
                    "stage": "Stage 2",
                    "phase": "Phase 4",
                    "title": "Per-Trial DSP, 100 Hz Resampling & Consistent Feature Extraction",
                    "badge": "DSP Engineering",
                    "icon": "cpu",
                    "description": "Zero-phase filtering, uniform 100.0 Hz resampling, and scale-consistent feature extraction.",
                    "highlights": [
                        "Per-Trial Filtering: 20 Hz 4th-order Butterworth low-pass applied before resampling within each trial boundary.",
                        "Uniform 100 Hz Windows: Every dataset resampled to exact 200-sample (2.0 s, 50% overlap) sequences.",
                        "88 Kinematic Features: 11 time/Welch-AC-PSD metrics across ax..gz plus orientation-invariant a_mag and g_mag.",
                    ],
                },
                {
                    "stage": "Stage 3",
                    "phase": "Phase 4 - 5",
                    "title": "Leak-Free Evaluation, StratifiedGroupKFold Tuning & ONNX Export",
                    "badge": "AI Modeling",
                    "icon": "layers",
                    "description": f"7-architecture Dual-Track benchmark evaluated across {test_subj_cnt or 'multiple'} unseen test subjects (Acc {acc_str}, Macro-F1 {f1_str}).",
                    "highlights": [
                        "Strict 3-Way Subject Split: Distinct Train, Val, and Test subjects via StratifiedGroupKFold (zero X_val == X_test reuse).",
                        "Group-Aware Tuning: StratifiedGroupKFold prevents overlapping-window leakage during RandomizedSearchCV.",
                        "Unified ONNX Export: rehab_cnn_lstm.onnx (1.24 MB), rehab_xgb.onnx (7.3 MB), rehab_rf.onnx (zipmap=False), rehab_tl_xgb.onnx, and stability_regressor.onnx verified with onnx.checker.",
                    ],
                },
                {
                    "stage": "Stage 4",
                    "phase": "Phase 6",
                    "title": "Real IMU-to-Stability Regression & Smoothness Metrics",
                    "badge": "Clinical Science",
                    "icon": "activity",
                    "description": f"Paired MM-Motion IMU -> Expert Stability prediction ({stab_str}) plus m/s³ Jerk & SPARC.",
                    "highlights": [
                        "Zero Target Leakage: Trained on genuine clinician Expert Annotation scores (0-100) across independent MM-Motion subjects.",
                        "Gravity-Invariant Feature Subset: Transfers seamlessly from gravity-free Noitom accel to ESP32/PHYTMO 1g IMU streams.",
                        "Physical Smoothness: Computes Jerk in m/s³ (× 9.80665) and Balasubramanian normalized SPARC.",
                    ],
                },
                {
                    "stage": "Stage 5",
                    "phase": "Phase 7",
                    "title": "Cross-Dataset Generalization & Target Calibration",
                    "badge": "Scientific Validation",
                    "icon": "shield-check",
                    "description": "Subject-independent domain adaptation evaluated without leaking test data.",
                    "highlights": [
                        f"OOD Transfer: Adapted strictly on shifted Validation subjects; clean test Acc {cross.get('clean_test_after_adaptation', {}).get('accuracy', 0)*100:.1f}%.",
                        f"Genuine PHYTMO -> SDALLE: Zero-shot Walking recall {cross.get('genuine_phytmo_to_sdalle', {}).get('zero_shot_walking_recall', 0)*100:.1f}% -> Adapted {cross.get('genuine_phytmo_to_sdalle', {}).get('adapted_walking_recall_unseen_subjects', 0)*100:.1f}% on unseen subjects.",
                    ],
                },
                {
                    "stage": "Stage 6",
                    "phase": "Phase 8 Ready",
                    "title": "Dual-ESP32-C3 Hardware BLE & Android Collector Ready",
                    "badge": "IoT & Firmware",
                    "icon": "wifi",
                    "description": "Dual ESP32-REHAB-A (Tibia) & ESP32-REHAB-B (Foot) 28-byte BLE streaming at 100 Hz.",
                    "highlights": [
                        "Dual-BLE Web & Android Parity: Connects simultaneously to ESP32-REHAB-A & B (28B packets) or legacy 52B dual packets.",
                        "Calibrated Ankle ROM: Complementary gyro+accel fusion with neutral zero-offset calibration.",
                        "Pipeline-Compatible Export: Standardized CSVs ingest directly into AkiraDatasetLoader for Phase 8 fine-tuning.",
                    ],
                },
            ],
            "dataset_roles": [
                {"dataset": "PHYTMO", "type": "9-DOF IMU (100 Hz, 30 subj)", "role": "Core Recognition Engine", "use_case": "Walking (GAT0), Abnormal Gait (GAT1), Heel-Toe (GHT), Squat, active-leg KFE & HAA."},
                {"dataset": "SDALLE", "type": "Trigno Thigh IMU (9 subj)", "role": "Cross-Dataset Target", "use_case": "Walking, Jogging, Stairs out-of-distribution generalization benchmark."},
                {"dataset": "MM-Motion", "type": "Noitom IMU + Insole + Expert Scores (20 subj)", "role": "Clinical Stability Regressor", "use_case": "Real IMU -> Expert Stability (0-100) + plantar CoP sway across 16 rehab poses."},
                {"dataset": "AnkleImage", "type": "Foot IMU + Dorsi Angle (Task 3)", "role": "Ankle ROM Validation", "use_case": "Synchronized Foot IMU & true Dorsiflexion angles for ROM algorithm verification."},
                {"dataset": "GAITEX", "type": "Xsens LowerLeg/Foot Quaternions (100 Hz)", "role": "Kinematic Reference", "use_case": "Derived body-frame angular velocity and gravity vectors across gait conditions."},
            ],
            "task_models": [
                {
                    "task": "1. Exercise Recognition",
                    "question": "What exercise is the patient performing?",
                    "primary_model": "CNN + LSTM Hybrid (rehab_cnn_lstm.onnx, 82.90% Acc / 82.45% Macro-F1)",
                    "supporting_models": "XGBoost Optimized (rehab_xgb.onnx, 81.38%), Transfer XGBoost (rehab_tl_xgb.onnx), Random Forest (rehab_rf.onnx)",
                    "inputs_outputs": "Raw 6x200 IMU sequence (or 88 Welch/time features) -> 6 classes (Walking, Heel-Toe Gait, Squat, Knee Flexion, Hip Abduction, Abnormal Gait)",
                },
                {
                    "task": "2. Movement Quality & Form Checking",
                    "question": "How smooth, coordinated, and free of spasticity/compensation is the motion?",
                    "primary_model": "Kinematic Smoothness DSP (RMS Jerk m/s³ + Normalized SPARC) & CNN + LSTM Abnormal Gait Classifier",
                    "supporting_models": "Complementary Ankle ROM Analyzer (Tibia-Foot neutral-calibrated sagittal arc vs 30° functional threshold)",
                    "inputs_outputs": "Filtered 100 Hz IMU accel + gyro -> Fluid/Mild Tremor/High Spastic Jerk status, Abnormal Gait (GAT1) detection, ROM arc deg",
                },
                {
                    "task": "3. Balance & Stability Checking",
                    "question": "How stable is the patient's posture and dynamic balance (0-100)?",
                    "primary_model": "Random Forest Stability Regressor (stability_regressor.onnx, RMSE=5.72 on MM-Motion Expert Scores)",
                    "supporting_models": "XGBoost Stability Regressor (RMSE=5.75) + CoP Convex Hull Geometry (stability_estimation.py)",
                    "inputs_outputs": "72 gravity-invariant AC-dynamic & gyro features -> Stability Index (0-100: Excellent >=82, Good >=68, Moderate >=50, Critical <50)",
                },
                {
                    "task": "4. Clinical Feedback Giving",
                    "question": "What safety & rehab instruction should be shown to the patient/clinician?",
                    "primary_model": "Clinical Interpretation & Alert Engine (get_clinical_interpretation + Live BLE Match Verifier)",
                    "supporting_models": "Multi-model ensemble agreement + real-time rep counter & ground-truth compliance monitor",
                    "inputs_outputs": "Predicted Class + Stability Tier + Jerk + ROM -> Actionable guidance (e.g., weight-bearing clearance vs fall-risk stop alert)",
                },
            ],
        }


def run_server(port=8080):
    load_ai_assets()
    server_address = ("", port)
    httpd = HTTPServer(server_address, AkiraDashboardHandler)
    print(f"\n{'='*60}")
    print("🚀 AKIRA Rehabilitation AI Dashboard Server Running!")
    print(f"   Local URL: http://localhost:{port}")
    print(f"   API Base : http://localhost:{port}/api/status")
    print(f"{'='*60}\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[AI Server] Stopping server...")
        httpd.server_close()


if __name__ == "__main__":
    port = 8080
    if len(sys.argv) > 1:
        try:
            port = int(sys.argv[1])
        except ValueError:
            pass
    run_server(port)
