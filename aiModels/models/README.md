# AKIRA AI Model Repository & Architecture Taxonomy

This directory houses all trained, tuned, and ONNX-exported models for the **AKIRA Rehabilitation System** (Phases 1–7 rebuilt cleanly across all 30 PHYTMO subjects, 20 MM-Motion subjects, 9 SDALLE subjects, AnkleImage Task 3, and GAITEX):

```text
aiModels/models/
├── recognition/                  # Exercise Articulation & Movement Classification (88 Features / 6-ch Raw)
│   ├── best_xgboost.pkl          # Tuned XGBoost (81.38% Acc, 80.30% Macro-F1 across 6 unseen subjects)
│   ├── best_random_forest.pkl    # Tuned Balanced Random Forest (79.65% Acc, 78.39% Macro-F1)
│   ├── transfer_learned_xgboost.pkl # Domain-adapted XGBoost calibrated strictly on validation subjects
│   ├── track_a_best_xgboost.pkl  # Baseline Track A XGBoost (80.41% Acc, 79.38% Macro-F1)
│   ├── best_dl_model.pt          # Best Track B Deep Sequence Model (CNN + LSTM Hybrid: 82.90% Acc, 82.45% Macro-F1)
│   └── label_encoder.pkl         # Label mapping for 6 rehabilitation classes
│
├── stability/                    # Postural Stability & Movement Quality (72 Gravity-Invariant Features)
│   ├── best_stability_regressor.pkl  # Random Forest Regressor trained on MM-Motion Expert Scores (RMSE=5.72, MAE=4.47)
│   └── stability_regressor_xgb.pkl   # Lightweight XGBoost Regressor (RMSE=5.75, MAE=4.48)
│
├── mobile/                       # Verified ONNX Exports (unified tensor outputs, checked via onnx.checker)
│   ├── rehab_cnn_lstm.onnx       # 1.24 MB CNN + LSTM Hybrid ONNX (Champion, [N, 6, 200] raw seq + baked norm)
│   ├── rehab_xgb.onnx            # 7.3 MB XGBoost ONNX (88 features)
│   ├── rehab_tl_xgb.onnx         # 7.5 MB Transfer-Learned XGBoost ONNX (88 features)
│   ├── rehab_rf.onnx             # 144 MB Random Forest ONNX (zipmap=False, 88 features)
│   └── stability_regressor.onnx  # 4.3 MB Stability Regressor ONNX (72 features)

└── optimized/                    # Synchronized mirror of active recognition & stability models
```

---

## 1. AI Models Mapped by Clinical Task

| Clinical Task | Question Answered | Primary Model / Engine | Supporting Models | Inputs → Outputs |
| :--- | :--- | :--- | :--- | :--- |
| **1. Exercise Recognition** | What exercise is the patient performing? | **CNN + LSTM Hybrid** (`rehab_cnn_lstm.onnx`, **82.90% Acc / 82.45% Macro-F1**) | `best_xgboost.pkl` (`rehab_xgb.onnx`, 81.38%), `transfer_learned_xgboost.pkl`, `best_random_forest.pkl` | `[N, 6, 200]` 100 Hz sequence (or 88 features) → 6 classes (`Walking`, `Heel-Toe Gait`, `Squat`, `Knee Flexion`, `Hip Abduction`, `Abnormal Gait`) |
| **2. Movement Quality Checking** | How smooth, tremor-free, and form-accurate is the motion? | **Smoothness DSP** (`RMS Jerk m/s³` + Normalized `SPARC`) + **`CNN + LSTM` Abnormal Gait Classifier** | Complementary Tibia-Foot **Ankle ROM Analyzer** (vs 30° functional range) | Filtered `100 Hz` IMU → Smoothness tier (`Fluid & Coordinated`, `Mild Tremor`, `High Spastic Jerk`), `GAT1` impaired-gait flag, ROM arc |
| **3. Balance & Stability Checking** | How stable is the patient's posture / balance (0–100)? | **Random Forest Stability Regressor** (`stability_regressor.onnx`, **RMSE 5.72**, 72 gravity-invariant features) | `stability_regressor_xgb.pkl` (`RMSE 5.75`) + `stability_estimation.py` CoP Convex Hull | 72 gravity-invariant AC + gyro features → Stability Index `0–100` (trained on paired MM-Motion clinician Expert Scores) |
| **4. Feedback Giving** | What safety & coaching guidance should be shown? | **Clinical Interpretation & Alert Engine** (`get_clinical_interpretation()` + Live BLE Match Verifier) | Ensemble consensus voting + ground-truth session accuracy tracker | Class + Stability Tier (`Excellent ≥82`, `Good ≥68`, `Moderate ≥50`, `Critical <50`) + Smoothness + ROM → Safety & rehab guidance |

---

## 2. Architecture Tradeoffs: `CNN + LSTM Hybrid` vs `XGBoost (Optimized)`

| Dimension | `CNN + LSTM Hybrid` (`rehab_cnn_lstm.onnx`) | `XGBoost (Optimized)` (`rehab_xgb.onnx`) |
| :--- | :--- | :--- |
| **Role** | **Primary Champion**: End-to-end raw `6×200` temporal learning with baked channel standardization (`Phase 8` trainer: `train_phase8_cnn_lstm.py`). | **Fast Edge Tree Alternative**: 88 hand-crafted time/Welch-PSD features with SHAP explainability and rapid continued-boosting adaptation. |
| **Unseen Test Performance** | **82.90% Accuracy / 82.45% Macro-F1** across 6 unseen subjects (`13,851` windows). | **81.38% Accuracy / 80.30% Macro-F1** across the same 6 unseen subjects. |
| **Mobile Footprint & Latency** | **1.24 MB ONNX**, `0.587 ms/window` (no 88-feature DSP required). | **7.3 MB ONNX**, `0.014 ms` tree pass (after 88-feature extraction). |

---

## 3. Multi-Task Hierarchy

1. **Exercise Recognition (Classification)**:
   - Classes: `['Abnormal Gait', 'Heel-Toe Gait', 'Hip Abduction', 'Knee Flexion', 'Squat', 'Walking']`
   - `Abnormal Gait` maps to PHYTMO `GAT1` (foot-dragging / impaired gait), while unilateral `KFE`/`HAA` trials exclude stationary contralateral legs.
2. **Movement Quality & Postural Stability (Regression & Clinical DSP)**:
   - `best_stability_regressor.pkl`: Trained on real paired `MM-Motion` lower-limb IMU signals and clinical `Expert Annotation Results.xlsx` scores (0–100) across 20 subjects using gravity-invariant AC-dynamic + gyro features.
   - **RMS Jerk (`m/s³`) & SPARC**: Computed directly in physical SI units (`× 9.80665`) and Balasubramanian normalized spectral arc length.
3. **Joint Range of Motion (ROM)**:
   - Complementary-filtered relative sagittal angle between Tibia (`ESP32-REHAB-A`) and Foot (`ESP32-REHAB-B`) with neutral zero-offset calibration (validated against `AnkleImage` Task 3 `Dorsi_angle`, `mean |r| = 0.834`).
