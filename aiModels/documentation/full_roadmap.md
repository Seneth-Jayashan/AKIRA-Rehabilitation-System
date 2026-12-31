# AKIRA Rehabilitation System - Full R&D Roadmap

## Phase 1: Project Initialization & Data Acquisition
- [x] Repository structure setup and external dataset symlinks verified
- [x] Python dependencies audited and automated `unittest` suite added

## Phase 2 & 3: Dataset Auditing & Understanding
- [x] Verified actual schemas, sampling rates, units, and file formats across PHYTMO (30 subj), SDALLE (9 subj), MM-Motion (20 subj), AnkleImage (Task 3), and GAITEX (5 subj)
- [x] Corrected PHYTMO `GAT1` vs `GIS` taxonomy and unilateral stationary-leg filtering

## Phase 4: Data Engineering and Baseline Models
- [x] Implemented all 5 dataset loaders (`PHYTMOLoader`, `SDALLELoader`, `MMMotionLoader`, `AnkleImageLoader`, `GaitexLoader`) + `AkiraDatasetLoader`
- [x] Per-trial 20 Hz zero-phase Butterworth filtering and uniform `100.0 Hz` resampling (`(N, 200, 6)` tensors)
- [x] Vectorized scale-consistent Welch AC-PSD + orientation-invariant magnitude feature extraction (`88` features)
- [x] Strict 3-way `StratifiedGroupKFold` subject-independent splits (19 Train / 5 Val / 6 Test subjects, zero `X_val == X_test`)
- [x] Benchmarked Track A (`XGBoost` 80.41%, `Random Forest` 79.61%, `Logistic Regression` 75.68%) and Track B (`CNN + LSTM Hybrid` 82.90% / 82.45% Macro-F1, `1D CNN` 79.39%, `Transformer` 78.62%, `LSTM` 72.85%)

## Phase 5: Optimization and Export
- [x] `StratifiedGroupKFold` hyperparameter tuning (`XGBoost (Optimized)`: 81.38% Acc / 80.30% Macro-F1, 0.014 ms/window)
- [x] SHAP & XGBoost Gain interpretability regenerated
- [x] Exported and verified ONNX models (`rehab_xgb.onnx`, `rehab_tl_xgb.onnx`, `rehab_rf.onnx` with `zipmap=False`, `stability_regressor.onnx`)

## Phase 6: Movement Quality and Stability
- [x] CoP convex-hull stability & physical `m/s³` RMS Jerk / Balasubramanian SPARC implemented
- [x] Trained real IMU-to-Stability regressors on paired MM-Motion + clinician Expert Annotation scores (20 subjects, zero target leakage)
- [x] Validated Foot IMU pitch against real `AnkleImage` Task 3 `Dorsi_angle` (`mean |r| = 0.834`)

## Phase 7: Cross-Dataset Generalization & Web Hardware Testing Prep
- [x] Leak-free OOD domain-shift adaptation (`transfer_learned_xgboost.pkl`) and genuine `PHYTMO -> SDALLE` cross-dataset transfer evaluation (`6.11%` zero-shot → `99.78%` target-adapted recall on 6 unseen subjects)
- [x] Updated Web Dashboard (`web/server.py`, `web/js/ble-controller.js`, `web/js/app.js`) for dual ESP32-REHAB-A/B 28-byte BLE packets, calibrated complementary-filtered ROM, stratified batch evaluation, and `AkiraDatasetLoader`-compatible CSV export

## Phase 8: AKIRA Hardware and Ankle-Specific Data (Next Stage)
- [x] Dual ESP32-C3 BLE firmware (`ESP32-REHAB-A` / `B`, 28B @ 100 Hz), Android collector, and Web BLE Hub ready
- [ ] Conduct pilot collection with participating members across the 11 standardized ankle exercises
- [ ] Calibrate sensors and fine-tune / retrain models on collected AKIRA dual-IMU participant-independent splits

## Phase 9: Final System Validation (Clinical Readiness)
- [ ] Integrate ONNX Runtime inference and matching Kotlin DSP/feature extractor into the Android app
- [ ] Evaluate real-time latency, reliability, and clinical validity
