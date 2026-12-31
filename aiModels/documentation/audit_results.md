# Phase 4 & 5 Audit: Multi-Subject Model Validation Results

Audit executed on `aiModels/models/recognition/best_xgboost.pkl` against the strictly held-out 6-subject test split (`13,851` windows, `88` features, zero subject/window overlap with `train` or `val`).

## 1. Overall Performance Metrics
* **Accuracy:** 81.38%
* **Balanced Accuracy:** 80.30%
* **Macro-F1:** 80.30%
* **Weighted-F1:** 81.34%

## 2. Inference Latency & Model Size
* **Model Size:** 8.14 MB (`.pkl`) / 7.3 MB (`rehab_xgb.onnx`)
* **Inference Latency:** 0.0154 ms per window

## 3. Per-Class Precision, Recall & F1 (`n = 13,851`)
| Class | Precision | Recall | F1-Score | Support |
| :--- | ---: | ---: | ---: | ---: |
| **Abnormal Gait** (`GAT1`) | 67.63% | 64.88% | 66.23% | 1,945 |
| **Heel-Toe Gait** (`GHT`) | 82.30% | 78.46% | 80.33% | 2,163 |
| **Hip Abduction** (`HAA`) | 87.83% | 80.36% | 83.93% | 2,515 |
| **Knee Flexion** (`KFE`) | 91.42% | 93.84% | 92.61% | 2,498 |
| **Squat** (`SQT`) | 82.88% | 88.10% | 85.41% | 2,890 |
| **Walking** (`GAT0`) | 70.59% | 76.20% | 73.29% | 1,840 |

## 4. Subject-Level Variance (6 Unseen Subjects)
Test subjects: `PHYTMO_A01`, `PHYTMO_A08`, `PHYTMO_D03`, `PHYTMO_D04`, `PHYTMO_D05`, `PHYTMO_E03`.
* **Mean Subject Accuracy:** 82.63% ± 5.55%
* **Mean Subject Macro-F1:** 74.63% ± 6.44%

## Summary
Replacing the 3-subject subset, removing stationary-leg unilateral sensor pollution, fixing `GIS` → `GAT1` abnormal gait taxonomy, enforcing uniform 100 Hz resampling, and using `StratifiedGroupKFold` CV raised unseen multi-subject Macro-F1 from **20.89%** to **80.30%** with zero data leakage. Ready for **Phase 8 (AKIRA custom dual-IMU data collection & ankle-specific fine-tuning)**.
