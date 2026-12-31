# Phase 4: Model Evaluation and Results Analysis

## 1. Experimental Setup
* **Task:** 6-class lower-limb exercise recognition (`Abnormal Gait`, `Heel-Toe Gait`, `Hip Abduction`, `Knee Flexion`, `Squat`, `Walking`) across all 30 PHYTMO subjects.
* **Dataset Split:** Strict 3-way `StratifiedGroupKFold` subject-independent split (`Train`: 45,252 windows / 19 subjects; `Val`: 14,071 windows / 5 subjects; `Test`: 13,851 windows / 6 subjects).
* **Input Standardization:** Uniform 100.0 Hz resampling (`200` samples per 2.0 s window, 50% overlap), 20 Hz per-trial zero-phase Butterworth filtering, 88 time + Welch AC-PSD + magnitude features (Track A), and 6-channel training-normalized tensors (Track B).

## 2. Quantitative Results (`n = 13,851` Unseen Test Windows)
| Rank | Model | Track | Accuracy | Balanced Acc | Macro-F1 | Train Time | Latency/Window |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | **CNN + LSTM Hybrid** | B (Raw Series) | **82.90%** | **82.19%** | **82.45%** | 946.9 s | 0.5868 ms |
| 2 | **XGBoost (Optimized)** | A (Engineered) | **81.38%** | **80.30%** | **80.30%** | 782.2 s | **0.0140 ms** |
| 3 | **XGBoost (Baseline)** | A (Engineered) | 80.41% | 79.42% | 79.38% | 70.4 s | 0.0104 ms |
| 4 | **Random Forest (Baseline)** | A (Engineered) | 79.61% | 78.41% | 78.45% | 15.4 s | 0.0232 ms |
| 5 | **Random Forest (Optimized)** | A (Engineered) | 79.65% | 78.33% | 78.39% | 347.5 s | 0.0221 ms |
| 6 | **1D CNN** | B (Raw Series) | 79.39% | 78.38% | 78.39% | 497.5 s | 0.2568 ms |
| 7 | **Transformer** | B (Raw Series) | 78.62% | 77.57% | 77.47% | 6407.9 s | 1.0631 ms |
| 8 | **Logistic Regression (Scaled)** | A (Engineered) | 75.68% | 74.43% | 74.43% | 39.5 s | **0.0036 ms** |
| 9 | **LSTM** | B (Raw Series) | 72.85% | 71.28% | 71.60% | 2717.1 s | 1.5681 ms |

## 3. Conclusions
1. **Both Tracks Generalize Strong Multi-Subject Representations:** With clean active-limb filtering, consistent Welch AC-PSD features, channel standardization, and class-weighted objectives, both Track B (`CNN + LSTM Hybrid`, 82.45% Macro-F1) and Track A (`XGBoost (Optimized)`, 80.30% Macro-F1) generalize reliably across unseen participants.
2. **Edge Deployment Tradeoff:** `XGBoost (Optimized)` achieves within ~2.15% Macro-F1 of `CNN + LSTM Hybrid` while running **~42× faster** (`0.014 ms` vs `0.587 ms` per window) and exporting cleanly to `rehab_xgb.onnx` (7.3 MB).
