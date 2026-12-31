# Phase 6: Exercise Quality & Stability Estimation

Phase 6 implements non-leaky, physically grounded movement quality and stability assessment across real datasets.

### 1. Kinematic Smoothness (RMS Jerk in `m/s³` & Normalized SPARC)
In [smoothness_metrics.py](file:///home/sjay/Documents/GitHub/AKIRA-Rehabilitation-System/aiModels/src/evaluation/smoothness_metrics.py):
* **RMS Jerk (`m/s³`)**: Scales accelerometer signals in `g` by `9.80665` before differentiation.
* **SPARC**: Implements Balasubramanian normalized spectral arc length over the Welch amplitude spectrum up to 20 Hz.
* Reference verification:
  * Smooth 0.5 Hz motion: `RMS Jerk = 21.83 m/s³`, `SPARC = -1.706`
  * Spastic 8 Hz tremor motion: `RMS Jerk = 167.25 m/s³`, `SPARC = -2.422`

### 2. Real IMU-to-Stability Regression (MM-Motion, Zero Target Leakage)
In [train_stability_regressor.py](file:///home/sjay/Documents/GitHub/AKIRA-Rehabilitation-System/aiModels/src/models/train_stability_regressor.py), models are trained on **paired MM-Motion Noitom lower-limb IMUs (`6,174` windows across `20` subjects)** mapped to **genuine clinical `Expert Annotation Results.xlsx` scores (0–100)** using **72 gravity-invariant features** (`15` train subjects / `5` strictly unseen test subjects):

| Model | Test RMSE | Test MAE | Test R² | Spearman ρ |
| :--- | ---: | ---: | ---: | ---: |
| **Random Forest Regressor** (Selected) | **5.72** | **4.47** | **0.1826** | **0.3774** |
| **XGBoost Regressor** | 5.75 | 4.48 | 0.1760 | 0.3585 |
| **Ridge (Linear) Regression** | 5.85 | 4.58 | 0.1450 | 0.3713 |

* **PHYTMO Cross-Check**: Normal `Walking` windows average `78.83` vs impaired `Abnormal Gait` (`GAT1`) windows `78.19`.
* **AnkleImage ROM Validation**: Task 3 foot IMU pitch achieves `mean |r| = 0.834` correlation against ground-truth `Dorsi_angle` across 20 trials (`Sub_A01`, `Sub_A03`, `Sub_A04`, `Sub_A05`).
