# AKIRA Rehabilitation System - Progress Report

This document outlines the development progress for the **AKIRA Rehabilitation System**, explicitly mapping completed work to the proposed architectural roadmap.

## Stage 1 — Dataset Understanding

### 1. Project Initialization & Structure (Phase 1)
The core project directory has been established within the workspace to maintain clean separation of concerns, avoiding direct modification of raw datasets. Symbolic links were utilized for the massive dataset archives (residing on external volumes) to prevent unmanageable storage consumption.
```text
AKIRA/
├── aiModels/
│   ├── datasets/
│   │   ├── raw/ (symlinked to external storage)
│   │   ├── processed/
│   │   └── metadata/
│   ├── src/
│   ├── models/
│   └── documentation/
├── android/
└── arduino/
```

### 2. Dataset Auditing (Phase 2 & Phase 3)
An automated Python inspection script was created (`scratch/inspect_datasets.py`) to peek inside massive `.zip` and `.rar` datasets (such as GAITEX and MM-Motion) without extracting hundreds of gigabytes. The findings were documented in `dataset_inventory.md`.
*   **PHYTMO**: Verified across all 30 subjects (`4,868` files, 9-DOF IMU at ~100Hz; yielding `8,478,980` rows / `81,531` clean 2-second windows after stationary-leg and taxonomy filtering).
*   **MM-Motion**: Stored across 20 subject zip archives (`subject01`–`subject29`) containing 90 Hz Noitom lower-limb IMUs, plantar pressure insoles, and clinician `Expert Annotation Results.xlsx` stability scores (`804,945` rows / `6,174` windows across `20` subjects).
*   **AnkleImage (Task 3)**: Contains `20` valid `.mat` trials across 4 subjects with 1000 Hz Foot IMUs (`rad/s` → `deg/s`) and synchronous reference `Dorsi_angle` (`43,292` rows / `180` windows; IMU pitch vs `Dorsi_angle` `mean |r| = 0.834`).
*   **SDALLE & GAITEX**: SDALLE (`9` subjects, `148.15 Hz` IMU decimated/resampled to `100.0 Hz`, `5,658` windows) and GAITEX (`5` subjects, `100 Hz` Xsens lower-limb quaternions converted to body-frame `rad/s` and gravity vectors, `18,052` windows).

---

## Stage 2 — Data Preparation

### 3. Common Data Format & Dynamic Loaders (Phase 4)
To ensure the machine-learning pipeline can ingest any dataset seamlessly, a unified `BaseDatasetLoader` was designed in `src/preprocessing/base_loader.py`. 
*   **Data Type Routing**: Based on an architectural correction, the loader dynamically distinguishes between `DataType.IMU` and `DataType.BIOMECHANICAL` to prevent inappropriate kinematic modeling.
*   **Unified Schema**:
    *   **IMU**: `[ax, ay, az, gx, gy, gz]`
    *   **Biomechanical**: `[fx, fy, fz, mx, my, mz, cop_x, cop_y, cop_z, emg]`

**Implemented Loaders**:
*   `PHYTMOLoader`: Full 30-subject ingestion (`8,478,980` rows → `81,531` windows) with unilateral stationary-leg removal (`KFEL`/`KFER`/`HAAL`/`HAAR`) and `GAT1` (`Abnormal Gait`) vs `GIS` (`Figure-8 Gait`) separation.
*   `SDALLELoader`: 9-subject Delsys Trigno ingestion with trailing-blank CSV sanitization and pre-antialias resampling from `148.15 Hz` → `100.0 Hz` (`5,658` windows).
*   `MMMotionLoader`: Streams 20 subject zip archives, pairs Noitom leg/foot IMUs (`rad/s` → `deg/s`) with plantar pressure insoles and clinician `Expert Annotation Results.xlsx` scores (`6,174` windows).
*   `AnkleImageLoader`: Reads Task 3 `.mat` files (`1000 Hz` → `100.0 Hz`, `rad/s` → `deg/s`) paired with ground-truth `Dorsi_angle` (`180` windows).
*   `GaitexLoader`: Converts `100 Hz` Xsens lower-limb quaternions into body-frame angular velocities and gravity vectors (`18,052` windows).

### 4. Sensor Calibration, Filtering & Normalization (Phase 6)
A digital signal processing module (`src/preprocessing/filters.py`) was introduced to apply data-type specific filters:
*   **IMU Filtering**: A 20Hz zero-phase Butterworth low-pass filter is applied to `[ax, ay, az, gx, gy, gz]` signals to remove high-frequency environmental noise while preserving human kinematics.
*   **Biomechanical Filtering**: A 15Hz low-pass filter is provisioned for Force Plate and CoP data to remove impact vibrations, with scaffolding laid for EMG envelope extraction (rectification and low-pass).

### 5. Time-Series Segmentation (Phase 7)
Machine-learning models require discrete windows of data rather than continuous streams. `TimeSeriesSegmenter` (`src/segmentation/windowing.py`) was built to convert continuous trial data into sliding windows.
*   **Configuration**: 2.0-second windows with a 50% overlap.
*   **Leakage Prevention**: The logic explicitly groups by `subject_id`, `session_id`, and `trial_id` before slicing, ensuring that windows never cross the boundary between two disparate recordings.

### 6. Feature Extraction (Phase 9)
To translate the raw sensor windows into meaningful descriptors for the AI models, `FeatureExtractor` (`src/feature_extraction/extractors.py`) was implemented.
*   **Time Domain**: Computes `mean`, `std`, `var`, `min`, `max`, `range`, `rms`, and Zero-Crossing Rate (`zcr`).
*   **Freq Domain**: Computes DC-removed Welch PSD (`nperseg=min(len, 128)`) with Parseval band power (`total_psd * df`) so energy/entropy remain scale-invariant across window lengths, alongside orientation-invariant `a_mag` and `g_mag` (88 features total).

### 7. End-to-End Orchestration
The `PreprocessingPipeline` (`src/preprocessing/pipeline.py`) was finalized to orchestrate all the aforementioned steps automatically. Feeding any dataset loader into this pipeline executes format detection, sampling-rate verification, routing, filtering, normalization, segmentation, and feature extraction, ultimately outputting a single, flattened Pandas DataFrame ready for Stage 4 (AI Models).

---

## 3. Identified Exercises & Data Mapping

To ensure the machine learning models meet the functional requirements of the Ankle Rehabilitation System, we have mapped the required rehabilitation exercises to their corresponding data sources and specific use cases within the AKIRA component.

### 3.1. Target Ankle Rehabilitation Exercises
Based on the project proposal and dataset analysis, the component targets the recognition and evaluation of the following clinical movements:
*   **Ankle-Specific Articulations**: Dorsiflexion, Plantarflexion, Inversion, Eversion.
*   **Therapeutic Movements**: Ankle Circles, Ankle Pumps, Ankle Alphabet.
*   **Weight-bearing & Functional**: Seated Heel Raises, Standing Heel Raises, Single-leg Balance, Walking/Gait.

### 3.2. Dataset Roles & Utilization Mapping
Rather than treating all datasets as identical pools of training data, each dataset has been assigned a specific role tailored to its strengths, sensors, and labels.

| Dataset | Data Type(s) | Primary Role in AKIRA Component | Specific Use Cases |
| :--- | :--- | :--- | :--- |
| **SDALLE** | IMU / Motion | **Exercise Recognition** | We explicitly extracted **Walking, Jogging, Stairs_up, and Stairs_down**. The 'Walking' class directly fulfills the target **Gait/Walking** requirement, while stairs/jogging serve as negative classes to prevent false positives. |
| **PHYTMO** | IMU (9-DOF, 100Hz) | **Exercise Recognition** | We identified 23 classes. Critically, it contains **Gait (GAT)** and variations like **Heel-Toe (GHT)** which map directly to our target **Walking** requirements. It also contains **Squats (SQT), Knee Flexion-Extension (KFE), and Hip Abduction (HAA)**. While not ankle-specific, these are vital as *Negative Classes* so the model learns not to confuse a knee bend with an ankle dorsiflexion. |
| **GAITEX** | 100 Hz Xsens Quaternions (5 subj) | **Kinematic Smoothness & Multi-Dataset Pool** | Quaternion-to-IMU body-frame angular velocity and orientation consistency across lower-leg/foot sensors (`18,052` windows). |
| **MM-Motion** | 90 Hz Noitom IMUs + Insoles + Expert Scores (20 subj) | **Stability & Balance** | Genuine IMU-to-Stability regression training (`6,174` windows) mapped to clinical `Expert Annotation Results.xlsx` scores (0–100) using 72 gravity-invariant features. |
| **AnkleImage** | 1000 Hz Foot IMU + `Dorsi_angle` (Task 3, 20 trials) | **Kinematics & ROM Validation** | Validates IMU pitch estimation against reference `Dorsi_angle` (`mean |r| = 0.834` across `4` subjects). |

### 3.3. Ankle-Specific Limitations & Proxy Mapping
While the datasets provide excellent macro-movements (Walking, Gait, Balance), the highly specific micro-articulations (e.g., *Ankle Circles, Ankle Alphabet, pure isolated Dorsiflexion/Plantarflexion*) were **not** found as explicitly labeled classes in these general lower-limb datasets. 
*   **Resolution**: As proposed in Phase 8 of your roadmap ("Map compatible labels -> Unified Exercise Classes"), we will use the `Heel-Toe (GHT)` and `Walking (GAT)` sequences from PHYTMO as proxy dynamic sequences to extract dorsiflexion/plantarflexion biomechanical signatures during the gait cycle. Isolated micro-articulations may require the model to generalize from these fundamental ranges of motion.

### 3.4. Other Identified Data Attributes
During the programmatic inspection of the datasets, several additional data attributes were discovered that will inform the feature engineering phase:
*   **Zero-Crossing Rate (ZCR) & Frequency Entropy**: Identified as highly relevant features extracted from the IMU signals. These will be critical for differentiating rhythmic exercises (like walking or ankle pumps) from static exercises (like single-leg balance).
*   **CoP and Force (AnkleImage)**: The identification of Center of Pressure (CoP) and Triaxial Forces (Fx, Fy, Fz) means we have clinical-grade ground truth for predicting weight-bearing confidence and stability, which are critical post-ORIF milestones.

---

## Stage 3 & 4 — Model Construction and Evaluation (Phase 4)

We implemented an exhaustive evaluation protocol testing seven distinct ML architectures across two tracks:
*   **Track A (Engineered Features)**: Random Forest, SVM (Linear), XGBoost.
*   **Track B (Raw Sequence Tensors)**: 1D CNN, LSTM, CNN+LSTM Hybrid, Time-Series Transformer.

### Final Results Summary (Rebuilt Dual-Track Benchmark)
All models were evaluated under a strict 3-way `StratifiedGroupKFold` subject-independent split across all 30 PHYTMO subjects (`19` Train / `5` Val / `6` Test subjects = `45,252` / `14,071` / `13,851` windows, zero subject/window leakage):
1.  **CNN + LSTM Hybrid** (Track B): **Accuracy 82.90%** | Balanced Acc 82.19% | **Macro-F1 82.45%** (`0.5868 ms/window`) 🏆
2.  **XGBoost (Optimized)** (Track A): **Accuracy 81.38%** | Balanced Acc 80.30% | **Macro-F1 80.30%** (`0.0140 ms/window`, `8.14 MB` `.pkl` / `7.3 MB` ONNX)
3.  **XGBoost (Baseline)** (Track A): Accuracy 80.41% | Macro-F1 79.38%
4.  **Random Forest (Optimized)** (Track A): Accuracy 79.65% | Macro-F1 78.39%
5.  **Random Forest (Baseline)** (Track A): Accuracy 79.61% | Macro-F1 78.45%
6.  **1D CNN** (Track B): Accuracy 79.39% | Macro-F1 78.39%
7.  **Transformer** (Track B): Accuracy 78.62% | Macro-F1 77.47%
8.  **Logistic Regression (Scaled)** (Track A): Accuracy 75.68% | Macro-F1 74.43%
9.  **LSTM** (Track B): Accuracy 72.85% | Macro-F1 71.60%

**Conclusion**: Removing the 3-subject bottleneck, fixing unilateral stationary-leg pollution, and enforcing consistent 100 Hz resampling + Welch AC-PSD features lifted unseen multi-subject Macro-F1 to **80.30%** (Track A `XGBoost Optimized`, ~42× faster inference than DL) and **82.45%** (Track B `CNN + LSTM Hybrid`).

---

## Stage 5 — Model Optimization & Export (Phase 5)

### 1. Hyperparameter Tuning & Class Imbalance
We executed `RandomizedSearchCV` (`StratifiedGroupKFold`, 3-fold group CV, 15 iterations) with balanced sample weights to avoid overlapping-window leakage.
*   **Result**: Tuned `XGBoost (Optimized)` reached **81.38% Accuracy** and **80.30% Macro-F1** across the 6 unseen test subjects (`Mean Subject Acc 82.63% ± 5.55%`, `Mean Subject Macro-F1 74.63% ± 6.44%`).

### 2. Feature Importance Analysis
We extracted SHAP attributions and XGBoost gain metrics via `feature_importance.py`.
*   **Result**: Vertical/sagittal acceleration variance and frequency-domain Welch entropy/energy alongside `a_mag` and `g_mag` statistics emerged as key discriminators.

### 3. Mobile Optimization (ONNX)
All edge deployment models were exported and structure-verified via `onnx.checker.check_model`:
*   `rehab_xgb.onnx` (`7.3 MB`, 88 features)
*   `rehab_tl_xgb.onnx` (`7.5 MB`, 88 features)
*   `rehab_rf.onnx` (`144 MB`, `zipmap=False`, 88 features)
*   `stability_regressor.onnx` (`4.3 MB`, 72 gravity-invariant features)

---

## Stage 6 — Exercise Quality & Stability Estimation (Phase 6)

*Status: Implemented cleanly with genuine paired clinical annotations (`MM-Motion`, zero target leakage) and physically unit-scaled kinematics.*

In physical rehabilitation, knowing *what* exercise a patient is doing is only half the battle. The system must also quantify *how well* and *how safely* they are performing it via **Stability** and **Kinematic Smoothness**.

### 1. CoP Convex Hull & Plantar Pressure Metrics
We extract plantar Center of Pressure `(cop_x, cop_y)` (directly or via `compute_cop_from_insole`) and compute the convex hull sway area (with `QhullError` edge guards) and bounded exponential stability score in `stability_estimation.py`.

### 2. Genuine IMU-to-Stability Regression (MM-Motion, Zero Target Leakage)
Using `6,174` real windows across `20` subjects in `MM-Motion` paired with clinical `Expert Annotation Results.xlsx` scores (0–100) and `72` gravity-invariant features (`15` train subjects / `5` unseen test subjects):
*   **Random Forest Regressor** (Selected): **Test RMSE = 5.72** | MAE = 4.47 | R² = 0.1826 | Spearman ρ = 0.3774 🏆
*   **XGBoost Regressor**: Test RMSE = 5.75 | MAE = 4.48 | R² = 0.1760 | Spearman ρ = 0.3585
*   **Ridge (Linear) Regression**: Test RMSE = 5.85 | MAE = 4.58 | R² = 0.1450 | Spearman ρ = 0.3713
*   **PHYTMO Sanity Check**: `Walking` averages `78.83` vs `Abnormal Gait` (`GAT1`) `78.19`.

### 3. Kinematic Smoothness Metrics
*   **RMS Jerk (`m/s³`)**: Scales `g`-unit acceleration by `9.80665` before differentiation.
*   **SPARC**: Normalized Balasubramanian spectral arc length up to 20 Hz.
*   **Verification**: Smooth `0.5 Hz` motion yields `RMS Jerk = 21.83 m/s³` (`SPARC = -1.706`), while `8 Hz` spastic tremor spikes to `167.25 m/s³` (`SPARC = -2.422`).

---

## Stage 7 — Cross-Dataset Generalization (Phase 7)

### 1. Zero-Shot & Val-Adapted Domain Shift (Zero `X_test` Leakage)
We evaluated domain shift by testing calibration/noise drift and adapting only on `X_val` (keeping `X_test` strictly held out):
*   **Baseline Accuracy**: **81.38%** (`80.30%` Macro-F1)
*   **Zero-Shot OOD Accuracy**: **79.82%** (`78.43%` Macro-F1)
*   **Transfer-Learned XGBoost (`X_val`-adapted)**: Clean test **80.69%** (`79.44%` Macro-F1), OOD test **79.58%**.

### 2. Genuine Cross-Dataset Evaluation (`PHYTMO` → `SDALLE`)
Evaluating the PHYTMO model on unseen `SDALLE` subjects (`Walking`, `Jogging`, `Stairs`):
*   **Zero-Shot SDALLE Walking Recall**: **6.11%** (Negative FPR **1.07%**) due to shank (`PHYTMO`) vs rectus-femoris (`SDALLE`) anatomy/axis shift.
*   **Few-Shot Domain Adaptation** (adapted on 3 SDALLE subjects, evaluated on 6 unseen SDALLE subjects): **99.78%** Walking recognition accuracy, validating the adaptation workflow for **Phase 8 (AKIRA custom dual-ESP32 hardware)**.
