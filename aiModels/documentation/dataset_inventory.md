# AKIRA Rehabilitation System - Dataset Inventory (Verified)

## 1. PHYTMO (`PHYTMOLoader`)
* **Subjects:** 30 volunteers (`A01`–`A10`, `B01`–`B05`, `C01`–`C05`, `D01`–`D05`, `E01`–`E05`, ages 20–69), 4,868 inertial CSVs.
* **Sensors Used:** Lower-limb IMUs (`Lshin`, `Rshin`, `Lthigh`, `Rthigh`) at ~100 Hz (resampled strictly to `100.0 Hz`), filtering stationary legs on unilateral `KFE`/`HAA` exercises (`81,531` windows).
* **Labels:** Accelerometer (`g`), Gyroscope (`deg/s`), plus `0` (correct) vs `1` (wrong/compensatory) execution flags (`GAT1` = dragging-feet abnormal gait, `GIS` = figure-8 walking).

## 2. SDALLE (`SDALLELoader`)
* **Subjects:** 9 subjects (`Subject_1`–`Subject_9`), 361 Delsys Trigno CSVs.
* **Sampling Structure:** EMG channels at `1259.2593 Hz`; IMU channels (`1_Rectus_Femoris_left` & `2_Rectus_Femoris_right` thigh sensors, `g` and `deg/s`) at `148.1481 Hz` with trailing blank cells once IMU recording ends. Resampled cleanly to `100.0 Hz` (`5,658` windows across `Walking`, `Jogging`, `Stairs_up`, `Stairs_down`).

## 3. MM-Motion (`MMMotionLoader`)
* **Subjects:** 20 available subject archives (`subject01`–`subject14`, `16`, `17`, `18`, `19`, `21`, `29`), 16 rehabilitation poses (`pose01`–`pose16`, including ankle plantar/dorsiflexion `pose12`/`14` and ankle circles `pose13`/`15`).
* **Modalities:** Noitom 90 Hz lower-limb IMUs (`*N*.csv`: linear accel in `g`, gyro converted `rad/s -> deg/s`), 96-cell plantar foot pressure insoles (`*F*.csv`), and clinical `Expert Annotation Results.xlsx` scores (`6,174` windows @ 100 Hz).

## 4. AnkleImage (`AnkleImageLoader`)
* **Subjects & Tasks:** `Task 1`–`Task 5` `.mat`/`.xlsx` ultrasound, EMG, loadcell, and foot IMU recordings.
* **Task 3 Extracted:** 20 valid `.mat` trials across `Sub_A01`, `Sub_A03`, `Sub_A04`, `Sub_A05` containing 1000 Hz Foot IMU (`ax, ay, az` in `g`, `wx, wy, wz` converted `rad/s -> deg/s`) paired with ground-truth `Dorsi_angle` (`180` windows @ 100 Hz).

## 5. GAITEX (`GaitexLoader`)
* **Subjects:** 5 subjects (`austra`, `darryl`, `elodie`, `erna`, `etsuko`), 100 Hz Xsens IMU orientation quaternions (`LowerLeg` & `Foot` L/R) converted to body-frame angular velocities (`deg/s`) and gravity vectors (`18,052` windows @ 100 Hz).
