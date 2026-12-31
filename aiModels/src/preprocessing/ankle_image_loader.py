import os
import glob
import numpy as np
import pandas as pd
import scipy.io as sio
from src.preprocessing.base_loader import BaseDatasetLoader, DataType


class AnkleImageLoader(BaseDatasetLoader):
    """
    Loader for the AnkleImage (ScientificData) Task 3 dataset.
    Extracts synchronized Foot IMU signals (ax, ay, az in g; wx, wy, wz converted
    from rad/s to deg/s), timestamps (1000 Hz -> pre-decimated to 200 Hz before
    pipeline resampling to 100 Hz), and paired ground-truth Dorsiflexion angle (`dorsi_angle`).
    Gracefully skips truncated or malformed .mat files.
    """

    RAD_TO_DEG = 180.0 / np.pi
    PRE_DECIMATE = 5  # 1000 Hz / 5 = 200 Hz

    def __init__(self, raw_data_path: str = "datasets/raw/AnkleImage"):
        super().__init__(raw_data_path)

    @property
    def data_type(self) -> DataType:
        return DataType.IMU

    def load_data(self) -> pd.DataFrame:
        task3_dir = os.path.join(self.raw_data_path, "Task 3")
        if not os.path.exists(task3_dir):
            print(f"Warning: AnkleImage Task 3 directory not found at {task3_dir}")
            return pd.DataFrame(columns=self.get_expected_columns())

        mat_files = sorted(glob.glob(os.path.join(task3_dir, "Sub_*", "*_echo_emg_angle_*.mat")))
        all_frames = []
        skipped = 0

        req_vars = ["ax", "ay", "az", "wx", "wy", "wz", "Dorsi_angle", "time_new"]
        for fp in mat_files:
            try:
                info = dict((n, s) for n, s, _ in sio.whosmat(fp))
                if not all(k in info for k in req_vars):
                    skipped += 1
                    continue

                m = sio.loadmat(fp, variable_names=req_vars)
                t = np.asarray(m["time_new"]).ravel().astype(float)
                ax = np.asarray(m["ax"]).ravel().astype(float)
                ay = np.asarray(m["ay"]).ravel().astype(float)
                az = np.asarray(m["az"]).ravel().astype(float)
                gx = np.asarray(m["wx"]).ravel().astype(float) * self.RAD_TO_DEG
                gy = np.asarray(m["wy"]).ravel().astype(float) * self.RAD_TO_DEG
                gz = np.asarray(m["wz"]).ravel().astype(float) * self.RAD_TO_DEG
                dorsi = np.asarray(m["Dorsi_angle"]).ravel().astype(float)

                min_len = min(len(t), len(ax), len(ay), len(az), len(gx), len(gy), len(gz), len(dorsi))
                if min_len < 50:
                    skipped += 1
                    continue

                sl = slice(0, min_len, self.PRE_DECIMATE)
                ts_sub = t[sl] - t[0]
                n = len(ts_sub)

                subject_id = os.path.basename(os.path.dirname(fp))
                trial_id = os.path.splitext(os.path.basename(fp))[0]

                df_unified = pd.DataFrame(
                    {
                        "dataset_name": ["AnkleImage"] * n,
                        "subject_id": [subject_id] * n,
                        "session_id": ["Task3"] * n,
                        "trial_id": [trial_id] * n,
                        "timestamp": ts_sub,
                        "sensor_id": ["foot_imu"] * n,
                        "activity": ["Dorsiflexion_Plantarflexion"] * n,
                        "dorsi_angle": dorsi[sl],
                        "ax": ax[sl],
                        "ay": ay[sl],
                        "az": az[sl],
                        "gx": gx[sl],
                        "gy": gy[sl],
                        "gz": gz[sl],
                    }
                )
                all_frames.append(df_unified)
            except Exception as e:
                skipped += 1
                print(f"Skipping unreadable AnkleImage file {os.path.basename(fp)}: {e}")

        if not all_frames:
            print("Warning: No valid AnkleImage Task 3 IMU files loaded.")
            return pd.DataFrame(columns=self.get_expected_columns())

        full_df = pd.concat(all_frames, ignore_index=True)
        self.validate_schema(full_df)
        print(
            f"AnkleImageLoader loaded {len(full_df):,} rows across "
            f"{full_df['subject_id'].nunique()} subjects (skipped {skipped} files)."
        )
        return full_df
