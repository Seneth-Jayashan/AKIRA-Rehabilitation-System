import os
import glob
import numpy as np
import pandas as pd
from src.preprocessing.base_loader import BaseDatasetLoader, DataType


class GaitexLoader(BaseDatasetLoader):
    """
    Loader for the GAITEX Xsens lower-limb quaternion dataset.
    Derives 3D body-frame angular velocity (gx, gy, gz in deg/s) and gravity-projected
    local acceleration proxy (ax, ay, az in g) from Xsens segment orientations (QW..QZ)
    for LowerLeg (shin) and Foot segments at 100 Hz.
    """

    SEGMENTS = [
        ("Rshin", "XSens_LowerLeg_Right"),
        ("Rfoot", "XSens_Foot_Right"),
        ("Lshin", "XSens_LowerLeg_Left"),
        ("Lfoot", "XSens_Foot_Left"),
    ]

    def __init__(self, raw_data_path: str = "datasets/raw/GAITEX"):
        super().__init__(raw_data_path)

    @property
    def data_type(self) -> DataType:
        return DataType.IMU

    @staticmethod
    def _quat_to_angular_vel_and_gravity(q: np.ndarray, t: np.ndarray):
        """
        Given unit quaternions q=(N, 4) [w, x, y, z] and timestamps t=(N,):
        - Computes body-frame angular velocity omega (deg/s) via 2 * q_conj * dq/dt.
        - Projects world gravity [0, 0, 1]g into sensor body frame via q_conj * [0,0,1] * q.
        """
        norms = np.linalg.norm(q, axis=1, keepdims=True)
        norms = np.where(norms > 1e-9, norms, 1.0)
        q = q / norms

        dt = np.gradient(t)
        dt = np.where(np.abs(dt) > 1e-6, dt, 0.01)
        dq = np.gradient(q, axis=0) / dt[:, None]

        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        dw, dx, dy, dz = dq[:, 0], dq[:, 1], dq[:, 2], dq[:, 3]

        # 2 * q_conj * dq/dt vector part (rad/s -> deg/s)
        wx = 2.0 * (w * dx - x * dw - y * dz + z * dy) * (180.0 / np.pi)
        wy = 2.0 * (w * dy + x * dz - y * dw - z * dx) * (180.0 / np.pi)
        wz = 2.0 * (w * dz - x * dy + y * dx - z * dw) * (180.0 / np.pi)

        # Rotate world vertical [0, 0, 1] into body frame
        gx_body = 2.0 * (x * z - w * y)
        gy_body = 2.0 * (y * z + w * x)
        gz_body = w * w - x * x - y * y + z * z

        return gx_body, gy_body, gz_body, wx, wy, wz

    def load_data(self) -> pd.DataFrame:
        data_root = os.path.join(self.raw_data_path, "data")
        if not os.path.exists(data_root):
            print(f"Warning: GAITEX data directory not found at {data_root}")
            return pd.DataFrame(columns=self.get_expected_columns())

        csv_files = sorted(glob.glob(os.path.join(data_root, "*", "*", "xsens_imu_data_*.csv")))
        # Skip duplicate *_segment_registered_* files
        csv_files = [f for f in csv_files if "segment_registered" not in os.path.basename(f)]

        all_frames = []
        for fp in csv_files:
            try:
                rel = os.path.relpath(fp, data_root)
                parts = rel.split(os.sep)
                if len(parts) < 3:
                    continue
                subject_id, condition = parts[0], parts[1]

                df = pd.read_csv(fp)
                if "time [s]" not in df.columns or len(df) < 20:
                    continue
                t = pd.to_numeric(df["time [s]"], errors="coerce").ffill().bfill().values
                t = t - t[0]
                n = len(df)

                for sensor_id, prefix in self.SEGMENTS:
                    cols = [f"{prefix}_QW", f"{prefix}_QX", f"{prefix}_QY", f"{prefix}_QZ"]
                    if not all(c in df.columns for c in cols):
                        continue
                    q = df[cols].apply(pd.to_numeric, errors="coerce").ffill().bfill().fillna(0.0).values
                    ax, ay, az, gx, gy, gz = self._quat_to_angular_vel_and_gravity(q, t)

                    all_frames.append(
                        pd.DataFrame(
                            {
                                "dataset_name": ["GAITEX"] * n,
                                "subject_id": [subject_id] * n,
                                "session_id": ["1"] * n,
                                "trial_id": [f"{subject_id}_{condition}"] * n,
                                "timestamp": t,
                                "sensor_id": [sensor_id] * n,
                                "activity": [f"Gait_{condition}"] * n,
                                "ax": ax,
                                "ay": ay,
                                "az": az,
                                "gx": gx,
                                "gy": gy,
                                "gz": gz,
                            }
                        )
                    )
            except Exception as e:
                print(f"Error loading GAITEX {fp}: {e}")

        if not all_frames:
            return pd.DataFrame(columns=self.get_expected_columns())

        full_df = pd.concat(all_frames, ignore_index=True)
        self.validate_schema(full_df)
        print(
            f"GaitexLoader loaded {len(full_df):,} rows across "
            f"{full_df['subject_id'].nunique()} subjects."
        )
        return full_df

