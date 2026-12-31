import os
import pandas as pd
from src.preprocessing.base_loader import BaseDatasetLoader, DataType


class PHYTMOLoader(BaseDatasetLoader):
    """
    Loader for the PHYTMO dataset across all 30 subjects (A01..E05).
    - Keeps lower-limb segments (Lshin, Rshin, Lthigh, Rthigh) by default.
    - Excludes calibration trials (Calib, LCalib, RCalib) by default.
    - Filters out stationary resting-leg sensors on unilateral exercises
      (KFEL/HAAL -> left leg only; KFER/HAAR -> right leg only).
    - Preserves execution quality label `is_correct` (1 for '0' suffix, 0 for '1' suffix).
    """

    LOWER_SENSORS = {"Lshin", "Rshin", "Lthigh", "Rthigh"}
    CALIB_PREFIXES = ("Calib", "LCalib", "RCalib")

    def __init__(
        self,
        raw_data_path: str = "datasets/raw/PHYTMO",
        lower_limb_only: bool = True,
        exclude_calibration: bool = True,
        filter_moving_limb: bool = True,
    ):
        super().__init__(raw_data_path)
        self.lower_limb_only = lower_limb_only
        self.exclude_calibration = exclude_calibration
        self.filter_moving_limb = filter_moving_limb

    @property
    def data_type(self) -> DataType:
        return DataType.IMU

    @staticmethod
    def _parse_filename(stem: str):
        """Parses PHYTMO GNNEEELP_S filenames into (subject_id, activity_code, trial_id)."""
        if len(stem) < 6:
            return None, None, None
        subject_id = stem[:3]
        parts = stem.split("_")
        if len(parts) == 2:
            activity_code = parts[0][3:]
            trial_id = parts[1]
        else:
            activity_code = stem[3:]
            trial_id = "1"
        return subject_id, activity_code, trial_id

    @staticmethod
    def _is_moving_sensor_for_activity(activity_code: str, sensor_id: str) -> bool:
        """
        In unilateral PHYTMO exercises (KFEL/KFER, HAAL/HAAR), only one leg moves
        while the contralateral leg remains stationary. Keep only the active leg's sensors.
        """
        if activity_code.startswith(("KFEL", "HAAL")):
            return sensor_id.startswith("L")
        if activity_code.startswith(("KFER", "HAAR")):
            return sensor_id.startswith("R")
        return True

    def load_data(self) -> pd.DataFrame:
        inertial_path = os.path.join(self.raw_data_path, "inertial")
        if self.lower_limb_only:
            lower_dir = os.path.join(inertial_path, "lower")
            if os.path.exists(lower_dir):
                inertial_path = lower_dir

        if not os.path.exists(inertial_path):
            print(f"Warning: PHYTMO path not found: {inertial_path}")
            return pd.DataFrame(columns=self.get_expected_columns())

        all_frames = []
        skipped = 0

        for root, _, files in os.walk(inertial_path):
            sensor_id = os.path.basename(root)
            if self.lower_limb_only and sensor_id not in self.LOWER_SENSORS:
                continue

            for file in sorted(files):
                if not file.endswith(".csv"):
                    continue

                stem = os.path.splitext(file)[0]
                subject_id, activity_code, trial_id = self._parse_filename(stem)
                if not subject_id or not activity_code:
                    continue

                if self.exclude_calibration and activity_code.startswith(self.CALIB_PREFIXES):
                    continue

                if self.filter_moving_limb and not self._is_moving_sensor_for_activity(activity_code, sensor_id):
                    continue

                file_path = os.path.join(root, file)
                try:
                    df_raw = pd.read_csv(file_path)
                    required_cols = [
                        "Time (s)",
                        "Accelerometer X (g)",
                        "Accelerometer Y (g)",
                        "Accelerometer Z (g)",
                        "Gyroscope X (deg/s)",
                        "Gyroscope Y (deg/s)",
                        "Gyroscope Z (deg/s)",
                    ]
                    if not all(c in df_raw.columns for c in required_cols) or len(df_raw) < 10:
                        skipped += 1
                        continue

                    n = len(df_raw)
                    is_correct = 0 if activity_code.endswith("1") else 1

                    df_unified = pd.DataFrame(
                        {
                            "dataset_name": ["PHYTMO"] * n,
                            "subject_id": [subject_id] * n,
                            "session_id": ["1"] * n,
                            "trial_id": [f"{activity_code}_{trial_id}"] * n,
                            "timestamp": pd.to_numeric(df_raw["Time (s)"], errors="coerce"),
                            "sensor_id": [sensor_id] * n,
                            "activity": [activity_code] * n,
                            "is_correct": [is_correct] * n,
                            "ax": pd.to_numeric(df_raw["Accelerometer X (g)"], errors="coerce"),
                            "ay": pd.to_numeric(df_raw["Accelerometer Y (g)"], errors="coerce"),
                            "az": pd.to_numeric(df_raw["Accelerometer Z (g)"], errors="coerce"),
                            "gx": pd.to_numeric(df_raw["Gyroscope X (deg/s)"], errors="coerce"),
                            "gy": pd.to_numeric(df_raw["Gyroscope Y (deg/s)"], errors="coerce"),
                            "gz": pd.to_numeric(df_raw["Gyroscope Z (deg/s)"], errors="coerce"),
                        }
                    )
                    all_frames.append(df_unified)
                except Exception as e:
                    skipped += 1
                    print(f"Error processing {file_path}: {e}")

        if not all_frames:
            print(f"Warning: No valid CSV files found in {inertial_path}")
            return pd.DataFrame(columns=self.get_expected_columns())

        full_df = pd.concat(all_frames, ignore_index=True)
        self.validate_schema(full_df)
        print(
            f"PHYTMOLoader loaded {len(full_df):,} rows across "
            f"{full_df['subject_id'].nunique()} subjects (skipped {skipped} files)."
        )
        return full_df
