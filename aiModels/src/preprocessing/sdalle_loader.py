import os
import numpy as np
import pandas as pd
from src.preprocessing.base_loader import BaseDatasetLoader, DataType


class SDALLELoader(BaseDatasetLoader):
    """
    Loader for the SDALLE Delsys Trigno dataset (Subject_1..Subject_9).
    Trigno CSVs store each channel at its native sample rate starting from row 0:
      - EMG channels run at 1259.2593 Hz
      - IMU channels (cols 1..6 left thigh, cols 8..13 right thigh) run at 148.1481 Hz,
        followed by blank cells for the remainder of the EMG rows.
    Stops reading each CSV as soon as IMU columns go blank for fast parsing.
    """

    IMU_SAMPLE_RATE_HZ = 148.1481

    def __init__(self, raw_data_path: str = "datasets/raw/SDALLE", include_right_thigh: bool = True):
        super().__init__(raw_data_path)
        self.include_right_thigh = include_right_thigh

    @property
    def data_type(self) -> DataType:
        return DataType.IMU

    def load_data(self) -> pd.DataFrame:
        extracted_path = os.path.join(self.raw_data_path, "Dataset_SDALLE")
        if not os.path.exists(extracted_path):
            print(f"Warning: SDALLE extracted directory not found at {extracted_path}.")
            return pd.DataFrame(columns=self.get_expected_columns())

        all_frames = []
        sensor_specs = [("Lthigh", 1)]
        if self.include_right_thigh:
            sensor_specs.append(("Rthigh", 8))

        for root, _, files in os.walk(extracted_path):
            for file in sorted(files):
                if not file.endswith(".csv"):
                    continue

                path = os.path.join(root, file)
                rel = os.path.relpath(path, extracted_path)
                parts = rel.split(os.sep)
                if len(parts) < 3:
                    continue

                subject_id = parts[0]
                activity = parts[1]
                if activity.lower() == "stairs_down":
                    activity = "Stairs_down"
                elif activity.lower() == "stairs_up":
                    activity = "Stairs_up"
                trial_id = f"{activity}_{os.path.splitext(parts[2])[0]}"

                try:
                    # Fast early-exit scan: stop as soon as IMU col 1 becomes blank
                    imu_rows = []
                    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                        for i, line in enumerate(fh):
                            if i < 7:
                                continue
                            cells = line.split(",")
                            if len(cells) < 7 or not cells[1].strip():
                                break
                            # Parse left (1..6) and optional right (8..13)
                            try:
                                row_vals = [float(cells[c]) for c in range(1, 7)]
                                if self.include_right_thigh and len(cells) >= 14 and cells[8].strip():
                                    row_vals.extend(float(cells[c]) for c in range(8, 14))
                                else:
                                    row_vals.extend([np.nan] * 6)
                                imu_rows.append(row_vals)
                            except ValueError:
                                break

                    n = len(imu_rows)
                    if n < 30:
                        continue

                    mat = np.asarray(imu_rows, dtype=float)
                    ts = np.arange(n, dtype=float) / self.IMU_SAMPLE_RATE_HZ

                    for s_idx, (sensor_id, _) in enumerate(sensor_specs):
                        col_start = s_idx * 6
                        sub_mat = mat[:, col_start : col_start + 6]
                        if np.isnan(sub_mat).all():
                            continue
                        valid_mask = ~np.isnan(sub_mat).any(axis=1)
                        sub_clean = sub_mat[valid_mask]
                        ts_clean = ts[valid_mask]
                        m = len(sub_clean)
                        if m < 30:
                            continue

                        all_frames.append(
                            pd.DataFrame(
                                {
                                    "dataset_name": ["SDALLE"] * m,
                                    "subject_id": [subject_id] * m,
                                    "session_id": ["1"] * m,
                                    "trial_id": [trial_id] * m,
                                    "timestamp": ts_clean,
                                    "sensor_id": [sensor_id] * m,
                                    "activity": [activity] * m,
                                    "ax": sub_clean[:, 0],
                                    "ay": sub_clean[:, 1],
                                    "az": sub_clean[:, 2],
                                    "gx": sub_clean[:, 3],
                                    "gy": sub_clean[:, 4],
                                    "gz": sub_clean[:, 5],
                                }
                            )
                        )
                except Exception as e:
                    print(f"Error parsing {path}: {e}")

        if not all_frames:
            return pd.DataFrame(columns=self.get_expected_columns())

        full_df = pd.concat(all_frames, ignore_index=True)
        self.validate_schema(full_df)
        print(
            f"SDALLELoader loaded {len(full_df):,} rows across "
            f"{full_df['subject_id'].nunique()} subjects."
        )
        return full_df
