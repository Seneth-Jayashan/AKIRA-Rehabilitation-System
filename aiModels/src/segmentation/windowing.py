import pandas as pd
from typing import List


class TimeSeriesSegmenter:
    """
    Handles sliding window segmentation for continuous time-series data.
    Ensures exact window_samples and strict trial/sensor isolation.
    """

    GROUP_COLS = ["dataset_name", "subject_id", "session_id", "trial_id", "sensor_id"]

    def __init__(self, window_size_sec: float = 2.0, overlap_pct: float = 0.5, fs: float = 100.0):
        self.window_size_sec = float(window_size_sec)
        self.overlap_pct = float(overlap_pct)
        self.fs = float(fs)

        self.window_samples = int(round(self.window_size_sec * self.fs))
        self.step_size = max(1, int(round(self.window_samples * (1.0 - self.overlap_pct))))

    def segment(self, df: pd.DataFrame) -> List[pd.DataFrame]:
        """Segments a single continuous trial DataFrame into fixed-length windows."""
        windows = []
        n_samples = len(df)
        if n_samples < self.window_samples:
            return windows

        for start_idx in range(0, n_samples - self.window_samples + 1, self.step_size):
            end_idx = start_idx + self.window_samples
            windows.append(df.iloc[start_idx:end_idx].copy())

        return windows

    def segment_dataset(self, df: pd.DataFrame) -> List[pd.DataFrame]:
        """Groups data strictly by dataset/subject/session/trial/sensor to prevent leakage."""
        if df.empty:
            return []

        all_windows = []
        available_groups = [c for c in self.GROUP_COLS if c in df.columns]
        if not available_groups:
            return self.segment(df.sort_values(by="timestamp").reset_index(drop=True))

        for _, group_df in df.groupby(available_groups, sort=False):
            group_sorted = group_df.sort_values(by="timestamp").reset_index(drop=True)
            all_windows.extend(self.segment(group_sorted))

        return all_windows
