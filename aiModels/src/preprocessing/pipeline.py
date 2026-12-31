import numpy as np
import pandas as pd
from typing import Tuple, List

from src.preprocessing.base_loader import DataType, BaseDatasetLoader
from src.preprocessing.filters import SignalFilter
from src.segmentation.windowing import TimeSeriesSegmenter
from src.feature_extraction.extractors import FeatureExtractor


class PreprocessingPipeline:
    """
    Orchestrates AKIRA data preparation end-to-end:
    1. Load raw data in unified schema
    2. Data quality cleaning (numeric coercion, NaN/Inf cleanup, timestamp sorting)
    3. Per-trial sampling-rate estimation & zero-phase low-pass filtering (20 Hz IMU)
    4. Uniform resampling to target_fs (default 100.0 Hz -> exact 200-sample windows)
    5. Sliding window segmentation grouped strictly by (dataset, subject, session, trial, sensor)
    6. Time + Frequency + Orientation-invariant Magnitude feature extraction
    7. 3D Raw Tensor construction (N, 200, 6)
    """

    GROUP_COLS = ["dataset_name", "subject_id", "session_id", "trial_id", "sensor_id"]
    AUX_NUMERIC_COLS = ["is_correct", "stability_score", "dorsi_angle", "loadcell_left", "loadcell_right"]

    def __init__(
        self,
        loader: BaseDatasetLoader,
        target_fs: float = 100.0,
        window_size_sec: float = 2.0,
        overlap_pct: float = 0.5,
        include_magnitude: bool = True,
    ):
        self.loader = loader
        self.target_fs = float(target_fs)
        self.fs = float(target_fs)
        self.window_size_sec = float(window_size_sec)
        self.overlap_pct = float(overlap_pct)
        self.include_magnitude = include_magnitude

    def run(self) -> Tuple[pd.DataFrame, np.ndarray]:
        print(f"--- Starting Pipeline for Dataset: {self.loader.__class__.__name__} ---")

        # Step 1-3: Load data
        print("1-3. Loading data & dataset-specific format detection...")
        df = self.loader.load_data()
        expected_len = int(round(self.window_size_sec * self.target_fs))

        if df is None or df.empty:
            print("   Warning: Loader returned empty DataFrame.")
            return pd.DataFrame(), np.empty((0, expected_len, 6), dtype=np.float32)

        # Step 4: Data quality checks
        print("4. Executing data-quality checks...")
        df = self.check_data_quality(df)
        if df.empty:
            print("   Warning: All rows dropped during quality checks.")
            return pd.DataFrame(), np.empty((0, expected_len, 6), dtype=np.float32)

        # Step 5-11: Per-trial filtering, uniform resampling -> 100 Hz, windowing & feature extraction
        print(
            f"5-11. Per-trial filtering ({self.loader.data_type.value}), resampling -> {self.target_fs:.1f} Hz, "
            "windowing, and feature extraction..."
        )
        features_df, raw_tensor = self._process_groups_fast(df, expected_len)
        if features_df.empty:
            return pd.DataFrame(), np.empty((0, expected_len, 6), dtype=np.float32)

        print(f"   Generated {len(features_df)} windows. Raw tensor shape: {raw_tensor.shape}")
        print("--- Pipeline Completed ---")
        return features_df, raw_tensor

    def check_data_quality(self, df: pd.DataFrame) -> pd.DataFrame:
        """Cleans timestamps, coerces numeric signal columns, and removes NaN/Inf artifacts."""
        clean_df = df.copy()
        clean_df["timestamp"] = pd.to_numeric(clean_df["timestamp"], errors="coerce")
        clean_df = clean_df.dropna(subset=["timestamp"])

        if self.loader.data_type == DataType.IMU:
            sig_cols = [c for c in self.loader.IMU_COLUMNS if c in clean_df.columns]
        elif self.loader.data_type == DataType.BIOMECHANICAL:
            sig_cols = [c for c in self.loader.BIOMEC_COLUMNS if c in clean_df.columns]
        elif self.loader.data_type == DataType.HIGH_DENSITY:
            sig_cols = [c for c in self.loader.HIGH_DENSITY_COLUMNS if c in clean_df.columns]
        else:
            sig_cols = [c for c in self.loader.IMU_COLUMNS + self.loader.BIOMEC_COLUMNS if c in clean_df.columns]

        for col in sig_cols:
            clean_df[col] = pd.to_numeric(clean_df[col], errors="coerce")
            clean_df[col] = clean_df[col].replace([np.inf, -np.inf], np.nan)

        if sig_cols:
            clean_df = clean_df.dropna(subset=sig_cols, how="all")

        for aux in self.AUX_NUMERIC_COLS:
            if aux in clean_df.columns:
                clean_df[aux] = pd.to_numeric(clean_df[aux], errors="coerce")

        return clean_df.reset_index(drop=True)

    @staticmethod
    def _estimate_group_fs(timestamps: np.ndarray, fallback_fs: float = 100.0) -> float:
        """Estimates sampling frequency in Hz for a single sorted continuous recording."""
        if len(timestamps) < 2:
            return fallback_fs
        diffs = np.diff(timestamps)
        pos_diffs = diffs[diffs > 0]
        if len(pos_diffs) == 0:
            return fallback_fs
        median_dt = float(np.median(pos_diffs))
        if median_dt <= 0:
            return fallback_fs
        freq = 1.0 / median_dt
        # Guard if timestamps were accidentally in milliseconds
        if freq > 2000.0:
            freq = 1000.0 / median_dt
        return float(np.clip(freq, 5.0, 2000.0))

    def _resample_group(self, g: pd.DataFrame, group_fs: float, signal_cols: List[str]) -> pd.DataFrame:
        """Resamples a single continuous recording onto an exact uniform target_fs grid."""
        ts = g["timestamp"].values.astype(float)
        # Convert ms to seconds if needed
        if group_fs > 0 and len(ts) > 1 and (1.0 / float(np.median(np.diff(ts)[np.diff(ts) > 0]))) > 2000.0:
            ts = ts / 1000.0

        t_start, t_end = float(ts[0]), float(ts[-1])
        duration = t_end - t_start
        if duration <= 0:
            return g.iloc[0:0]

        n_target = int(round(duration * self.target_fs)) + 1
        if n_target < 4:
            return g.iloc[0:0]

        # Skip interpolation if already strictly uniform at target_fs
        dt_target = 1.0 / self.target_fs
        diffs = np.diff(ts)
        is_uniform = (
            abs(group_fs - self.target_fs) <= 0.25
            and np.max(np.abs(diffs - dt_target)) <= (0.25 * dt_target)
        )
        if is_uniform:
            out = g.copy()
            out["timestamp"] = np.arange(len(out), dtype=float) * dt_target
            return out

        t_new = np.linspace(t_start, t_end, n_target)
        out_data = {}
        for meta in ["dataset_name", "subject_id", "session_id", "trial_id", "sensor_id", "activity"]:
            if meta in g.columns:
                out_data[meta] = [g[meta].iloc[0]] * n_target

        out_data["timestamp"] = t_new - t_start

        for col in signal_cols:
            if col in g.columns:
                vals = g[col].interpolate(limit_direction="both").bfill().ffill().values.astype(float)
                if np.isnan(vals).all():
                    out_data[col] = np.zeros(n_target, dtype=float)
                else:
                    out_data[col] = np.interp(t_new, ts, vals)

        for aux in self.AUX_NUMERIC_COLS:
            if aux in g.columns:
                vals = g[aux].values.astype(float)
                if np.isnan(vals).all():
                    out_data[aux] = np.full(n_target, np.nan)
                else:
                    valid_mask = ~np.isnan(vals)
                    out_data[aux] = np.interp(t_new, ts[valid_mask], vals[valid_mask])

        return pd.DataFrame(out_data)

    def _filter_and_resample_groups(self, df: pd.DataFrame) -> pd.DataFrame:
        """Applies per-trial filtering at native fs, then resamples to target_fs."""
        group_cols = [c for c in self.GROUP_COLS if c in df.columns]
        if self.loader.data_type == DataType.IMU:
            signal_cols = [c for c in self.loader.IMU_COLUMNS if c in df.columns]
        elif self.loader.data_type == DataType.BIOMECHANICAL:
            signal_cols = [c for c in self.loader.BIOMEC_COLUMNS if c in df.columns]
        elif self.loader.data_type == DataType.HIGH_DENSITY:
            signal_cols = [c for c in self.loader.HIGH_DENSITY_COLUMNS if c in df.columns]
        else:
            signal_cols = [c for c in self.loader.IMU_COLUMNS + self.loader.BIOMEC_COLUMNS if c in df.columns]

        processed_groups = []
        grouped = df.groupby(group_cols, sort=False) if group_cols else [(None, df)]

        for _, g in grouped:
            g_sorted = g.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
            if len(g_sorted) < 8:
                continue

            group_fs = self._estimate_group_fs(g_sorted["timestamp"].values.astype(float), fallback_fs=self.target_fs)

            # Filter at native sampling frequency BEFORE downsampling (acts as anti-aliasing filter)
            if self.loader.data_type == DataType.IMU:
                g_filt = SignalFilter.filter_imu(g_sorted, fs=group_fs, cutoff_freq=20.0)
            elif self.loader.data_type == DataType.BIOMECHANICAL:
                g_filt = SignalFilter.filter_biomechanical(g_sorted, fs=group_fs)
            else:
                g_filt = g_sorted

            g_resamp = self._resample_group(g_filt, group_fs=group_fs, signal_cols=signal_cols)
            if not g_resamp.empty:
                processed_groups.append(g_resamp)

        if not processed_groups:
            return pd.DataFrame(columns=df.columns)
        return pd.concat(processed_groups, ignore_index=True)

    def _process_groups_fast(self, df: pd.DataFrame, expected_len: int) -> Tuple[pd.DataFrame, np.ndarray]:
        """Filters, resamples, segments, and extracts features per trial without DataFrame copy overhead."""
        group_cols = [c for c in self.GROUP_COLS if c in df.columns]
        if self.loader.data_type == DataType.IMU:
            signal_cols = [c for c in self.loader.IMU_COLUMNS if c in df.columns]
        elif self.loader.data_type == DataType.BIOMECHANICAL:
            signal_cols = [c for c in self.loader.BIOMEC_COLUMNS if c in df.columns]
        elif self.loader.data_type == DataType.HIGH_DENSITY:
            signal_cols = [c for c in self.loader.HIGH_DENSITY_COLUMNS if c in df.columns]
        else:
            signal_cols = [c for c in self.loader.IMU_COLUMNS + self.loader.BIOMEC_COLUMNS if c in df.columns]

        step_size = max(1, int(round(expected_len * (1.0 - self.overlap_pct))))
        include_mag = self.include_magnitude and (self.loader.data_type == DataType.IMU)
        raw_target_cols = ["ax", "ay", "az", "gx", "gy", "gz"]
        raw_col_idx = [signal_cols.index(c) if c in signal_cols else None for c in raw_target_cols]

        feature_rows = []
        raw_list = []

        grouped = df.groupby(group_cols, sort=False) if group_cols else [(None, df)]
        for _, g in grouped:
            g_sorted = g.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
            if len(g_sorted) < 8:
                continue

            group_fs = self._estimate_group_fs(g_sorted["timestamp"].values.astype(float), fallback_fs=self.target_fs)
            if self.loader.data_type == DataType.IMU:
                g_filt = SignalFilter.filter_imu(g_sorted, fs=group_fs, cutoff_freq=20.0)
            elif self.loader.data_type == DataType.BIOMECHANICAL:
                g_filt = SignalFilter.filter_biomechanical(g_sorted, fs=group_fs)
            else:
                g_filt = g_sorted

            g_resamp = self._resample_group(g_filt, group_fs=group_fs, signal_cols=signal_cols)
            n_samples = len(g_resamp)
            if n_samples < expected_len:
                continue

            sig_mat = g_resamp[signal_cols].values.astype(np.float64)
            meta = {}
            for m in ["dataset_name", "subject_id", "session_id", "trial_id", "sensor_id", "activity"]:
                if m in g_resamp.columns:
                    meta[m] = g_resamp[m].iloc[0]

            aux_present = {
                aux: g_resamp[aux].values.astype(float)
                for aux in self.AUX_NUMERIC_COLS
                if aux in g_resamp.columns and not g_resamp[aux].isnull().all()
            }

            batch_rows = FeatureExtractor.extract_batch_from_trial(
                sig_mat,
                signal_cols,
                fs=self.target_fs,
                window_len=expected_len,
                step_size=step_size,
                metadata=meta,
                aux_arrays=aux_present,
                include_magnitude=include_mag,
            )
            feature_rows.extend(batch_rows)

            for start_idx in range(0, n_samples - expected_len + 1, step_size):
                win_arr = sig_mat[start_idx : start_idx + expected_len]
                raw_win = np.zeros((expected_len, 6), dtype=np.float32)
                for j, src_j in enumerate(raw_col_idx):
                    if src_j is not None:
                        raw_win[:, j] = np.nan_to_num(win_arr[:, src_j], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
                raw_list.append(raw_win)

        if not feature_rows:
            return pd.DataFrame(), np.empty((0, expected_len, 6), dtype=np.float32)
        return pd.DataFrame(feature_rows), np.stack(raw_list)

    def verify_sampling_rate(self, df: pd.DataFrame) -> float:
        """Calculates sampling rate from the first continuous stream."""
        if len(df) < 2 or "timestamp" not in df.columns:
            return self.target_fs
        group_cols = [c for c in self.GROUP_COLS if c in df.columns]
        if group_cols:
            first_ts = next(iter(df.groupby(group_cols)))[1]["timestamp"].values.astype(float)
        else:
            first_ts = df["timestamp"].values.astype(float)
        return self._estimate_group_fs(first_ts, fallback_fs=self.target_fs)

    def normalize(self, df: pd.DataFrame) -> pd.DataFrame:
        """Physical units (g, deg/s) are standardized per loader; preserve physical scale."""
        return df
