import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt


class SignalFilter:
    """Handles dataset-specific signal filtering (IMU vs Biomechanical)."""

    @staticmethod
    def _safe_filtfilt(data: np.ndarray, b: np.ndarray, a: np.ndarray) -> np.ndarray:
        """Applies filtfilt safely even on short segments."""
        padlen = 3 * max(len(a), len(b))
        if len(data) <= 3:
            return data
        effective_padlen = min(padlen, len(data) - 1)
        return filtfilt(b, a, data, padlen=effective_padlen)

    @staticmethod
    def butter_lowpass_filter(data: np.ndarray, cutoff: float, fs: float, order: int = 4) -> np.ndarray:
        """Applies a zero-phase Butterworth low-pass filter."""
        if fs <= 0 or len(data) <= 3:
            return data
        nyq = 0.5 * fs
        if cutoff >= nyq:
            # Cannot filter above Nyquist; return signal unchanged
            return data
        normal_cutoff = max(1e-4, min(0.99, cutoff / nyq))
        b, a = butter(order, normal_cutoff, btype='low', analog=False)
        return SignalFilter._safe_filtfilt(data, b, a)

    @staticmethod
    def butter_bandpass_filter(
        data: np.ndarray, lowcut: float, highcut: float, fs: float, order: int = 4
    ) -> np.ndarray:
        """Applies a zero-phase Butterworth band-pass filter."""
        if fs <= 0 or len(data) <= 3:
            return data
        nyq = 0.5 * fs
        low = max(1e-4, lowcut / nyq)
        high = min(0.99, highcut / nyq)
        if low >= high:
            return data
        b, a = butter(order, [low, high], btype='band', analog=False)
        return SignalFilter._safe_filtfilt(data, b, a)

    @classmethod
    def filter_imu(cls, df: pd.DataFrame, fs: float, cutoff_freq: float = 20.0) -> pd.DataFrame:
        """Filters 6-DOF IMU signals with a zero-phase low-pass filter (default 20 Hz)."""
        filtered_df = df.copy()
        imu_cols = ["ax", "ay", "az", "gx", "gy", "gz"]
        for col in imu_cols:
            if col in filtered_df.columns and not filtered_df[col].isnull().all():
                signal = filtered_df[col].interpolate(limit_direction='both').bfill().ffill().values.astype(float)
                filtered_df[col] = cls.butter_lowpass_filter(signal, cutoff=cutoff_freq, fs=fs)
        return filtered_df

    @classmethod
    def filter_biomechanical(cls, df: pd.DataFrame, fs: float) -> pd.DataFrame:
        """Filters Biomechanical data (Force Plate/CoP 15 Hz low-pass, EMG envelope)."""
        filtered_df = df.copy()

        force_cutoff = 15.0
        force_cols = ["fx", "fy", "fz", "mx", "my", "mz", "cop_x", "cop_y", "cop_z"]
        for col in force_cols:
            if col in filtered_df.columns and not filtered_df[col].isnull().all():
                signal = filtered_df[col].interpolate(limit_direction='both').bfill().ffill().values.astype(float)
                filtered_df[col] = cls.butter_lowpass_filter(signal, cutoff=force_cutoff, fs=fs)

        if "emg" in filtered_df.columns and not filtered_df["emg"].isnull().all():
            emg_sig = filtered_df["emg"].interpolate(limit_direction='both').bfill().ffill().values.astype(float)
            emg_bp = cls.butter_bandpass_filter(emg_sig, lowcut=20.0, highcut=450.0, fs=fs)
            emg_rect = np.abs(emg_bp)
            filtered_df["emg"] = cls.butter_lowpass_filter(emg_rect, cutoff=6.0, fs=fs)

        return filtered_df
