import numpy as np
import pandas as pd
from scipy.stats import entropy
from scipy.signal import welch
from numpy.lib.stride_tricks import sliding_window_view


class FeatureExtractor:
    """
    Extracts time-domain, consistent normalized frequency-domain, and
    orientation-invariant magnitude features from segmented data windows.
    """

    AUX_PROPAGATE_COLS = ["is_correct", "stability_score", "dorsi_angle"]

    @staticmethod
    def extract_time_domain(signal: np.ndarray) -> dict:
        """Extracts statistical time-domain features with mean-centered ZCR."""
        if len(signal) == 0:
            return {}

        sig = np.nan_to_num(signal.astype(float), nan=0.0, posinf=0.0, neginf=0.0)
        mean_val = float(np.mean(sig))
        sig_centered = sig - mean_val

        if len(sig_centered) > 1:
            crossings = np.sum(np.diff(np.signbit(sig_centered)))
            zcr = float(crossings / (len(sig_centered) - 1))
        else:
            zcr = 0.0

        rms = float(np.sqrt(np.mean(sig ** 2)))

        return {
            "mean": mean_val,
            "std": float(np.std(sig)),
            "var": float(np.var(sig)),
            "max": float(np.max(sig)),
            "min": float(np.min(sig)),
            "range": float(np.ptp(sig)),
            "rms": rms,
            "zcr": zcr,
        }

    @staticmethod
    def extract_frequency_domain(signal: np.ndarray, fs: float) -> dict:
        """
        Extracts consistent frequency-domain features using Welch's PSD on the
        AC (mean-removed) signal across all window lengths (no rfft/welch discontinuity).
        """
        sig = np.nan_to_num(signal.astype(float), nan=0.0, posinf=0.0, neginf=0.0)
        if len(sig) < 4 or fs <= 0:
            return {"dom_freq": 0.0, "spec_energy": 0.0, "freq_entropy": 0.0}

        sig_ac = sig - np.mean(sig)
        if np.allclose(sig_ac, 0.0, atol=1e-12):
            return {"dom_freq": 0.0, "spec_energy": 0.0, "freq_entropy": 0.0}

        nperseg = min(len(sig_ac), 128)
        noverlap = min(nperseg // 2, nperseg - 1)
        freqs, psd = welch(sig_ac, fs=fs, nperseg=nperseg, noverlap=noverlap)

        total_psd = float(np.sum(psd))
        if len(psd) == 0 or total_psd <= 1e-12:
            return {"dom_freq": 0.0, "spec_energy": 0.0, "freq_entropy": 0.0}

        dominant_freq = float(freqs[int(np.argmax(psd))])
        df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
        spectral_energy = float(total_psd * df)

        psd_norm = psd / total_psd
        freq_entropy = float(entropy(psd_norm))
        if not np.isfinite(freq_entropy):
            freq_entropy = 0.0

        return {
            "dom_freq": dominant_freq,
            "spec_energy": spectral_energy,
            "freq_entropy": freq_entropy,
        }

    @classmethod
    def extract_features_from_window(
        cls,
        window_df: pd.DataFrame,
        feature_cols: list,
        fs: float,
        include_magnitude: bool = True,
    ) -> dict:
        """Extracts metadata + kinematic features (and optional magnitude channels) from a single window."""
        features = {}

        metadata_cols = ["dataset_name", "subject_id", "session_id", "trial_id", "sensor_id", "activity"]
        for m in metadata_cols:
            if m in window_df.columns and not window_df[m].empty:
                mode_vals = window_df[m].mode()
                features[m] = mode_vals.iloc[0] if not mode_vals.empty else window_df[m].iloc[0]

        for aux in cls.AUX_PROPAGATE_COLS:
            if aux in window_df.columns and not window_df[aux].isnull().all():
                if aux == "is_correct":
                    features[aux] = int(round(float(window_df[aux].mean())))
                else:
                    features[aux] = float(window_df[aux].mean())

        work_df = window_df
        cols_to_extract = list(feature_cols)

        if include_magnitude:
            extra = {}
            if all(c in window_df.columns for c in ["ax", "ay", "az"]) and "a_mag" not in cols_to_extract:
                ax = pd.to_numeric(window_df["ax"], errors="coerce").fillna(0.0).values
                ay = pd.to_numeric(window_df["ay"], errors="coerce").fillna(0.0).values
                az = pd.to_numeric(window_df["az"], errors="coerce").fillna(0.0).values
                extra["a_mag"] = np.sqrt(ax ** 2 + ay ** 2 + az ** 2)
                cols_to_extract.append("a_mag")
            if all(c in window_df.columns for c in ["gx", "gy", "gz"]) and "g_mag" not in cols_to_extract:
                gx = pd.to_numeric(window_df["gx"], errors="coerce").fillna(0.0).values
                gy = pd.to_numeric(window_df["gy"], errors="coerce").fillna(0.0).values
                gz = pd.to_numeric(window_df["gz"], errors="coerce").fillna(0.0).values
                extra["g_mag"] = np.sqrt(gx ** 2 + gy ** 2 + gz ** 2)
                cols_names_extra = extra
                cols_to_extract.append("g_mag")
            if extra:
                work_df = window_df.assign(**extra)

        for col in cols_to_extract:
            if col not in work_df.columns or work_df[col].isnull().all():
                continue

            signal = pd.to_numeric(work_df[col], errors="coerce").fillna(0.0).values
            td_feats = cls.extract_time_domain(signal)
            for k, v in td_feats.items():
                features[f"{col}_{k}"] = v

            fd_feats = cls.extract_frequency_domain(signal, fs=fs)
            for k, v in fd_feats.items():
                features[f"{col}_{k}"] = v

        return features

    @classmethod
    def extract_batch_from_trial(
        cls,
        trial_data: np.ndarray,
        feature_cols: list,
        fs: float,
        window_len: int,
        step_size: int,
        metadata: dict,
        aux_arrays: dict = None,
        include_magnitude: bool = True,
    ) -> list:
        """
        Vectorized sliding-window feature extractor for a continuous trial (T, C).
        Mathematically equivalent to `extract_features_from_window` across all windows.
        """
        n_samples = trial_data.shape[0]
        if n_samples < window_len:
            return []

        col_map = {col: idx for idx, col in enumerate(feature_cols)}
        cols_names = list(feature_cols)
        mats = [np.nan_to_num(trial_data.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)]

        if include_magnitude:
            if all(c in col_map for c in ("ax", "ay", "az")):
                a_mag = np.sqrt(
                    mats[0][:, col_map["ax"]] ** 2
                    + mats[0][:, col_map["ay"]] ** 2
                    + mats[0][:, col_map["az"]] ** 2
                )[:, None]
                mats.append(a_mag)
                cols_names.append("a_mag")
            if all(c in col_map for c in ("gx", "gy", "gz")):
                g_mag = np.sqrt(
                    mats[0][:, col_map["gx"]] ** 2
                    + mats[0][:, col_map["gy"]] ** 2
                    + mats[0][:, col_map["gz"]] ** 2
                )[:, None]
                mats.append(g_mag)
                cols_names.append("g_mag")

        full_mat = np.concatenate(mats, axis=1)
        wins = sliding_window_view(full_mat, window_shape=window_len, axis=0)[::step_size]
        wins = np.transpose(wins, (0, 2, 1))  # (N_win, window_len, C_total)
        n_win = wins.shape[0]
        if n_win == 0:
            return []

        means = np.mean(wins, axis=1)
        stds = np.std(wins, axis=1)
        vars_ = np.var(wins, axis=1)
        maxs = np.max(wins, axis=1)
        mins = np.min(wins, axis=1)
        ranges = maxs - mins
        rms = np.sqrt(np.mean(wins ** 2, axis=1))

        wins_ac = wins - means[:, None, :]
        if window_len > 1:
            zcrs = np.sum(np.diff(np.signbit(wins_ac), axis=1), axis=1) / float(window_len - 1)
        else:
            zcrs = np.zeros_like(means)

        nperseg = min(window_len, 128)
        noverlap = min(nperseg // 2, nperseg - 1)
        freqs, psd = welch(wins_ac, fs=fs, nperseg=nperseg, noverlap=noverlap, axis=1)
        total_psd = np.sum(psd, axis=1)
        df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0

        zero_mask = np.all(np.abs(wins_ac) <= 1e-12, axis=1) | (total_psd <= 1e-12)
        dom_idx = np.argmax(psd, axis=1)
        dom_freqs = np.where(zero_mask, 0.0, freqs[dom_idx])
        spec_energies = np.where(zero_mask, 0.0, total_psd * df)

        safe_tot = np.where(total_psd > 1e-12, total_psd, 1.0)
        psd_norm = psd / safe_tot[:, None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            ent_terms = np.where(psd_norm > 0.0, psd_norm * np.log(psd_norm), 0.0)
        freq_entropies = np.where(zero_mask, 0.0, -np.sum(ent_terms, axis=1))

        aux_win_vals = {}
        if aux_arrays:
            for aux_k, aux_arr in aux_arrays.items():
                aux_wins = sliding_window_view(aux_arr, window_shape=window_len)[::step_size]
                agg = np.nanmean(aux_wins, axis=1)
                if aux_k == "is_correct":
                    aux_win_vals[aux_k] = np.rint(agg).astype(int)
                else:
                    aux_win_vals[aux_k] = agg

        rows = []
        for i in range(n_win):
            row = dict(metadata)
            for aux_k, arr in aux_win_vals.items():
                row[aux_k] = arr[i].item()
            for c_idx, col in enumerate(cols_names):
                row[f"{col}_mean"] = float(means[i, c_idx])
                row[f"{col}_std"] = float(stds[i, c_idx])
                row[f"{col}_var"] = float(vars_[i, c_idx])
                row[f"{col}_max"] = float(maxs[i, c_idx])
                row[f"{col}_min"] = float(mins[i, c_idx])
                row[f"{col}_range"] = float(ranges[i, c_idx])
                row[f"{col}_rms"] = float(rms[i, c_idx])
                row[f"{col}_zcr"] = float(zcrs[i, c_idx])
                row[f"{col}_dom_freq"] = float(dom_freqs[i, c_idx])
                row[f"{col}_spec_energy"] = float(spec_energies[i, c_idx])
                row[f"{col}_freq_entropy"] = float(freq_entropies[i, c_idx])
            rows.append(row)

        return rows

    @classmethod
    def process_windows(
        cls,
        windows: list,
        feature_cols: list,
        fs: float,
        include_magnitude: bool = True,
    ) -> pd.DataFrame:
        """Converts a list of window DataFrames into a feature DataFrame with zero NaNs."""
        feature_rows = []
        for w in windows:
            feats = cls.extract_features_from_window(w, feature_cols, fs, include_magnitude=include_magnitude)
            if feats:
                feature_rows.append(feats)
        return pd.DataFrame(feature_rows)
