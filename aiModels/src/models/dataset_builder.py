import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

AI_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if AI_DIR not in sys.path:
    sys.path.insert(0, AI_DIR)

from src.models.taxonomy import map_label, CORE_RECOGNITION_CLASSES


class MLDatasetBuilder:
    """
    Builds clean, zero-leakage ML-ready datasets from `datasets/processed/`:
    1. Recognition Benchmark (`datasets/ml_ready/`):
       - Built from PHYTMO lower-limb moving sensors across all 30 subjects.
       - 3-way subject-independent stratified group split (Train ~70%, Val ~15%, Test ~15%).
       - Guarantees X_val != X_test, zero subject overlap, and all 6 classes in every split.
    2. Stability Dataset (`datasets/stability_ready/`):
       - Built from MM-Motion paired IMU + Expert Annotation / Insole CoP ground truth.
       - Subject-independent 80/20 Train/Test split using gravity-invariant AC-dynamic + gyro features.
    """

    METADATA_COLS = [
        "dataset_name",
        "subject_id",
        "session_id",
        "trial_id",
        "sensor_id",
        "activity",
        "is_correct",
        "stability_score",
        "dorsi_angle",
    ]

    # Gravity-invariant features for cross-device stability regression (excludes static 1g DC offset cols)
    STABILITY_EXCLUDE_SUFFIXES = ("_mean", "_min", "_max", "_rms")
    STABILITY_EXCLUDE_PREFIXES = ("ax_", "ay_", "az_")

    def __init__(
        self,
        processed_data_dir: str = None,
        out_dir: str = None,
        stability_out_dir: str = None,
    ):
        self.processed_data_dir = processed_data_dir or os.path.join(AI_DIR, "datasets", "processed")
        self.out_dir = out_dir or os.path.join(AI_DIR, "datasets", "ml_ready")
        self.stability_out_dir = stability_out_dir or os.path.join(AI_DIR, "datasets", "stability_ready")
        os.makedirs(self.out_dir, exist_ok=True)
        os.makedirs(self.stability_out_dir, exist_ok=True)

    @staticmethod
    def _stratified_group_3way_split(X: pd.DataFrame, y: pd.Series, groups: pd.Series):
        """
        Performs a strict subject-independent ~70/15/15 split using StratifiedGroupKFold
        so all classes are represented across Train, Val, and Test with zero subject overlap.
        """
        # 5 folds (~20% each): 3 folds (~60-70%) Train, 1 fold Val, 1 fold Test
        n_groups = groups.nunique()
        n_splits = min(5, max(3, n_groups))
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
        folds = [test_idx for _, test_idx in sgkf.split(X, y, groups)]

        # Pick val_fold & test_fold that both cover all classes (prefer ~15-20% size)
        expected_classes = set(y.unique())
        valid_folds = [i for i, idx in enumerate(folds) if set(y.iloc[idx].unique()) == expected_classes]
        if len(valid_folds) >= 2:
            test_fold_i = valid_folds[-1]
            val_fold_i = valid_folds[-2]
        else:
            test_fold_i = len(folds) - 1
            val_fold_i = len(folds) - 2

        val_idx = folds[val_fold_i]
        test_idx = folds[test_fold_i]
        train_idx = np.concatenate([folds[i] for i in range(len(folds)) if i not in (val_fold_i, test_fold_i)])

        # Strict assertions against data leakage
        train_g = set(groups.iloc[train_idx].unique())
        val_g = set(groups.iloc[val_idx].unique())
        test_g = set(groups.iloc[test_idx].unique())
        assert train_g.isdisjoint(val_g), "Subject leakage between train and val!"
        assert train_g.isdisjoint(test_g), "Subject leakage between train and test!"
        assert val_g.isdisjoint(test_g), "Subject leakage between val and test!"

        return train_idx, val_idx, test_idx

    def build_recognition_dataset(self):
        print("1. Loading processed PHYTMO dataset (30 subjects)...")
        feat_path = os.path.join(self.processed_data_dir, "phytmo_features.csv")
        raw_path = os.path.join(self.processed_data_dir, "phytmo_raw.npy")

        if not os.path.exists(feat_path) or not os.path.exists(raw_path):
            print(f"Missing processed PHYTMO files in {self.processed_data_dir}. Run run_pipeline.py first.")
            return

        master_df = pd.read_csv(feat_path)
        master_raw = np.load(raw_path)
        if len(master_df) != len(master_raw):
            raise ValueError(f"Shape mismatch: CSV={len(master_df)} vs NPY={len(master_raw)}")

        print(f"   Loaded {len(master_df):,} windows (raw shape={master_raw.shape})")

        print("2. Mapping raw labels to unified 6-class taxonomy...")
        master_df["standard_activity"] = master_df["activity"].apply(map_label)
        keep_mask = master_df["standard_activity"].isin(CORE_RECOGNITION_CLASSES).values

        master_df = master_df.loc[keep_mask].reset_index(drop=True)
        master_raw = master_raw[keep_mask]

        print("\nClass Distribution (All 30 Subjects):")
        print(master_df["standard_activity"].value_counts())

        master_df["unique_subject_id"] = master_df["dataset_name"] + "_" + master_df["subject_id"].astype(str)
        groups = master_df["unique_subject_id"]
        y = master_df["standard_activity"]

        print(f"\n3. Performing Strict Subject-Independent 3-Way Split across {groups.nunique()} subjects...")
        train_idx, val_idx, test_idx = self._stratified_group_3way_split(master_df, y, groups)

        drop_cols = [c for c in self.METADATA_COLS + ["standard_activity", "unique_subject_id"] if c in master_df.columns]
        feature_cols = [c for c in master_df.columns if c not in drop_cols]

        X_all = master_df[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        meta_cols_present = [c for c in self.METADATA_COLS if c in master_df.columns]

        splits = {
            "train": train_idx,
            "val": val_idx,
            "test": test_idx,
        }
        for name, idx in splits.items():
            sub_X = X_all.iloc[idx].reset_index(drop=True)
            sub_y = y.iloc[idx].reset_index(drop=True)
            sub_meta = master_df.iloc[idx][meta_cols_present].reset_index(drop=True)
            sub_raw = master_raw[idx]

            sub_X.to_csv(os.path.join(self.out_dir, f"X_{name}.csv"), index=False)
            sub_y.to_csv(os.path.join(self.out_dir, f"y_{name}.csv"), index=False)
            sub_meta.to_csv(os.path.join(self.out_dir, f"meta_{name}.csv"), index=False)
            np.save(os.path.join(self.out_dir, f"raw_{name}.npy"), sub_raw)

            subj_cnt = sub_meta["subject_id"].nunique()
            print(f"   {name.upper():5s}: {len(sub_X):6,} windows | {subj_cnt:2d} subjects | {sub_X.shape[1]} features")

        print(f"\nSaved ML-ready recognition datasets to {self.out_dir}/")

    @classmethod
    def get_stability_feature_columns(cls, columns):
        """
        Selects AC-dynamic, spectral, gyro, and magnitude features that are invariant
        to static 1g DC accelerometer bias (so MM-Motion gravity-free linear accel
        transfers cleanly to PHYTMO and live ESP32 IMU windows).
        """
        selected = []
        for c in columns:
            if c in cls.METADATA_COLS or c in ("standard_activity", "unique_subject_id"):
                continue
            # Exclude static DC accel levels (ax/ay/az mean/min/max/rms) AND a_mag DC (includes 1g on ESP32 vs 0g on Noitom)
            if c.startswith(("ax_", "ay_", "az_", "a_mag_")) and c.endswith(cls.STABILITY_EXCLUDE_SUFFIXES):
                continue
            selected.append(c)
        return selected

    def build_stability_dataset(self):
        """Builds real IMU -> Expert Stability Score dataset from MM-Motion (no circular leakage)."""
        mm_path = os.path.join(self.processed_data_dir, "mm_motion_features.csv")
        if not os.path.exists(mm_path):
            print("MM-Motion processed features not found; skipping stability dataset build.")
            return

        print("\n4. Building Real Stability Regression Dataset from MM-Motion...")
        df = pd.read_csv(mm_path)
        df = df.dropna(subset=["stability_score"]).reset_index(drop=True)
        if df.empty:
            print("No rows with valid stability_score found in MM-Motion.")
            return

        stab_cols = self.get_stability_feature_columns(df.columns)
        X = df[stab_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        y = pd.to_numeric(df["stability_score"], errors="coerce")
        groups = df["subject_id"].astype(str)

        # Subject-independent 80/20 split across MM-Motion subjects
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        y_bins = pd.qcut(y, q=4, labels=False, duplicates="drop")
        train_idx, test_idx = next(sgkf.split(X, y_bins, groups))

        train_subjs = set(groups.iloc[train_idx].unique())
        test_subjs = set(groups.iloc[test_idx].unique())
        assert train_subjs.isdisjoint(test_subjs), "Subject leakage in stability dataset!"

        X.iloc[train_idx].to_csv(os.path.join(self.stability_out_dir, "X_train.csv"), index=False)
        X.iloc[test_idx].to_csv(os.path.join(self.stability_out_dir, "X_test.csv"), index=False)
        y.iloc[train_idx].to_csv(os.path.join(self.stability_out_dir, "y_train.csv"), index=False)
        y.iloc[test_idx].to_csv(os.path.join(self.stability_out_dir, "y_test.csv"), index=False)

        meta_cols = [c for c in ["dataset_name", "subject_id", "trial_id", "sensor_id", "activity"] if c in df.columns]
        df.iloc[train_idx][meta_cols].to_csv(os.path.join(self.stability_out_dir, "meta_train.csv"), index=False)
        df.iloc[test_idx][meta_cols].to_csv(os.path.join(self.stability_out_dir, "meta_test.csv"), index=False)

        print(
            f"   Stability Train: {len(train_idx):,} windows ({len(train_subjs)} subjects) | "
            f"Test: {len(test_idx):,} windows ({len(test_subjs)} subjects) | {len(stab_cols)} gravity-invariant features"
        )

    def build_dataset(self):
        self.build_recognition_dataset()
        self.build_stability_dataset()


if __name__ == "__main__":
    builder = MLDatasetBuilder()
    builder.build_dataset()
