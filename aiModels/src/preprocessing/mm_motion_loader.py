import os
import re
import zipfile
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd

from src.preprocessing.base_loader import BaseDatasetLoader, DataType
from src.evaluation.stability_estimation import compute_cop_from_insole, calculate_stability_metrics


class MMMotionLoader(BaseDatasetLoader):
    """
    Loader for the MM-Motion dataset across all available subject zips (01..29).
    - Normalizes Windows backslash archive paths.
    - Extracts lower-limb Noitom IMU streams (*N*.csv: RightLeg, RightFoot, LeftLeg, LeftFoot)
      converting Gyro rad/s -> deg/s and parsing Local-Time into seconds.
    - Parses clinical `Expert Annotation Results.xlsx` (stdlib XML, no openpyxl needed)
      and paired Foot-Pressure CoP insoles (*F*.csv) to attach real ground-truth
      `stability_score` (0..100) per (subject_id, pose).
    """

    RAD_TO_DEG = 180.0 / np.pi

    POSE_LABELS = {
        "pose01": "HurdleStep_Right",
        "pose02": "HurdleStep_Left",
        "pose03": "InlineLunge_Right",
        "pose04": "InlineLunge_Left",
        "pose05": "SingleLegHop_Right",
        "pose06": "SingleLegHop_Left",
        "pose07": "SingleLegSquat_Right",
        "pose08": "SingleLegSquat_Left",
        "pose09": "DeepSquat",
        "pose10": "ProneKneeFlexion_Right",
        "pose11": "ProneKneeFlexion_Left",
        "pose12": "Ankle_PlantarDorsiflexion_Right",
        "pose13": "Ankle_Circles_Right",
        "pose14": "Ankle_PlantarDorsiflexion_Left",
        "pose15": "Ankle_Circles_Left",
        "pose16": "DropJump",
    }

    LOWER_SEGMENTS = [
        ("Rthigh", "RightUpLeg"),
        ("Rshin", "RightLeg"),
        ("Rfoot", "RightFoot"),
        ("Lthigh", "LeftUpLeg"),
        ("Lshin", "LeftLeg"),
        ("Lfoot", "LeftFoot"),
    ]

    def __init__(self, raw_data_path: str = "datasets/raw/MM-Motion", max_subjects: int = None):
        super().__init__(raw_data_path)
        self.max_subjects = max_subjects
        self.expert_scores = self._load_expert_annotations()

    @property
    def data_type(self) -> DataType:
        return DataType.IMU

    @staticmethod
    def _col_letters_to_idx(ref: str) -> int:
        letters = "".join(ch for ch in ref if ch.isalpha())
        idx = 0
        for ch in letters:
            idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
        return idx - 1

    def _load_expert_annotations(self) -> dict:
        """
        Parses `Expert Annotation Results.xlsx` into {(subject_id, pose_id): score_0_to_100}.
        The Excel summary table stores per-pose clinician scores out of 10.
        """
        xlsx_path = os.path.join(self.raw_data_path, "Expert Annotation Results.xlsx")
        scores = {}
        if not os.path.exists(xlsx_path):
            return scores

        try:
            with zipfile.ZipFile(xlsx_path, "r") as z:
                ss = []
                if "xl/sharedStrings.xml" in z.namelist():
                    root = ET.fromstring(z.read("xl/sharedStrings.xml"))
                    for si in root:
                        ss.append("".join(t.text or "" for t in si.iter() if t.tag.endswith("t")))

                ws = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
                ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
                rows = []
                for row in ws.findall(".//m:sheetData/m:row", ns):
                    row_dict = {}
                    for c in row.findall("m:c", ns):
                        ref = c.get("r", "")
                        col_idx = self._col_letters_to_idx(ref) if ref else len(row_dict)
                        t = c.get("t")
                        v = c.find("m:v", ns)
                        val = v.text if v is not None else ""
                        if t == "s" and val.isdigit():
                            val = ss[int(val)]
                        row_dict[col_idx] = val
                    rows.append(row_dict)

            header_row = None
            for idx, r in enumerate(rows):
                if r.get(0, "").strip() == "动作 ID":
                    header_row = idx
                    break
            if header_row is None:
                return scores

            col_to_subj = {}
            for col_idx, val in rows[header_row].items():
                m = re.match(r"Subject(\d+)", str(val).strip(), re.IGNORECASE)
                if m:
                    col_to_subj[col_idx] = f"subject{int(m.group(1)):02d}"

            for r in rows[header_row + 1 : header_row + 17]:
                pose_num_str = str(r.get(0, "")).strip()
                if not pose_num_str.isdigit():
                    continue
                pose_key = f"pose{int(pose_num_str):02d}"
                for col_idx, subj_id in col_to_subj.items():
                    raw_val = r.get(col_idx, "")
                    try:
                        # Clinician score is 0..10; scale cleanly to 0..100
                        score_100 = float(np.clip(float(raw_val) * 10.0, 0.0, 100.0))
                        scores[(subj_id, pose_key)] = score_100
                    except (TypeError, ValueError):
                        continue
        except Exception as e:
            print(f"Warning: Could not parse Expert Annotation Results.xlsx: {e}")

        return scores

    @staticmethod
    def _parse_local_time_seconds(series: pd.Series) -> np.ndarray:
        """Vectorized parser for HH:MM:SS:ms strings into relative seconds."""
        parts = series.astype(str).str.strip().str.split(":", expand=True)
        if parts.shape[1] == 4:
            h = pd.to_numeric(parts[0], errors="coerce").fillna(0).values
            m = pd.to_numeric(parts[1], errors="coerce").fillna(0).values
            s = pd.to_numeric(parts[2], errors="coerce").fillna(0).values
            ms = pd.to_numeric(parts[3], errors="coerce").fillna(0).values
            secs = h * 3600.0 + m * 60.0 + s + ms / 1000.0
        else:
            secs = np.arange(len(series), dtype=float) / 90.0
        if len(secs) > 1:
            diffs = np.diff(secs)
            if np.any(diffs < -43200):
                secs = np.where(secs < secs[0], secs + 86400.0, secs)
            secs = secs - secs[0]
        return secs

    @classmethod
    def _target_n_columns(cls) -> set:
        cols = {"Local-Time"}
        for _, seg_prefix in cls.LOWER_SEGMENTS:
            for suffix in ["Acce-x", "Acce-y", "Acce-z", "Gyro-x", "Gyro-y", "Gyro-z"]:
                cols.add(f"{seg_prefix}-Sensor-{suffix}")
        return cols

    def load_data(self) -> pd.DataFrame:
        if not os.path.exists(self.raw_data_path):
            print(f"Warning: MM-Motion path not found: {self.raw_data_path}")
            return pd.DataFrame(columns=self.get_expected_columns())

        zip_files = sorted(
            f for f in os.listdir(self.raw_data_path)
            if re.match(r"subject\d+\.zip$", f, re.IGNORECASE)
        )
        if self.max_subjects is not None:
            zip_files = zip_files[: self.max_subjects]

        all_frames = []
        for zip_filename in zip_files:
            zip_path = os.path.join(self.raw_data_path, zip_filename)
            try:
                with zipfile.ZipFile(zip_path, "r") as z:
                    # Index pressure insole files (*F*.csv) for optional CoP stability cross-check
                    f_lookup = {}
                    n_entries = []
                    for orig_name in z.namelist():
                        norm = orig_name.replace("\\", "/")
                        parts = [p for p in norm.split("/") if p]
                        if len(parts) == 4 and parts[3].endswith(".csv"):
                            subj, pose, rep, fname = parts
                            if re.match(r"\d{4}F\d+\.csv$", fname):
                                f_lookup[(subj, pose, rep)] = orig_name
                            elif re.match(r"\d{4}N\d+\.csv$", fname):
                                n_entries.append((orig_name, subj, pose, rep, fname))

                    for orig_name, subj, pose, rep, fname in n_entries:
                        expert_score = self.expert_scores.get((subj.lower(), pose.lower()), np.nan)
                        # Compute insole CoP stability if matching F file exists and expert score missing
                        cop_stability = np.nan
                        if np.isnan(expert_score) and (subj, pose, rep) in f_lookup:
                            try:
                                with z.open(f_lookup[(subj, pose, rep)]) as ff:
                                    df_f = pd.read_csv(ff)
                                rename_map = {f"R{j}(g)": f"R{j}" for j in range(1, 49)}
                                rename_map.update({f"L{j}(g)": f"L{j}" for j in range(1, 49)})
                                df_f = df_f.rename(columns=rename_map)
                                cop_df = compute_cop_from_insole(df_f)
                                if not cop_df.empty:
                                    cop_stability = calculate_stability_metrics(cop_df, fs=5.5)["stability_index"]
                            except Exception:
                                pass

                        stab_val = expert_score if not np.isnan(expert_score) else cop_stability

                        target_cols = self._target_n_columns()
                        with z.open(orig_name) as nf:
                            df_n = pd.read_csv(nf, usecols=lambda c: c in target_cols)

                        if "Local-Time" not in df_n.columns or len(df_n) < 20:
                            continue
                        ts = self._parse_local_time_seconds(df_n["Local-Time"])
                        n = len(df_n)
                        activity_name = self.POSE_LABELS.get(pose.lower(), pose)
                        trial_id = f"{pose}_{rep}"

                        for sensor_id, seg_prefix in self.LOWER_SEGMENTS:
                            ax_c = f"{seg_prefix}-Sensor-Acce-x"
                            ay_c = f"{seg_prefix}-Sensor-Acce-y"
                            az_c = f"{seg_prefix}-Sensor-Acce-z"
                            gx_c = f"{seg_prefix}-Sensor-Gyro-x"
                            gy_c = f"{seg_prefix}-Sensor-Gyro-y"
                            gz_c = f"{seg_prefix}-Sensor-Gyro-z"
                            if not all(c in df_n.columns for c in [ax_c, ay_c, az_c, gx_c, gy_c, gz_c]):
                                continue

                            # Skip stationary leg on unilateral poses (Right-only or Left-only)
                            if "_Right" in activity_name and sensor_id.startswith("L"):
                                continue
                            if "_Left" in activity_name and sensor_id.startswith("R"):
                                continue

                            df_unified = pd.DataFrame(
                                {
                                    "dataset_name": ["MM-Motion"] * n,
                                    "subject_id": [subj] * n,
                                    "session_id": [rep] * n,
                                    "trial_id": [trial_id] * n,
                                    "timestamp": ts,
                                    "sensor_id": [sensor_id] * n,
                                    "activity": [activity_name] * n,
                                    "stability_score": [stab_val] * n,
                                    "ax": pd.to_numeric(df_n[ax_c], errors="coerce"),
                                    "ay": pd.to_numeric(df_n[ay_c], errors="coerce"),
                                    "az": pd.to_numeric(df_n[az_c], errors="coerce"),
                                    "gx": pd.to_numeric(df_n[gx_c], errors="coerce") * self.RAD_TO_DEG,
                                    "gy": pd.to_numeric(df_n[gy_c], errors="coerce") * self.RAD_TO_DEG,
                                    "gz": pd.to_numeric(df_n[gz_c], errors="coerce") * self.RAD_TO_DEG,
                                }
                            )
                            all_frames.append(df_unified)
            except Exception as e:
                print(f"Error reading {zip_path}: {e}")

        if not all_frames:
            return pd.DataFrame(columns=self.get_expected_columns())

        full_df = pd.concat(all_frames, ignore_index=True)
        self.validate_schema(full_df)
        print(
            f"MMMotionLoader loaded {len(full_df):,} rows across "
            f"{full_df['subject_id'].nunique()} subjects."
        )
        return full_df
