import os
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd
import joblib
import onnx

AI_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT_DIR = os.path.dirname(AI_DIR)
WEB_DIR = os.path.join(ROOT_DIR, "web")
if AI_DIR not in sys.path:
    sys.path.insert(0, AI_DIR)
if WEB_DIR not in sys.path:
    sys.path.insert(0, WEB_DIR)

from src.preprocessing.base_loader import BaseDatasetLoader, DataType
from src.preprocessing.pipeline import PreprocessingPipeline
from src.preprocessing.akira_loader import AkiraDatasetLoader
from src.feature_extraction.extractors import FeatureExtractor
from src.evaluation.smoothness_metrics import calculate_smoothness
from src.evaluation.stability_estimation import calculate_stability_metrics


class _SyntheticLoader(BaseDatasetLoader):
    def __init__(self, fs_in=157.0):
        super().__init__("")
        self.fs_in = fs_in

    @property
    def data_type(self) -> DataType:
        return DataType.IMU

    def load_data(self) -> pd.DataFrame:
        n = int(self.fs_in * 6.0)
        t = np.linspace(0.0, 6.0, n, endpoint=False)
        return pd.DataFrame({
            "dataset_name": ["SYNTH"] * n,
            "subject_id": ["S01"] * n,
            "session_id": ["1"] * n,
            "trial_id": ["T1"] * n,
            "timestamp": t,
            "sensor_id": ["Lshin"] * n,
            "activity": ["Walking"] * n,
            "ax": 0.95 + 0.3 * np.sin(2 * np.pi * 1.3 * t),
            "ay": 0.1 * np.cos(2 * np.pi * 1.3 * t),
            "az": 0.2 * np.sin(2 * np.pi * 1.3 * t),
            "gx": 20.0 * np.sin(2 * np.pi * 1.3 * t),
            "gy": 90.0 * np.cos(2 * np.pi * 1.3 * t),
            "gz": 10.0 * np.sin(2 * np.pi * 1.3 * t),
        })


class TestDspAndPipeline(unittest.TestCase):
    def test_frequency_domain_consistent_across_lengths(self):
        """Verify spectral energy and dominant freq do not jump across len=200 vs 314."""
        fs = 100.0
        t200 = np.linspace(0, 2.0, 200, endpoint=False)
        t314 = np.linspace(0, 3.14, 314, endpoint=False)
        s200 = 1.0 + 0.5 * np.sin(2 * np.pi * 2.0 * t200)
        s314 = 1.0 + 0.5 * np.sin(2 * np.pi * 2.0 * t314)

        f200 = FeatureExtractor.extract_frequency_domain(s200, fs=fs)
        f314 = FeatureExtractor.extract_frequency_domain(s314, fs=fs)

        self.assertLess(abs(f200["dom_freq"] - 2.0), 0.8)
        self.assertLess(abs(f314["dom_freq"] - 2.0), 0.8)
        self.assertGreater(f200["spec_energy"], 0.08)
        self.assertLess(f200["spec_energy"], 0.20)
        self.assertGreater(f314["spec_energy"], 0.08)
        self.assertLess(f314["spec_energy"], 0.20)

        f_const = FeatureExtractor.extract_frequency_domain(np.ones(200), fs=fs)
        self.assertTrue(all(np.isfinite(v) for v in f_const.values()))
        self.assertEqual(f_const["spec_energy"], 0.0)

    def test_batch_vs_single_window_feature_parity(self):
        """Verify vectorized trial extraction matches single-window extraction."""
        rng = np.random.default_rng(7)
        cols = ["ax", "ay", "az", "gx", "gy", "gz"]
        arr = rng.normal(0.0, 1.0, size=(300, 6))
        df_win = pd.DataFrame(arr[:200], columns=cols)
        df_win["dataset_name"] = "TEST"
        df_win["subject_id"] = "S1"
        df_win["session_id"] = "1"
        df_win["trial_id"] = "T1"
        df_win["sensor_id"] = "Lshin"
        df_win["activity"] = "Walking"

        single = FeatureExtractor.extract_features_from_window(df_win, cols, fs=100.0, include_magnitude=True)
        batch = FeatureExtractor.extract_batch_from_trial(
            arr, cols, fs=100.0, window_len=200, step_size=100,
            metadata={"dataset_name": "TEST", "subject_id": "S1", "session_id": "1", "trial_id": "T1", "sensor_id": "Lshin", "activity": "Walking"},
            include_magnitude=True,
        )
        self.assertEqual(len(batch), 2)
        for k, v in single.items():
            if isinstance(v, (int, float)):
                self.assertTrue(np.isclose(v, batch[0][k], rtol=1e-6, atol=1e-6), f"Mismatch on {k}: {v} vs {batch[0][k]}")

    def test_pipeline_resamples_to_exact_200_samples(self):
        """Pipeline must resample non-100Hz sources cleanly to (N, 200, 6) with 0 NaNs."""
        pipeline = PreprocessingPipeline(_SyntheticLoader(fs_in=157.4), target_fs=100.0)
        feats, raw = pipeline.run()
        self.assertFalse(feats.empty)
        self.assertEqual(raw.shape[1:], (200, 6))
        self.assertEqual(len(feats), len(raw))
        self.assertEqual(feats.isna().sum().sum(), 0)
        self.assertTrue(np.isfinite(raw).all())

    def test_smoothness_and_cop_edge_cases(self):
        jerk, sparc = calculate_smoothness(np.ones((200, 3)), fs=100.0, in_g_units=True)
        self.assertEqual(jerk, 0.0)
        self.assertEqual(sparc, 0.0)

        t = np.linspace(0, 2.0, 200, endpoint=False)
        sig = np.sin(2 * np.pi * 1.0 * t)
        j, sp = calculate_smoothness(sig, fs=100.0, in_g_units=True)
        self.assertGreater(j, 35.0)
        self.assertLess(j, 50.0)
        self.assertLessEqual(sp, 0.0)

        df_collinear = pd.DataFrame({"cop_x": np.zeros(50), "cop_y": np.linspace(0, 1, 50)})
        res = calculate_stability_metrics(df_collinear, fs=100.0)
        self.assertGreaterEqual(res["stability_index"], 0.0)
        self.assertLessEqual(res["stability_index"], 100.0)


class TestEndToEndArtifacts(unittest.TestCase):
    def test_ml_ready_splits_have_zero_subject_leakage(self):
        ml_dir = os.path.join(AI_DIR, "datasets", "ml_ready")
        X_tr = pd.read_csv(os.path.join(ml_dir, "X_train.csv"))
        X_va = pd.read_csv(os.path.join(ml_dir, "X_val.csv"))
        X_te = pd.read_csv(os.path.join(ml_dir, "X_test.csv"))
        m_tr = pd.read_csv(os.path.join(ml_dir, "meta_train.csv"))
        m_va = pd.read_csv(os.path.join(ml_dir, "meta_val.csv"))
        m_te = pd.read_csv(os.path.join(ml_dir, "meta_test.csv"))
        y_te = pd.read_csv(os.path.join(ml_dir, "y_test.csv")).squeeze()

        self.assertEqual(list(X_tr.columns), list(X_va.columns))
        self.assertEqual(list(X_tr.columns), list(X_te.columns))
        self.assertEqual(X_tr.isna().sum().sum(), 0)
        self.assertEqual(X_va.isna().sum().sum(), 0)
        self.assertEqual(X_te.isna().sum().sum(), 0)
        self.assertFalse(X_va.equals(X_te), "Validation and Test sets must not be identical!")

        s_tr = set(m_tr["subject_id"].unique())
        s_va = set(m_va["subject_id"].unique())
        s_te = set(m_te["subject_id"].unique())
        self.assertTrue(s_tr.isdisjoint(s_va))
        self.assertTrue(s_tr.isdisjoint(s_te))
        self.assertTrue(s_va.isdisjoint(s_te))
        self.assertGreaterEqual(len(s_te), 3)
        self.assertEqual(y_te.nunique(), 6)

        for split_meta in [m_tr, m_va, m_te]:
            kfel = split_meta[split_meta["activity"].astype(str).str.startswith("KFEL")]
            kfer = split_meta[split_meta["activity"].astype(str).str.startswith("KFER")]
            self.assertTrue(all(s.startswith("L") for s in kfel["sensor_id"]))
            self.assertTrue(all(s.startswith("R") for s in kfer["sensor_id"]))

    def test_stability_ready_zero_subject_leakage(self):
        stab_dir = os.path.join(AI_DIR, "datasets", "stability_ready")
        m_tr = pd.read_csv(os.path.join(stab_dir, "meta_train.csv"))
        m_te = pd.read_csv(os.path.join(stab_dir, "meta_test.csv"))
        self.assertTrue(set(m_tr["subject_id"]).isdisjoint(set(m_te["subject_id"])))

    def test_models_and_onnx_valid(self):
        rec_dir = os.path.join(AI_DIR, "models", "recognition")
        stab_dir = os.path.join(AI_DIR, "models", "stability")
        mobile_dir = os.path.join(AI_DIR, "models", "mobile")

        X_test = pd.read_csv(os.path.join(AI_DIR, "datasets", "ml_ready", "X_test.csv")).fillna(0.0)
        le = joblib.load(os.path.join(rec_dir, "label_encoder.pkl"))
        self.assertEqual(len(le.classes_), 6)

        for fname in ["best_xgboost.pkl", "best_random_forest.pkl", "transfer_learned_xgboost.pkl"]:
            m = joblib.load(os.path.join(rec_dir, fname))
            preds = m.predict(X_test.iloc[:5])
            self.assertEqual(len(preds), 5)

        stab_x = pd.read_csv(os.path.join(AI_DIR, "datasets", "stability_ready", "X_test.csv")).fillna(0.0)
        stab_rf = joblib.load(os.path.join(stab_dir, "best_stability_regressor.pkl"))
        self.assertEqual(len(stab_rf.predict(stab_x.iloc[:5])), 5)

        for onnx_name, expected_shape in [
            ("rehab_xgb.onnx", (X_test.shape[1],)),
            ("rehab_rf.onnx", (X_test.shape[1],)),
            ("rehab_tl_xgb.onnx", (X_test.shape[1],)),
            ("stability_regressor.onnx", (stab_x.shape[1],)),
            ("rehab_cnn_lstm.onnx", (6, 200)),
        ]:
            p = os.path.join(mobile_dir, onnx_name)
            self.assertTrue(os.path.exists(p), f"Missing ONNX model: {p}")
            model_onnx = onnx.load(p)
            onnx.checker.check_model(model_onnx)
            dims = [d.dim_value for d in model_onnx.graph.input[0].type.tensor_type.shape.dim[1:]]
            self.assertEqual(tuple(dims), expected_shape)

        # Verify CNN+LSTM PyTorch model and normalization stats
        self.assertTrue(os.path.exists(os.path.join(rec_dir, "best_dl_model.pt")))
        self.assertTrue(os.path.exists(os.path.join(rec_dir, "dl_norm_stats.json")))

    def test_web_server_apis_and_csv_roundtrip(self):
        import server
        server.load_ai_assets()
        handler = object.__new__(server.AkiraDashboardHandler)

        batch = handler.handle_batch_test({"model": "cnn_lstm", "sample_count": 250})
        self.assertEqual(batch["sample_count"], 250)
        self.assertGreater(batch["accuracy"], 70.0)
        for cls, stats in batch["class_stats"].items():
            self.assertGreaterEqual(stats["support"], 1, f"Missing support for {cls}")

        stream = handler.get_simulation_stream(activity="Walking", duration_sec=2.0, fs=100.0)
        res = handler.handle_raw_window_prediction({
            "window": stream["samples"],
            "fs": 100.0,
            "sensor_channel": "s1",
            "ground_truth": "Walking",
        })
        self.assertIn("cnn_lstm", res["models"])
        self.assertIn("xgboost_opt", res["models"])
        self.assertGreaterEqual(res["stability"]["score"], 0.0)
        self.assertLessEqual(res["stability"]["score"], 100.0)
        self.assertGreater(res["smoothness"]["rms_jerk"], 0.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "P01_ANKLE_Walking_12345.csv")
            rows = [
                {
                    "timestamp_ms": s["timestamp"],
                    "participant_id": "P01",
                    "session_id": "S1",
                    "trial_id": "Trial_1",
                    "component": "ANKLE",
                    "exercise": "Walking",
                    **{k: s[k] for k in ["s1_ax", "s1_ay", "s1_az", "s1_gx", "s1_gy", "s1_gz", "s2_ax", "s2_ay", "s2_az", "s2_gx", "s2_gy", "s2_gz"]},
                }
                for s in stream["samples"]
            ]
            pd.DataFrame(rows).to_csv(csv_path, index=False)
            loader = AkiraDatasetLoader(raw_data_path=csv_path, target_component="ANKLE")
            df_loaded = loader.load_data()
            self.assertFalse(df_loaded.empty)
            self.assertEqual(df_loaded["activity"].iloc[0], "Walking")
            self.assertEqual(set(df_loaded["sensor_id"].unique()), {"tibia", "foot"})

    def test_akira_loader_handles_mixed_multitrial_csv(self):
        """Android exportFilteredDatasetToCsv can mix subjects, components, trials & exercises in one CSV."""
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "merged_export.csv")
            rows = [
                {"timestamp_ms": 1000, "participant_id": "P01", "session_id": "S1", "trial_id": "T1", "component": "ANKLE", "exercise": "DORSIFLEXION", "s1_ax": 0.9, "s1_ay": 0.0, "s1_az": 0.1, "s1_gx": 1.0, "s1_gy": 2.0, "s1_gz": 3.0, "s2_ax": 0.8, "s2_ay": 0.1, "s2_az": 0.2, "s2_gx": 4.0, "s2_gy": 5.0, "s2_gz": 6.0},
                {"timestamp_ms": 1010, "participant_id": "P02", "session_id": "S2", "trial_id": "T2", "component": "KNEE", "exercise": "MINI_SQUAT", "s1_ax": 0.5, "s1_ay": 0.1, "s1_az": 0.2, "s1_gx": 1.0, "s1_gy": 2.0, "s1_gz": 3.0, "s2_ax": 0.6, "s2_ay": 0.1, "s2_az": 0.2, "s2_gx": 4.0, "s2_gy": 5.0, "s2_gz": 6.0},
                {"timestamp_ms": 1020, "participant_id": "P03", "session_id": "S3", "trial_id": "T3", "component": "ANKLE", "exercise": "PLANTARFLEXION", "s1_ax": 1.0, "s1_ay": 0.0, "s1_az": 0.1, "s1_gx": 1.0, "s1_gy": 2.0, "s1_gz": 3.0, "s2_ax": 0.7, "s2_ay": 0.1, "s2_az": 0.2, "s2_gx": 4.0, "s2_gy": 5.0, "s2_gz": 6.0},
            ]
            pd.DataFrame(rows).to_csv(csv_path, index=False)
            loader = AkiraDatasetLoader(raw_data_path=csv_path, target_component="ANKLE")
            df = loader.load_data()
            self.assertEqual(set(df["subject_id"].unique()), {"P01", "P03"})
            self.assertEqual(set(df["trial_id"].unique()), {"T1", "T3"})
            self.assertEqual(set(df["activity"].unique()), {"DORSIFLEXION", "PLANTARFLEXION"})
            self.assertEqual(set(df["sensor_id"].unique()), {"tibia", "foot"})


if __name__ == "__main__":
    unittest.main()
