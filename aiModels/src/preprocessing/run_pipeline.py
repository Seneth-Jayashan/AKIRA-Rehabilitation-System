import os
import sys
import numpy as np

# Ensure aiModels/ is on sys.path regardless of invocation directory
AI_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if AI_DIR not in sys.path:
    sys.path.insert(0, AI_DIR)

from src.preprocessing.phytmo_loader import PHYTMOLoader
from src.preprocessing.mm_motion_loader import MMMotionLoader
from src.preprocessing.sdalle_loader import SDALLELoader
from src.preprocessing.ankle_image_loader import AnkleImageLoader
from src.preprocessing.gaitex_loader import GaitexLoader
from src.preprocessing.pipeline import PreprocessingPipeline


def process_dataset(loader, name: str, out_dir: str):
    print(f"\n--- Starting Full Processing for {name} ---")
    pipeline = PreprocessingPipeline(loader, target_fs=100.0, window_size_sec=2.0, overlap_pct=0.5)
    try:
        features_df, raw_tensor = pipeline.run()
        if len(features_df) == 0:
            print(f"No windows generated for {name}.")
            return

        os.makedirs(out_dir, exist_ok=True)
        slug = name.lower().replace("-", "_")
        out_path_csv = os.path.join(out_dir, f"{slug}_features.csv")
        out_path_npy = os.path.join(out_dir, f"{slug}_raw.npy")

        features_df.to_csv(out_path_csv, index=False)
        np.save(out_path_npy, raw_tensor)

        print(f"Saved {len(features_df)} feature rows ({features_df.shape[1]} cols) -> {out_path_csv}")
        print(f"Saved 3D tensor {raw_tensor.shape} -> {out_path_npy}")
    except Exception as e:
        import traceback
        print(f"Failed to process {name}: {e}")
        traceback.print_exc()


def main():
    raw_dir = os.path.join(AI_DIR, "datasets", "raw")
    out_dir = os.path.join(AI_DIR, "datasets", "processed")

    datasets = [
        (PHYTMOLoader(os.path.join(raw_dir, "PHYTMO")), "phytmo"),
        (SDALLELoader(os.path.join(raw_dir, "SDALLE")), "sdalle"),
        (AnkleImageLoader(os.path.join(raw_dir, "AnkleImage")), "ankleimage"),
        (MMMotionLoader(os.path.join(raw_dir, "MM-Motion")), "mm_motion"),
        (GaitexLoader(os.path.join(raw_dir, "GAITEX")), "gaitex"),
    ]

    for loader, name in datasets:
        process_dataset(loader, name, out_dir)


if __name__ == "__main__":
    main()
