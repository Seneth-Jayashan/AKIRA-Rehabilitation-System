import os
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, QhullError
import matplotlib.pyplot as plt


def simulate_force_plate_data(fs=100, duration=10, condition="stable"):
    """Simulates Center of Pressure (CoP) data for visualization/unit testing."""
    rng = np.random.default_rng(42 if condition == "stable" else 43)
    t = np.linspace(0, duration, fs * duration)
    base_sway_x = 0.5 * np.sin(2 * np.pi * 0.2 * t)
    base_sway_y = 0.8 * np.sin(2 * np.pi * 0.15 * t + 0.5)

    if condition == "stable":
        noise_level = 0.2
        tremor = 0.0
    elif condition == "unstable":
        noise_level = 1.5
        tremor = 0.8 * np.sin(2 * np.pi * 5.0 * t)
    else:
        raise ValueError("Condition must be 'stable' or 'unstable'")

    cop_x = base_sway_x + tremor + rng.normal(0, noise_level, len(t))
    cop_y = base_sway_y + tremor + rng.normal(0, noise_level, len(t))
    fz = 700 + 20 * np.sin(2 * np.pi * 1.0 * t) + rng.normal(0, 5, len(t))

    return pd.DataFrame({"timestamp": t, "cop_x": cop_x, "cop_y": cop_y, "fz": fz})


def calculate_stability_metrics(df: pd.DataFrame, fs: float = 100.0) -> dict:
    """Extracts clinical stability indices from CoP (x, y) coordinates."""
    cop_x = np.asarray(df["cop_x"].values, dtype=float)
    cop_y = np.asarray(df["cop_y"].values, dtype=float)

    if len(cop_x) < 3 or fs <= 0:
        return {
            "mean_velocity_mm_s": 0.0,
            "rms_displacement_mm": 0.0,
            "sway_area_mm2": 0.0,
            "stability_index": 100.0,
        }

    dx = np.diff(cop_x)
    dy = np.diff(cop_y)
    path_length = float(np.sum(np.sqrt(dx ** 2 + dy ** 2)))
    duration = len(cop_x) / fs
    mean_velocity = path_length / duration if duration > 0 else 0.0

    rms_x = float(np.sqrt(np.mean((cop_x - np.mean(cop_x)) ** 2)))
    rms_y = float(np.sqrt(np.mean((cop_y - np.mean(cop_y)) ** 2)))
    rms_displacement = float(np.sqrt(rms_x ** 2 + rms_y ** 2))

    points = np.column_stack((cop_x, cop_y))
    sway_area = 0.0
    if len(np.unique(points, axis=0)) >= 3:
        try:
            hull = ConvexHull(points)
            sway_area = float(hull.volume)  # For 2D ConvexHull, .volume is polygon area
        except QhullError:
            sway_area = 0.0

    # Inverted exponential mapping bounded strictly in [0, 100]
    raw_instability = (mean_velocity * 0.015) + (sway_area * 0.025)
    stability_index = float(np.clip(100.0 * np.exp(-raw_instability), 0.0, 100.0))

    return {
        "mean_velocity_mm_s": float(mean_velocity),
        "rms_displacement_mm": float(rms_displacement),
        "sway_area_mm2": float(sway_area),
        "stability_index": stability_index,
    }


def compute_cop_from_insole(df_foot: pd.DataFrame) -> pd.DataFrame:
    """
    Computes normalized planar Center of Pressure (CoP) trajectory from
    MM-Motion 96-cell plantar pressure insole recordings (R1..R48, L1..L48 in grams).
    Uses a standardized 4x12 plantar grid per foot (ML width=80mm, AP length=240mm).
    """
    r_cols = [f"R{i}" for i in range(1, 49) if f"R{i}" in df_foot.columns]
    l_cols = [f"L{i}" for i in range(1, 49) if f"L{i}" in df_foot.columns]
    cols = r_cols + l_cols
    if not cols:
        return pd.DataFrame(columns=["cop_x", "cop_y", "total_force"])

    pressures = df_foot[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).values
    pressures = np.maximum(pressures, 0.0)

    # Approximate anatomically symmetric 2D sensor coordinates (mm)
    coords_x = []
    coords_y = []
    for idx in range(len(r_cols)):
        col_i = idx % 4
        row_i = idx // 4
        coords_x.append(60.0 + col_i * 20.0)    # Right foot lateral offset
        coords_y.append(row_i * 20.0)
    for idx in range(len(l_cols)):
        col_i = idx % 4
        row_i = idx // 4
        coords_x.append(-120.0 + col_i * 20.0)  # Left foot lateral offset
        coords_y.append(row_i * 20.0)

    coords_x = np.asarray(coords_x, dtype=float)
    coords_y = np.asarray(coords_y, dtype=float)

    total_force = np.sum(pressures, axis=1)
    safe_force = np.where(total_force > 1e-3, total_force, 1.0)
    cop_x = np.where(total_force > 1e-3, (pressures @ coords_x) / safe_force, 0.0)
    cop_y = np.where(total_force > 1e-3, (pressures @ coords_y) / safe_force, 0.0)

    return pd.DataFrame({"cop_x": cop_x, "cop_y": cop_y, "total_force": total_force})


def visualize_sway(stable_df, unstable_df):
    os.makedirs("aiModels/results", exist_ok=True)
    plt.figure(figsize=(10, 5))

    for idx, (df, title, color) in enumerate(
        [(stable_df, "Stable CoP Sway (Reference)", "blue"), (unstable_df, "Unstable CoP Sway (Post-ORIF)", "red")],
        start=1,
    ):
        plt.subplot(1, 2, idx)
        plt.plot(df["cop_x"], df["cop_y"], alpha=0.6, color=color, linewidth=0.6)
        points = np.column_stack((df["cop_x"], df["cop_y"]))
        try:
            hull = ConvexHull(points)
            for simplex in hull.simplices:
                plt.plot(points[simplex, 0], points[simplex, 1], "k-", alpha=0.5)
        except QhullError:
            pass
        plt.title(title)
        plt.xlabel("CoP X (mm)")
        if idx == 1:
            plt.ylabel("CoP Y (mm)")
        plt.grid(True)

    plt.tight_layout()
    plt.savefig("aiModels/results/cop_sway_comparison.png")
    plt.close()


if __name__ == "__main__":
    s_df = simulate_force_plate_data(condition="stable")
    u_df = simulate_force_plate_data(condition="unstable")
    print("Stable metrics:", calculate_stability_metrics(s_df))
    print("Unstable metrics:", calculate_stability_metrics(u_df))
    visualize_sway(s_df, u_df)
