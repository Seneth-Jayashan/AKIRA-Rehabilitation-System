import os
import numpy as np
from scipy.signal import welch
import matplotlib.pyplot as plt

G_TO_MS2 = 9.80665


def calculate_jerk(acc_signal: np.ndarray, fs: float = 100.0, in_g_units: bool = True) -> np.ndarray:
    """
    Computes Jerk (first time derivative of acceleration, in m/s^3 when in_g_units=True).
    Supports 1D (N,) or multi-axis (N, 3) arrays.
    """
    acc = np.asarray(acc_signal, dtype=float)
    if len(acc) < 2 or fs <= 0:
        return np.zeros(1, dtype=float)
    if in_g_units:
        acc = acc * G_TO_MS2
    dt = 1.0 / fs
    jerk = np.diff(acc, axis=0) / dt
    if jerk.ndim == 2:
        return np.linalg.norm(jerk, axis=1)
    return jerk


def calculate_smoothness(acc_signal: np.ndarray, fs: float = 100.0, in_g_units: bool = True):
    """
    Calculates Kinematic Smoothness Metrics from IMU acceleration:
    1. RMS Jerk (m/s^3): lower = smoother.
    2. SPARC (Spectral Arc Length, Balasubramanian et al. 2015): closer to 0 = smoother.
    """
    acc = np.asarray(acc_signal, dtype=float)
    if len(acc) < 4 or fs <= 0:
        return 0.0, 0.0

    jerk = calculate_jerk(acc, fs=fs, in_g_units=in_g_units)
    rms_jerk = float(np.sqrt(np.mean(jerk ** 2))) if len(jerk) > 0 else 0.0

    # Magnitude for multi-axis input, AC-centered for spectrum
    if acc.ndim == 2:
        mag = np.linalg.norm(acc, axis=1)
    else:
        mag = acc
    mag_ac = mag - np.mean(mag)
    if np.allclose(mag_ac, 0.0, atol=1e-12):
        return rms_jerk, 0.0

    nperseg = min(len(mag_ac), 256)
    freqs, psd = welch(mag_ac, fs=fs, nperseg=nperseg, noverlap=min(nperseg // 2, nperseg - 1))
    amp = np.sqrt(np.maximum(psd, 0.0))
    peak_amp = float(np.max(amp))
    if peak_amp <= 1e-12:
        return rms_jerk, 0.0

    amp_norm = amp / peak_amp
    # Adaptive cutoff per SPARC formulation (up to 20 Hz max, amplitude threshold 0.05)
    fc_limit = min(20.0, 0.5 * fs)
    valid_idx = np.where((freqs <= fc_limit) & (amp_norm >= 0.05))[0]
    fc = float(freqs[valid_idx[-1]]) if len(valid_idx) > 0 else fc_limit
    fc = max(fc, float(freqs[1]) if len(freqs) > 1 else 1.0)

    mask = freqs <= fc
    f_sel = freqs[mask]
    a_sel = amp_norm[mask]
    if len(f_sel) < 2:
        return rms_jerk, 0.0

    df_norm = np.diff(f_sel) / fc
    da_norm = np.diff(a_sel)
    arc_length = float(np.sum(np.sqrt(df_norm ** 2 + da_norm ** 2)))
    sparc = -arc_length
    return rms_jerk, sparc


def simulate_and_evaluate():
    """Generates reference smoothness comparison visualization."""
    os.makedirs("aiModels/results", exist_ok=True)
    fs = 100.0
    t = np.linspace(0, 5, int(fs * 5))
    rng = np.random.default_rng(42)

    smooth_acc = np.sin(2 * np.pi * 0.5 * t)
    spastic_acc = smooth_acc + 0.3 * np.sin(2 * np.pi * 8.0 * t) + rng.normal(0, 0.1, len(t))

    smooth_rms_jerk, smooth_sparc = calculate_smoothness(smooth_acc, fs, in_g_units=True)
    spastic_rms_jerk, spastic_sparc = calculate_smoothness(spastic_acc, fs, in_g_units=True)

    print("--- Kinematic Smoothness Metrics ---")
    print(f"[Healthy / Smooth] RMS Jerk: {smooth_rms_jerk:.2f} m/s^3 | SPARC: {smooth_sparc:.3f}")
    print(f"[Spastic / Tremor] RMS Jerk: {spastic_rms_jerk:.2f} m/s^3 | SPARC: {spastic_sparc:.3f}")

    plt.figure(figsize=(12, 6))
    plt.subplot(2, 2, 1)
    plt.plot(t, smooth_acc, "b")
    plt.title("Smooth Acceleration Profile")
    plt.ylabel("Acc (g)")

    plt.subplot(2, 2, 2)
    plt.plot(t[:-1], calculate_jerk(smooth_acc, fs, in_g_units=True), "b")
    plt.title("Smooth Jerk Profile (Low Amplitude)")
    plt.ylabel("Jerk (m/s^3)")

    plt.subplot(2, 2, 3)
    plt.plot(t, spastic_acc, "r")
    plt.title("Spastic Acceleration Profile")
    plt.ylabel("Acc (g)")
    plt.xlabel("Time (s)")

    plt.subplot(2, 2, 4)
    plt.plot(t[:-1], calculate_jerk(spastic_acc, fs, in_g_units=True), "r")
    plt.title("Spastic Jerk Profile (High Amplitude)")
    plt.ylabel("Jerk (m/s^3)")
    plt.xlabel("Time (s)")

    plt.tight_layout()
    plt.savefig("aiModels/results/smoothness_comparison.png")
    plt.close()


if __name__ == "__main__":
    simulate_and_evaluate()
